# ===== PDF folder -> find TOC page in first 5 pages -> send TOC PAGE (JPEG adaptive) to GPT-5.2 Vision -> extract TOC JSON =====
# pip install pymupdf requests

import os, json, re, base64, time
from pathlib import Path

import fitz  # PyMuPDF
import requests

# ------------------ CONFIG ------------------
INPUT_DIR = r"E:\QuangNV\Matching_book_logic\subject_pdf\LichSu"
OUT_JSON  = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\toc_extracted_lichsu_02032026.json"
FIRST_N_PAGES = 5

MODEL = "gpt-5.2"  # <-- as requested
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
assert OPENAI_API_KEY, "Missing OPENAI_API_KEY env var. Set it first."

OPENAI_URL = "https://api.openai.com/v1/responses"

TOC_KEYWORDS = re.compile(r"\b(MỤC\s*LỤC|MỤC\s*LỤC|CONTENTS|TABLE\s+OF\s+CONTENTS)\b", re.IGNORECASE)

# Image size guardrail (bytes). Base64 expands ~33%, so keep JPEG small.
MAX_IMAGE_BYTES = 1_200_000  # ~1.2MB
MIN_DPI = 110
MIN_QUALITY = 30

# ------------------ PROMPT (the one you like) ------------------
TOC_EXTRACTION_PROMPT = """Bạn là hệ thống trích xuất dữ liệu từ trang MỤC LỤC của sách giáo khoa.

Nhiệm vụ:
- Đọc nội dung trong ảnh trang mục lục.
- Trích xuất đầy đủ các bài học theo đúng cấu trúc.

Output bắt buộc:
- Chỉ trả về đúng một JSON object theo format:

{
  "items": [
    {
      "topic": "...",
      "lesson": "...",
      "page_number": ...
    }
  ]
}

Quy tắc quan trọng:
1. "topic" là tên CHỦ ĐỀ / CHƯƠNG / PHẦN gần nhất phía trên bài học.
2. Mỗi bài học phải có đầy đủ:
   - topic (không được null nếu có chủ đề)
   - lesson (luôn bắt đầu bằng "Bài X:")
   - page_number (số trang nằm cùng hàng bên phải)
3. Nếu một chủ đề có nhiều bài, tất cả các bài phải lặp lại topic đó.
4. Không tạo dòng riêng chỉ có topic.
   → Chỉ xuất ra các dòng bài học (lesson).
5. Nếu lesson trong ảnh không có chữ "Bài", hãy tự thêm "Bài X:" theo đúng thứ tự xuất hiện.
6. Không được bỏ sót bài nào có số trang.
7. Không giải thích gì thêm, không markdown, không dùng ```.

Hãy bắt đầu trích xuất ngay từ ảnh mục lục này.
"""

# ------------------ LOW-LEVEL HELPERS ------------------
def render_page_to_jpeg_bytes(doc: fitz.Document, page_index: int, dpi: int = 220, quality: int = 80) -> bytes:
    page = doc[page_index]
    mat = fitz.Matrix(dpi/72, dpi/72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("jpeg", jpg_quality=quality)

def b64_jpeg_data_url(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("utf-8")

def _strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        s = s.strip()
    return s

def _extract_first_json_object(s: str) -> str | None:
    """
    Find the first JSON object substring in text using brace matching.
    """
    if not s:
        return None
    start = s.find("{")
    if start == -1:
        return None
    stack = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                stack += 1
            elif ch == "}":
                stack -= 1
                if stack == 0:
                    return s[start:i+1]
    return None

def _call_openai_responses(payload: dict, timeout: int = 180) -> str:
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    r = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=timeout)
    if r.status_code == 400:
        # Helpful debug
        try:
            print("   [DEBUG 400]", r.text[:600])
        except Exception:
            pass
    r.raise_for_status()
    data = r.json()

    texts = []
    for out in data.get("output", []):
        for c in out.get("content", []):
            if c.get("type") in ("output_text", "text"):
                t = c.get("text")
                if t:
                    texts.append(t)
    return ("\n".join(texts)).strip()

# ------------------ TOC FINDING ------------------
def find_toc_page_index_by_text(doc: fitz.Document, first_n_pages: int = 5) -> int | None:
    n = min(first_n_pages, len(doc))
    for i in range(n):
        txt = doc[i].get_text("text") or ""
        if TOC_KEYWORDS.search(txt):
            return i
    return None

def is_toc_page_by_vision(jpeg_bytes: bytes) -> bool:
    img_url = b64_jpeg_data_url(jpeg_bytes)
    payload = {
        "model": MODEL,
        "temperature": 0,
        "max_output_tokens": 64,  # must be >= 16
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Ảnh này có phải là trang MỤC LỤC / CONTENTS của sách không? Trả lời duy nhất: YES hoặc NO."},
                {"type": "input_image", "image_url": img_url},
            ]
        }]
    }
    ans = _call_openai_responses(payload, timeout=120).upper()
    return ("YES" in ans) and ("NO" not in ans)

# ------------------ ADAPTIVE JPEG RENDER ------------------
def render_jpeg_adaptive(doc, page_idx, start_dpi=260, start_quality=80):
    dpi = start_dpi
    q = start_quality
    while True:
        jpeg = render_page_to_jpeg_bytes(doc, page_idx, dpi=dpi, quality=q)
        if len(jpeg) <= MAX_IMAGE_BYTES:
            return jpeg, dpi, q

        if dpi > MIN_DPI:
            dpi = max(MIN_DPI, int(dpi * 0.85))
        elif q > MIN_QUALITY:
            q = max(MIN_QUALITY, q - 10)
        else:
            return jpeg, dpi, q

# ------------------ LLM EXTRACTION (OBJECT: {"items":[...]}) ------------------
def openai_vision_extract_toc_object_from_jpeg(jpeg_bytes: bytes) -> dict:
    img_url = b64_jpeg_data_url(jpeg_bytes)

    payload = {
        "model": MODEL,
        "temperature": 0,
        "max_output_tokens": 2500,  # >=16
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": TOC_EXTRACTION_PROMPT},
                {"type": "input_image", "image_url": img_url},
            ],
        }],
    }

    raw = _call_openai_responses(payload, timeout=180)
    cleaned = _strip_code_fences(raw)

    # Try direct parse, else extract the first JSON object substring
    try:
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            raise ValueError("Not a JSON object")
    except Exception:
        maybe = _extract_first_json_object(cleaned) or _extract_first_json_object(raw)
        if not maybe:
            raise RuntimeError(f"Failed to locate JSON object in model output.\nRaw output:\n{raw}")
        obj = json.loads(maybe)
        if not isinstance(obj, dict):
            raise RuntimeError(f"Extracted JSON but it's not an object.\nRaw output:\n{raw}")

    return obj

def extract_toc_items_with_retry(doc: fitz.Document, page_idx: int) -> list[dict]:
    settings = [
        (260, 80),
        (220, 75),
        (180, 70),
        (160, 60),
        (140, 50),
        (120, 40),
        (110, 35),
    ]
    last_err = None

    for sdpi, sq in settings:
        try:
            jpeg, dpi_used, q_used = render_jpeg_adaptive(doc, page_idx, start_dpi=sdpi, start_quality=sq)
            print(f"   [TOC IMG] dpi={dpi_used} q={q_used} size={len(jpeg)/1024:.1f}KB")

            obj = openai_vision_extract_toc_object_from_jpeg(jpeg)
            items = obj.get("items", [])
            if isinstance(items, list) and len(items) > 0:
                return items

            last_err = RuntimeError("LLM returned empty or missing items")
        except requests.HTTPError as e:
            last_err = e
            code = e.response.status_code if e.response is not None else None
            if code == 400:
                print("   [WARN] 400 Bad Request -> trying smaller image...")
                continue
            raise
        except Exception as e:
            last_err = e
            continue

        time.sleep(0.2)

    if last_err:
        raise last_err
    return []

# ------------------ POST-PROCESS (SAFETY) ------------------
_bai_prefix_re = re.compile(r"^\s*Bài\s*(\d+)\s*[:\.\-]\s*", re.IGNORECASE)

def normalize_items(items: list[dict]) -> list[dict]:
    """
    Safety normalization:
    - Ensure page_number is int
    - Ensure lesson begins with 'Bài X:' (fix duplicate 'Bài X: Bài X.' too)
    - Dedupe
    """
    out = []
    seen = set()

    for it in items:
        topic = (it.get("topic") or "").strip()
        lesson = (it.get("lesson") or "").strip()
        pn = it.get("page_number")

        # coerce page_number
        try:
            pn = int(pn)
        except:
            continue

        if not lesson:
            continue

        # normalize lesson prefix
        m1 = _bai_prefix_re.match(lesson)
        if m1:
            n = int(m1.group(1))
            rest = lesson[m1.end():].strip()
            m2 = _bai_prefix_re.match(rest)
            if m2 and int(m2.group(1)) == n:
                rest = rest[m2.end():].strip()
            lesson = f"Bài {n}: {rest}"
        # else: prompt should already add it; keep as-is

        key = (topic, lesson, pn)
        if key in seen:
            continue
        seen.add(key)
        out.append({"topic": topic, "lesson": lesson, "page_number": pn})

    return out

# ------------------ RUN BATCH ------------------
input_dir = Path(INPUT_DIR)
pdfs = sorted(input_dir.glob("*.pdf"))
print(f"Found {len(pdfs)} PDF(s) in: {input_dir}")

results = {}

for pdf_path in pdfs:
    name = pdf_path.name
    try:
        doc = fitz.open(pdf_path)

        # 1) Find TOC page in first N pages by text keyword
        toc_idx = find_toc_page_index_by_text(doc, FIRST_N_PAGES)

        # 2) Fallback: vision detect TOC among first N pages (for scanned / non-text TOC)
        if toc_idx is None:
            toc_idx = None
            n = min(FIRST_N_PAGES, len(doc))
            for i in range(n):
                jpeg_small = render_page_to_jpeg_bytes(doc, i, dpi=150, quality=60)
                if is_toc_page_by_vision(jpeg_small):
                    toc_idx = i
                    break

        if toc_idx is None:
            results[name] = {"file": name, "toc_page_index": None, "items": [], "warning": f"TOC not found in first {FIRST_N_PAGES} pages."}
            print(f"[WARN] {name}: TOC not found")
            continue

        # 3) Extract items from TOC page via GPT-5.2 vision
        items_raw = extract_toc_items_with_retry(doc, toc_idx)
        items_final = normalize_items(items_raw)

        results[name] = {"file": name, "toc_page_index": toc_idx, "items": items_final}
        print(f"[OK] {name} | toc_page_index={toc_idx} | items={len(items_final)}")
        time.sleep(0.2)

    except Exception as e:
        results[name] = {"file": name, "error": str(e), "items": []}
        print(f"[ERR] {name}: {e}")

Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
Path(OUT_JSON).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nDone. Wrote JSON to: {OUT_JSON}")
