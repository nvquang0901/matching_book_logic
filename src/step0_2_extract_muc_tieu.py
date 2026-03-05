# ===== TOC JSON + PDF folder -> find lesson/topic start page -> extract objectives -> output CSV =====
# pip install pymupdf requests pandas

import os, json, re, base64, time
from pathlib import Path

import fitz  # PyMuPDF
import requests
import pandas as pd

# ------------------ CONFIG ------------------
TOC_JSON_PATH = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\toc_extracted_lichsu_02032026.json"   # <-- your TOC json
PDF_DIR       = r"E:\QuangNV\Matching_book_logic\subject_pdf\KNTT\LS_and_DL"                # <-- folder containing PDFs
OUT_CSV       = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step02_extract_muctieu_lichsu.csv"      # <-- output

MODEL = "gpt-5.2"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
assert OPENAI_API_KEY, "Missing OPENAI_API_KEY env var. Set it first."
OPENAI_URL = "https://api.openai.com/v1/responses"

# Search strategy
WINDOW_AROUND_PRINTED_PAGE = 10   # search +/- N pages around guessed index
MAX_PAGES_TO_SCAN_IF_UNKNOWN = 60 # if page_number missing or nonsense, scan first N pages

# Image constraints
MAX_IMAGE_BYTES = 1_200_000
MIN_DPI = 110
MIN_QUALITY = 30

# ------------------ HELPERS: OpenAI ------------------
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

import time
import random
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_session = None

def _get_session():
    global _session
    if _session is None:
        s = requests.Session()

        retry = Retry(
            total=6,
            connect=6,
            read=6,
            backoff_factor=1.2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"],
            raise_on_status=False,
        )

        adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
        s.mount("https://", adapter)
        _session = s

    return _session
import time, random

LAST_CALL_TS = 0.0
MIN_SECONDS_BETWEEN_CALLS = 2.5

def _throttle():
    global LAST_CALL_TS
    now = time.time()
    wait = MIN_SECONDS_BETWEEN_CALLS - (now - LAST_CALL_TS)
    if wait > 0:
        time.sleep(wait)
    LAST_CALL_TS = time.time()

def _call_openai_responses(payload: dict, timeout_connect: int = 20, timeout_read: int = 300, max_retry: int = 12) -> str:
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    s = _get_session()

    for attempt in range(max_retry):
        _throttle()

        r = s.post(
            OPENAI_URL,
            headers=headers,
            json=payload,
            timeout=(timeout_connect, timeout_read),
        )

        if r.status_code == 429:
            # parse detail
            try:
                detail = r.json()
            except Exception:
                detail = {"raw": r.text[:400]}

            msg = str(detail)
            ra = r.headers.get("retry-after") or r.headers.get("Retry-After")

            print("[429] detail:", msg[:800])
            print("[429] retry-after:", ra)

            # nếu hết quota thì dừng luôn (retry vô ích)
            if "insufficient_quota" in msg or "quota" in msg.lower():
                raise RuntimeError(f"HTTP 429 (quota): {msg[:800]}")

            # compute wait
            if ra:
                try:
                    wait = float(ra)
                except Exception:
                    wait = 5 * (attempt + 1)
            else:
                wait = min(120, (2 ** attempt))  # cho phép lên tới 120s

            wait = wait + random.uniform(0, 1.0)
            print(f"[RATE LIMIT] sleep {wait:.1f}s (attempt {attempt+1}/{max_retry})")
            time.sleep(wait)
            continue

        if r.status_code >= 400:
            try:
                print(f"[HTTP {r.status_code}] {r.text[:800]}")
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

    raise RuntimeError("Exceeded max retries due to rate limiting (HTTP 429).")

# ------------------ HELPERS: PDF render/search ------------------
def render_page_to_jpeg_bytes(doc: fitz.Document, page_index: int, dpi: int = 220, quality: int = 80) -> bytes:
    page = doc[page_index]
    mat = fitz.Matrix(dpi/72, dpi/72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("jpeg", jpg_quality=quality)

def render_jpeg_adaptive(doc: fitz.Document, page_idx: int, start_dpi=240, start_quality=80):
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

def normalize_for_match(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("–", "-").replace("—", "-")
    return s

def find_page_by_text_near(doc: fitz.Document, title: str, guess_idx: int | None, window: int = 10) -> int | None:
    """
    Try find page containing title using PDF text extraction near guessed index.
    Returns page_index or None.
    """
    title_n = normalize_for_match(title)
    if not title_n:
        return None

    n_pages = len(doc)
    if guess_idx is None:
        start, end = 0, min(n_pages, MAX_PAGES_TO_SCAN_IF_UNKNOWN)
    else:
        start = max(0, guess_idx - window)
        end   = min(n_pages, guess_idx + window + 1)

    for i in range(start, end):
        txt = doc[i].get_text("text") or ""
        txt_n = normalize_for_match(txt)
        if title_n in txt_n:
            return i
    return None

def is_page_contains_title_by_vision(jpeg_bytes: bytes, title: str) -> bool:
    img_url = b64_jpeg_data_url(jpeg_bytes)
    prompt = (
        "Hãy kiểm tra trang sách trong ảnh có chứa tiêu đề sau hay không.\n"
        f"TIÊU ĐỀ: {title}\n\n"
        "Trả lời duy nhất: YES hoặc NO."
    )
    payload = {
        "model": MODEL,
        "temperature": 0,
        "max_output_tokens": 64,  # >= 16
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": img_url},
            ]
        }]
    }
    ans = _call_openai_responses(payload, timeout_connect=20, timeout_read=120).upper()
    return ("YES" in ans) and ("NO" not in ans)

def find_page_by_vision_near(doc: fitz.Document, title: str, guess_idx: int | None, window: int = 10) -> int | None:
    """
    Vision fallback: check candidate pages near guess.
    """
    n_pages = len(doc)
    if guess_idx is None:
        candidates = list(range(0, min(n_pages, MAX_PAGES_TO_SCAN_IF_UNKNOWN)))
    else:
        start = max(0, guess_idx - window)
        end   = min(n_pages, guess_idx + window + 1)
        candidates = list(range(start, end))

    # Prefer checking guess first, then outward
    if guess_idx is not None and guess_idx in candidates:
        candidates.remove(guess_idx)
        ordered = [guess_idx] + candidates
    else:
        ordered = candidates

    for i in ordered:
        jpeg, dpi_used, q_used = render_jpeg_adaptive(doc, i, start_dpi=180, start_quality=70)
        # print(f"      [CHK] p={i} dpi={dpi_used} q={q_used} size={len(jpeg)/1024:.1f}KB")
        if is_page_contains_title_by_vision(jpeg, title):
            return i
        time.sleep(1.0)
    return None

# ------------------ OBJECTIVES EXTRACTION ------------------
def extract_objectives_from_page(jpeg_bytes: bytes) -> dict:
    """
    Return JSON object:
    {
      "section_found": true/false,
      "section_title": "...",   # e.g., "Yêu cầu cần đạt"
      "objectives": ["...", ...]
    }
    """
    img_url = b64_jpeg_data_url(jpeg_bytes)
    prompt = (
        "Bạn là hệ thống trích xuất 'mục tiêu/yêu cầu cần đạt' từ trang sách trong ảnh.\n"
        "Hãy tìm các khối/tiêu đề như (không giới hạn):\n"
        "- 'Yêu cầu cần đạt'\n"
        "- 'Mục tiêu'\n"
        "- 'Sau bài học này, em có thể'\n"
        "- 'Sau bài học này, em sẽ:'\n"
        "- 'Sau khi học xong bài này, em sẽ:'\n"
        "- 'Học xong bài này, em sẽ:'\n"
        "- 'Học xong chuyên đề này, em sẽ:'\n"
        "- 'Sau bài học này, bạn có thể'\n\n"
        "Chỉ trích nội dung thuộc khối đó (các gạch đầu dòng/câu), bỏ các phần khác của trang.\n\n"
        "TRẢ VỀ DUY NHẤT JSON object dạng:\n"
        "{\n"
        '  "section_found": true/false,\n'
        '  "section_title": "..." hoặc null,\n'
        '  "objectives": ["...", "..."]\n'
        "}\n"
        "Không markdown, không ```.\n"
        "Nếu không thấy khối mục tiêu/yêu cầu cần đạt, trả section_found=false và objectives=[]."
    )

    payload = {
        "model": MODEL,
        "temperature": 0,
        "max_output_tokens": 1200,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": img_url},
            ],
        }],
    }

    raw = _call_openai_responses(payload, timeout_connect=20, timeout_read=300)
    cleaned = _strip_code_fences(raw)

    try:
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            raise ValueError("Not object")
    except Exception:
        maybe = _extract_first_json_object(cleaned) or _extract_first_json_object(raw)
        if not maybe:
            return {"section_found": False, "section_title": None, "objectives": []}
        obj = json.loads(maybe) if maybe else {"section_found": False, "section_title": None, "objectives": []}

    # normalize
    section_found = bool(obj.get("section_found", False))
    section_title = obj.get("section_title", None)
    objectives = obj.get("objectives", [])
    if not isinstance(objectives, list):
        objectives = []
    objectives = [re.sub(r"\s+", " ", str(x)).strip() for x in objectives if str(x).strip()]
    return {"section_found": section_found, "section_title": section_title, "objectives": objectives}

# ------------------ MAIN ------------------
toc_data = json.loads(Path(TOC_JSON_PATH).read_text(encoding="utf-8"))
pdf_dir = Path(PDF_DIR)

rows = []

for pdf_name, meta in toc_data.items():
    pdf_path = pdf_dir / pdf_name
    if not pdf_path.exists():
        print(f"[WARN] Missing PDF: {pdf_name}")
        continue

    doc = fitz.open(pdf_path)
    items = meta.get("items", [])
    print(f"\n[FILE] {pdf_name} | items={len(items)}")

    for it in items:
        topic = it.get("topic", None)
        lesson = it.get("lesson", None)
        printed_page = it.get("page_number", None)

        title = lesson if (lesson and str(lesson).strip()) else (topic or "")
        title = str(title).strip()

        # Guess pdf page index from printed_page (best-effort)
        guess_idx = None
        try:
            if printed_page is not None:
                p = int(printed_page)
                # naive guess: printed page 1 -> pdf index 0
                guess_idx = max(0, p - 1)
                if guess_idx >= len(doc):
                    guess_idx = None
        except:
            guess_idx = None

        # 1) Try text match near guess
        page_idx = find_page_by_text_near(doc, title, guess_idx, window=WINDOW_AROUND_PRINTED_PAGE)

        # 2) Vision fallback near guess if text not found
        if page_idx is None:
            page_idx = find_page_by_vision_near(doc, title, guess_idx, window=WINDOW_AROUND_PRINTED_PAGE)

        if page_idx is None:
            rows.append({
                "pdf_file": pdf_name,
                "topic": topic,
                "lesson": lesson,
                "page_number": printed_page,
                "pdf_page_index": None,
                "objectives": "",
                "section_title": None,
                "section_found": False,
                "note": "PAGE_NOT_FOUND"
            })
            print(f"  [MISS] {title} (printed_page={printed_page})")
            continue

        # Extract objectives from that page
        jpeg, dpi_used, q_used = render_jpeg_adaptive(doc, page_idx, start_dpi=240, start_quality=80)
        obj = extract_objectives_from_page(jpeg)

        objectives_text = "\n".join(obj["objectives"]) if obj["objectives"] else ""

        rows.append({
            "pdf_file": pdf_name,
            "topic": topic,
            "lesson": lesson,
            "page_number": printed_page,
            "pdf_page_index": page_idx,
            "objectives": objectives_text,
            "section_title": obj.get("section_title", None),
            "section_found": obj.get("section_found", False),
            "note": ""
        })

        print(f"  [OK] pidx={page_idx} dpi={dpi_used} q={q_used} | {title} | objectives={len(obj['objectives'])}")
        time.sleep(0.2)

df = pd.DataFrame(rows, columns=[
    "pdf_file","topic","lesson","page_number","pdf_page_index",
    "section_found","section_title","objectives","note"
])

Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"\nDone. Wrote CSV: {OUT_CSV}")
