import os
import re
import json
import math
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from tenacity import retry, wait_random_exponential, stop_after_attempt
from openai import OpenAI


# =========================
# PATH
# =========================
AI4K12_CSV = r"E:\QuangNV\Matching_book_logic\data_export\data_extract_ai_aibuddy_with_combined.csv"
FLAT_3439_JSON = r"E:\QuangNV\Matching_book_logic\data_export\all_grade_3439_flat_v2.json"
OUT_CSV = r"E:\QuangNV\Matching_book_logic\data_export\done_match_ai_3439_step3.csv"

# Models
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5.2"

# Retrieval params
TOP_K = 15
COSINE_GATE = 0.18
BATCH_EMBED = 64
MAX_CHARS_EMBED = 3000

# Columns
AI_YCAI_COL = "Mục tiêu tích hợp (YCCĐ AI4K12)"
AI_CLASS_COL = "Lớp"

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY env var")


# =========================
# HELPERS
# =========================
def to_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()


def safe_text(x: Any, max_chars: int = MAX_CHARS_EMBED) -> str:
    s = " ".join(to_str(x).split())
    if len(s) > max_chars:
        s = s[:max_chars]
    return s


def norm_grade_cell(x: Any) -> str:
    m = re.search(r"(\d{1,2})", to_str(x))
    return m.group(1) if m else ""


def extract_grade_from_id(id_str: str) -> str:
    return to_str(id_str).split(".")[0]


def extract_mach_from_id(id_str: str) -> str:
    parts = to_str(id_str).split(".")
    if len(parts) > 1 and parts[1]:
        return parts[1][0]
    return ""


def clean_bullets(text: str) -> str:
    """Bỏ gạch đầu dòng và gộp thành 1 dòng gọn."""
    s = to_str(text)
    if not s:
        return s
    lines = []
    for line in s.splitlines():
        line = line.strip()
        line = re.sub(r"^[-–•\u2022]\s*", "", line)  # remove bullet at line start
        if line:
            lines.append(line)
    return "; ".join(lines)


def build_3439_field(yc_id: str, yc_text: str) -> str:
    yc_id = to_str(yc_id)
    yc_text = clean_bullets(yc_text)
    if not yc_id and not yc_text:
        return "Không có YC-3439 phù hợp"
    if yc_id and yc_text:
        return f"{yc_id}. {yc_text}"
    return yc_id or yc_text


# =========================
# ACTION LEVEL DETECTION
# =========================
LEVEL_MAP = {
    "nhận biết": 1,
    "nêu": 1,
    "mô tả": 1,
    "trình bày": 1,
    "giải thích": 2,
    "phân tích": 2,
    "so sánh": 2,
    "đánh giá": 3,
    "vận dụng": 3,
    "thiết kế": 3,
}

def detect_level(text: str) -> int:
    t = to_str(text).lower()
    for k, v in LEVEL_MAP.items():
        if k in t:
            return v
    return 2


# =========================
# MACH (A/B/C/D) HEURISTIC
# =========================
MACH_KEYWORDS = {
    "B": ["đạo đức", "riêng tư", "dữ liệu cá nhân", "công bằng", "thiên lệch", "trách nhiệm", "gây hại", "an toàn", "bản quyền"],
    "C": ["dữ liệu", "mô hình", "huấn luyện", "nhận diện", "phân loại", "dự đoán", "chatbot", "tạo sinh", "thuật toán"],
    "D": ["thiết kế hệ thống", "quy trình", "triển khai", "kiểm thử", "đánh giá hệ thống", "yêu cầu", "kiến trúc"],
    "A": ["con người", "cảm xúc", "vai trò", "chủ động", "ra quyết định", "hợp tác"],
}

def guess_mach(text: str) -> Optional[str]:
    t = to_str(text).lower()
    scores = {mach: sum(1 for kw in kws if kw in t) for mach, kws in MACH_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return None if scores[best] == 0 else best


# =========================
# EMBEDDING
# =========================
@retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(5))
def embed_texts(texts: List[str]) -> np.ndarray:
    clean = [safe_text(t) for t in texts]
    clean = [t for t in clean if t]
    if not clean:
        raise ValueError("All embedding inputs are empty after cleaning.")
    resp = client.embeddings.create(model=EMBED_MODEL, input=clean)
    return np.array([d.embedding for d in resp.data], dtype=np.float32)


def embed_texts_batched(texts: List[str], batch_size: int = BATCH_EMBED) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        vecs.append(embed_texts(texts[i:i+batch_size]))
    return np.vstack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


# =========================
# LLM SELECT 1 (schema strict)
# =========================
@retry(wait=wait_random_exponential(min=1, max=30), stop=stop_after_attempt(5))
def llm_choose_one(yc_ai: str, candidates: List[Dict[str, Any]]) -> int:
    lines = []
    lines.append("Bạn là chuyên gia đối chiếu CT AI theo QĐ 3439.")
    lines.append("Nhiệm vụ: Chọn 1 YC-3439 phù hợp nhất với YC-AI (đúng lớp).")
    lines.append("Quy tắc bắt buộc: chỉ chọn trong danh sách; không sửa/không rút gọn/không viết mới.")
    lines.append("")
    lines.append("YC-AI:")
    lines.append(safe_text(yc_ai, 1600))
    lines.append("")
    lines.append("Danh sách ứng viên YC-3439 (chỉ chọn 1):")
    for i, c in enumerate(candidates):
        lines.append(f"[{i}] {c['id']}")
        lines.append(c["yeu_cau_can_dat"])
        lines.append("")

    lines.append('Trả về JSON đúng schema: {"chosen_index": int}.')

    prompt = "\n".join(lines)

    schema = {
        "type": "object",
        "properties": {"chosen_index": {"type": "integer", "minimum": 0}},
        "required": ["chosen_index"],
        "additionalProperties": False,
    }

    resp = client.responses.create(
        model=LLM_MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "choose_3439",
                "schema": schema,
                "strict": True,
            }
        },
    )
    data = json.loads(resp.output_text)
    return int(data["chosen_index"])


# =========================
# MAIN
# =========================
def main():
    # Load AI CSV
    ai_df = pd.read_csv(AI4K12_CSV, encoding="utf-8-sig")
    if AI_YCAI_COL not in ai_df.columns or AI_CLASS_COL not in ai_df.columns:
        raise ValueError(f"Missing required columns in AI CSV. Need: {AI_CLASS_COL}, {AI_YCAI_COL}")

    # Load 3439 flat json
    with open(FLAT_3439_JSON, "r", encoding="utf-8") as f:
        flat_3439 = json.load(f)
    if not isinstance(flat_3439, list):
        raise ValueError("FLAT_3439_JSON must be a JSON list of objects.")

    # Clean AI
    ai_df = ai_df[ai_df[AI_YCAI_COL].notna()].copy()
    ai_df[AI_YCAI_COL] = ai_df[AI_YCAI_COL].astype(str).map(lambda x: safe_text(x, 2500))
    ai_df[AI_CLASS_COL] = ai_df[AI_CLASS_COL].astype(str).map(norm_grade_cell)
    ai_df = ai_df[(ai_df[AI_YCAI_COL].str.len() > 0) & (ai_df[AI_CLASS_COL].str.len() > 0)].reset_index(drop=True)

    # Drop combined_text if exists (bạn yêu cầu bỏ)
    if "combined_text" in ai_df.columns:
        ai_df = ai_df.drop(columns=["combined_text"])

    # Organize 3439 by grade
    by_grade: Dict[str, List[Dict[str, Any]]] = {}
    for item in flat_3439:
        if not isinstance(item, dict):
            continue
        _id = to_str(item.get("id", ""))
        yccd = to_str(item.get("yeu_cau_can_dat", ""))
        if not _id or not yccd:
            continue
        grade = extract_grade_from_id(_id)
        if not grade:
            continue
        by_grade.setdefault(grade, []).append({
            "id": _id,
            "yeu_cau_can_dat": safe_text(yccd, 4000),  # raw (để LLM đọc), output sẽ clean bullet
        })

    # Cache embeddings per grade
    emb_cache: Dict[str, np.ndarray] = {}

    out_rows = []

    for _, row in tqdm(ai_df.iterrows(), total=len(ai_df), desc="Step3 match (YC-AI -> YC-3439)"):
        grade = to_str(row[AI_CLASS_COL])
        yc_ai = safe_text(row[AI_YCAI_COL], 2500)

        r = row.to_dict()

        if grade not in by_grade or len(by_grade[grade]) == 0:
            r["Nội dung AI tích hợp theo 3439"] = "Không có YC-3439 phù hợp"
            out_rows.append(r)
            continue

        candidates_all = by_grade[grade]

        # Embed YC-AI
        try:
            yc_vec = embed_texts([yc_ai])
        except Exception:
            r["Nội dung AI tích hợp theo 3439"] = "Không có YC-3439 phù hợp"
            out_rows.append(r)
            continue

        # Cache 3439 embeddings for grade
        if grade not in emb_cache:
            texts = [c["yeu_cau_can_dat"] for c in candidates_all if to_str(c.get("yeu_cau_can_dat", ""))]
            emb_cache[grade] = embed_texts_batched(texts, batch_size=BATCH_EMBED)

        # IMPORTANT: candidates_all and texts must align by index.
        # We ensured candidates_all yeu_cau_can_dat exists when building by_grade, so align directly:
        sim = cosine(yc_vec, emb_cache[grade])[0]

        # Top-K retrieval
        top_idx = np.argsort(-sim)[: min(TOP_K, len(sim))].tolist()

        # Gate
        filtered: List[Tuple[int, Dict[str, Any]]] = []
        ai_level = detect_level(yc_ai)
        ai_mach_guess = guess_mach(yc_ai)

        for idx in top_idx:
            s = float(sim[idx])
            if s < COSINE_GATE:
                continue

            c = candidates_all[idx]
            mach = extract_mach_from_id(c["id"])

            # Gate mạch (mềm)
            if ai_mach_guess is not None and mach != ai_mach_guess:
                if s < (COSINE_GATE + 0.08):
                    continue

            # Gate level
            lvl_3439 = detect_level(c["yeu_cau_can_dat"])
            if abs(lvl_3439 - ai_level) > 1:
                continue

            filtered.append((idx, c))

        if not filtered:
            r["Nội dung AI tích hợp theo 3439"] = "Không có YC-3439 phù hợp"
            out_rows.append(r)
            continue

        llm_candidates = [c for _, c in filtered]

        # Choose with LLM, fallback cosine best
        chosen = None
        try:
            chosen_local = llm_choose_one(yc_ai, llm_candidates)
            chosen_local = max(0, min(chosen_local, len(llm_candidates) - 1))
            chosen = llm_candidates[chosen_local]
        except Exception:
            best_idx, chosen = max(filtered, key=lambda p: float(sim[p[0]]))

        r["Nội dung AI tích hợp theo 3439"] = build_3439_field(chosen["id"], chosen["yeu_cau_can_dat"])
        out_rows.append(r)

    out_df = pd.DataFrame(out_rows)

    # (tuỳ chọn) chỉ giữ lại các cột chính từ AI CSV + cột 3439
    # Bạn có thể chỉnh danh sách KEEP_COLS theo ý muốn
    KEEP_COLS = [c for c in out_df.columns if c not in {"YC-3439_id", "YC-3439", "cosine_3439", "gate_note"}]
    # đảm bảo cột 3439 nằm cuối
    if "Nội dung AI tích hợp theo 3439" in KEEP_COLS:
        KEEP_COLS = [c for c in KEEP_COLS if c != "Nội dung AI tích hợp theo 3439"] + ["Nội dung AI tích hợp theo 3439"]
    out_df = out_df[KEEP_COLS]

    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()