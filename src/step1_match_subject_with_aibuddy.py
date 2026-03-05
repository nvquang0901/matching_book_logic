import os
import re
import json
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from tenacity import retry, wait_random_exponential, stop_after_attempt

from openai import OpenAI

SUBJECT_NAME = "Lich Su"  # <-- đổi tên môn ở đây nếu cần, sẽ ảnh hưởng prompt hint và parsing lớp
# FILE MÔN GỐC (GDCD/GDKTPL...) => có "Mục tiêu (YCCĐ)" + tên PDF nằm ở cột ' '
SUBJECT_CSV = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step03_extract_data_lichsu_with_combined.csv"

# FILE AI4K12 => có "Lớp" + "Mục tiêu tích hợp (YCCĐ AI4K12)"
AI4K12_CSV  = r"E:\QuangNV\Matching_book_logic\data_export\AIBUDDY_and_3439\data_extract_ai_aibuddy_with_combined.csv"

OUT_CSV     = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step1_match_lichsu_ai.csv"

# Models
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL   = "gpt-5.2"

# Retrieval params
TOP_K = 10
BATCH_EMBED = 128
COSINE_GATE = 0.17  # top1 thấp hơn ngưỡng => auto "Không có YC-AI phù hợp" (tuỳ data mà chỉnh)
HEADER_PATTERNS = [
    r"^sau bài học này[, ]*em sẽ[:：]?\s*",
    r"^sau bài học[, ]*em sẽ[:：]?\s*",
    r"^sau bài học này[, ]*học sinh sẽ[:：]?\s*",
    r"^sau bài học[, ]*học sinh sẽ[:：]?\s*",
    r"^sau bài học này[:：]?\s*",
    r"^sau bài học[:：]?\s*",
]

def clean_yccdd(text: str) -> str:
    s = to_str(text).strip()
    if not s:
        return s
    s_low = s.lower()

    # remove leading header line
    for pat in HEADER_PATTERNS:
        s_low = re.sub(pat, "", s_low, flags=re.IGNORECASE)

    # Nhưng ta đã làm trên s_low; để giữ nguyên chữ hoa/thường, xử lý trực tiếp trên s bằng regex IGNORECASE:
    for pat in HEADER_PATTERNS:
        s = re.sub(pat, "", s, flags=re.IGNORECASE)

    # strip bullet prefixes each line: "- ", "• ", "– "
    lines = []
    for line in s.splitlines():
        line = line.strip()
        line = re.sub(r"^[-–•\u2022]\s*", "", line)  # remove common bullet markers
        if line:
            lines.append(line)

    # nếu muốn gộp thành 1 câu ngắn: join bằng "; "
    return "; ".join(lines)
# LLM selection params
MAX_MATCHES = 3  # mỗi YC-G chọn tối đa 3 YC-AI để tránh loãng

# =========================
# COLUMN MAPPING THEO DATA BẠN PASTE
# =========================
# SUBJECT (môn gốc: GDCD/GDKTPL...) columns:
SUBJECT_BOOK_COL   = "Sách"              # cột chứa tên PDF
SUBJECT_CHAPTER_COL= "Chủ đề/Chương"
SUBJECT_LESSON_COL = "Tên bài"
SUBJECT_YCG_COL    = "Mục tiêu (YCCĐ " + SUBJECT_NAME + ")"  # YC-G
SUBJECT_TEXT_COL   = "combined_text"    # optional context

# AI4K12 columns:
AI_CLASS_COL       = "Lớp"
AI_TYPE_COL        = "Type"
AI_CHAPTER_COL     = "Chủ đề/Chương"
AI_LESSON_COL      = "Tên bài"
AI_YCAI_COL        = "Mục tiêu tích hợp (YCCĐ AI4K12)"  # YC-AI
AI_TEXT_COL        = "combined_text"    # optional context

# =========================
# Subject prompt hints (tuỳ môn)
# =========================
SUBJECT_PROMPT_HINT = {
    "Giáo dục công dân": (
        "Tinh thần môn GDCD: ưu tiên tình huống đạo đức/pháp luật, hành vi, trách nhiệm công dân; "
        "hoạt động đặc trưng: xử lí tình huống, cam kết hành vi, tranh luận đúng-sai. "
        "Tích hợp AI hợp lý: đạo đức khi dùng AI, quyền riêng tư, công bằng, trách nhiệm công dân số; "
        "AI chỉ đóng vai trò công cụ/góc nhìn/ngữ liệu, không biến tiết học thành dạy AI."
    ),
    "Tin học": (
        "Tinh thần môn Tin học: ưu tiên tư duy thuật toán, dữ liệu, lập trình, "
        "hệ thống máy tính, mạng và an toàn thông tin. "
        "Hoạt động đặc trưng: phân tích bài toán, thiết kế thuật toán, "
        "viết và kiểm thử chương trình, xử lý dữ liệu. "
        "Tích hợp AI hợp lý: dùng AI như công cụ hỗ trợ học sinh hiểu khái niệm, "
        "so sánh lời giải, kiểm chứng kết quả hoặc minh hoạ ứng dụng thực tế; "
        "không biến tiết học thành dạy lý thuyết AI."
    ),
    "Lịch sử": (
        "Tinh thần môn Lịch sử: trọng tâm là bối cảnh – diễn biến – nguyên nhân – kết quả – ý nghĩa lịch sử; "
        "kĩ năng đặc trưng: đọc/khai thác tư liệu, lập dòng thời gian, so sánh giai đoạn, phân tích nguyên nhân-kết quả, "
        "đánh giá nhân vật/sự kiện từ chứng cứ. "
        "Tích hợp AI hợp lý: dùng AI để hỗ trợ tra cứu tư liệu, đối chiếu nguồn, tóm tắt có kiểm chứng, "
        "tạo bảng timeline/so sánh, gợi ý câu hỏi phản biện; "
        "không biến tiết học thành dạy AI hay kể chuyện thay học sinh."
    ),
    "Địa lí": (
        "Tinh thần môn Địa lí: trọng tâm là không gian – phân bố – mối quan hệ tự nhiên-xã hội; "
        "kĩ năng đặc trưng: đọc bản đồ/Atlat, xử lí số liệu, nhận xét biểu đồ, phân tích nguyên nhân – hệ quả, "
        "giải thích sự phân hóa lãnh thổ và đề xuất giải pháp. "
        "Tích hợp AI hợp lý: dùng AI để hỗ trợ phân tích dữ liệu, gợi ý cách đọc biểu đồ/bản đồ, "
        "so sánh vùng, mô phỏng kịch bản, kiểm chứng thông tin; "
        "AI là công cụ/nguồn tham khảo, học sinh phải giải thích và kiểm chứng."
    )
}

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY env var")

# =========================
# Helpers
# =========================
def to_str(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x).strip()

def normalize_text(s: str, max_chars: int = 2500) -> str:
    s = " ".join(to_str(s).split())
    if len(s) > max_chars:
        s = s[:max_chars]
    return s

def parse_grade(text: str) -> str:
    s = to_str(text).lower()

    # normalize separators
    s = re.sub(r"[_\-\.\(\)\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # (1) "lớp 10" / "lop 10"
    m = re.search(r"\b(?:lớp|lop)\s*(1[0-2]|[1-9])\b", s)
    if m:
        return m.group(1)

    # (2) pattern "<môn> <số lớp>" cho nhiều môn
    # ăn được: "lich su 10", "lich su dia li 4", "dia li 8", "tin hoc 7"...
    m = re.search(
        r"\b(?:tin\s*hoc|tin\s*học|lich\s*su|lịch\s*sử|dia\s*li|địa\s*l[iíy]|"
        r"lich\s*su\s*(?:va|và)\s*dia\s*li|lich\s*su\s*dia\s*li|lịch\s*sử\s*địa\s*l[iíy])\s*"
        r"(1[0-2]|[1-9])\b",
        s
    )
    if m:
        return m.group(1)

    # (3) fallback: tìm số 1..12 đứng riêng (tránh ăn ngày tháng kiểu 16.3.2025)
    # ưu tiên số đứng sau CTST/KNTT/SHS/CDHT hoặc trước CTST
    m = re.search(r"\b(?:shs|cdht|ctst|kntt)\s*(1[0-2]|[1-9])\b", s)
    if m:
        return m.group(1)

    # fallback cuối: số độc lập (nguy cơ dính ngày thấp hơn vì đã normalize)
    m = re.search(r"\b(1[0-2]|[1-9])\b", s)
    if m:
        return m.group(1)

    return ""

def parse_track(book: str, subject_name: str) -> str:
    s = to_str(book).lower()
    s = re.sub(r"[_\-\.\(\)\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Tin học giữ KHMT/THUD/Chuyên đề như bạn làm
    if subject_name == "Tin học":
        if "khmt" in s:
            return "KHMT"
        if "thud" in s:
            return "THUD"
        if "cd" in s or "chuyên đề" in s or "chuyen de" in s:
            return "Chuyên đề"
        return ""

    # Lịch sử/Địa lí: CDHT
    if "cdht" in s:
        return "CDHT"

    # nếu muốn, coi SHS là "SGK"
    # if "shs" in s:
    #     return "SGK"

    return ""

def normalize_grade_cell(x: Any) -> str:
    # 'Lớp 1' -> '1'
    return parse_grade(to_str(x))

def parse_subject_from_book(book: str) -> str:
    s = to_str(book).lower()
    s = re.sub(r"[_\-\.\(\)\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # combined book
    if ("lich su dia li" in s) or ("lich su va dia li" in s) or ("lịch sử địa lí" in s) or ("lịch sử và địa lí" in s):
        return "Lịch sử và Địa lí"

    if "lich su" in s or "lịch sử" in s:
        return "Lịch sử"

    if "dia li" in s or "địa lí" in s or "địa lý" in s:
        return "Địa lí"

    # fallback
    return SUBJECT_NAME if SUBJECT_NAME else "Lịch sử"

@retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
def embed_texts(texts: List[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = [d.embedding for d in resp.data]
    return np.array(vecs, dtype=np.float32)

def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a_norm @ b_norm.T

# =========================
# LLM: schema strict + 1–n matches
# =========================
@dataclass
class MatchItem:
    candidate_index: int
    score_0_10: float
    match_type: str
    rationale: str

@dataclass
class MatchPack:
    matches: List[MatchItem]

def build_prompt_step2(
    subject_name: str,
    yc_g: str,
    subject_context: str,
    candidates: List[Dict[str, Any]]
) -> str:
    hint = SUBJECT_PROMPT_HINT.get(subject_name, "")

    lines = []
    lines.append("Bạn là chuyên gia thiết kế dạy học tích hợp theo CTGDPT 2018.")
    lines.append("Nhiệm vụ BƯỚC 2: Với 1 YC-G (môn gốc), hãy chọn 0..N YC-AI (môn Trí tuệ nhân tạo) phù hợp nhất ĐÚNG LỚP.")
    lines.append("")
    lines.append("NGUYÊN TẮC BẮT BUỘC:")
    lines.append("1) Trọng tâm nội dung có thể bổ trợ nhau (không hỗ trợ nhau => loại).")
    lines.append("2) Hành động học sinh tương đương mức độ (Nhận biết/Phân tích/Vận dụng). Lệch lớn => loại.")
    lines.append("3) Không làm sai bản chất môn gốc: AI chỉ bổ trợ / mở rộng / làm rõ, không biến tiết học thành dạy AI.")
    lines.append("CẤM TUYỆT ĐỐI:")
    lines.append("- Không tự viết YC-AI mới.")
    lines.append("- Không chỉnh sửa, không rút gọn câu chữ YC-AI.")
    lines.append("- Chỉ được chọn từ danh sách ứng viên bên dưới.")
    lines.append("")
    if hint:
        lines.append("MÔ TẢ BỔ SUNG VỀ TINH THẦN MÔN GỐC (để tránh lệch môn):")
        lines.append(hint)
        lines.append("")
    lines.append("YC-G (môn gốc) — CHỈ 1 yêu cầu:")
    lines.append(f"- {normalize_text(yc_g, 1200)}")
    if subject_context:
        lines.append("")
        lines.append("Bối cảnh bài (tham khảo):")
        lines.append(f"- {normalize_text(subject_context, 1200)}")
    lines.append("")
    lines.append(f"DANH SÁCH ỨNG VIÊN YC-AI (đã lọc đúng lớp) — có thể chọn nhiều nhưng tối đa {MAX_MATCHES}:")
    for i, c in enumerate(candidates):
        meta = []
        for k in [AI_CLASS_COL, AI_TYPE_COL, AI_CHAPTER_COL, AI_LESSON_COL]:
            if k in c and to_str(c.get(k, "")):
                meta.append(f"{k}={to_str(c.get(k,''))}")
        meta_str = " | ".join(meta)

        yc_ai = normalize_text(c.get(AI_YCAI_COL, ""), 900)
        ai_ctx = normalize_text(c.get(AI_TEXT_COL, ""), 600)

        lines.append(f"[{i}] {meta_str}".strip())
        lines.append(f"YC-AI: {yc_ai}")
        if ai_ctx:
            lines.append(f"Context: {ai_ctx}")
        lines.append("")
    lines.append("YÊU CẦU ĐẦU RA:")
    lines.append("- Trả về JSON theo schema strict.")
    lines.append(f"- BẮT BUỘC chọn ít nhất 1 YC-AI trong danh sách ứng viên (kể cả mức phù hợp thấp).")
    lines.append(f"- matches gồm 1..{MAX_MATCHES} phần tử.")
    lines.append("- rationale: 1–2 câu, nêu vì sao bổ trợ + mức hành động + cách AI giữ đúng vai.")
    return "\n".join(lines)

@retry(wait=wait_random_exponential(min=1, max=30), stop=stop_after_attempt(5))
def llm_choose_many_step2(subject_name: str, yc_g: str, subject_context: str, candidates: List[Dict[str, Any]]) -> MatchPack:
    prompt = build_prompt_step2(subject_name, yc_g, subject_context, candidates)

    schema = {
        "type": "object",
        "properties": {
            "matches": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_MATCHES,
                "items": {
                    "type": "object",
                    "properties": {
                        "candidate_index": {"type": "integer", "minimum": 0},
                        "score_0_10": {"type": "number", "minimum": 0, "maximum": 10},
                        "match_type": {"type": "string", "enum": ["direct", "ai_as_tool", "ai_as_content"]},
                        "rationale": {"type": "string", "minLength": 1}
                    },
                    "required": ["candidate_index", "score_0_10", "match_type", "rationale"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["matches"],
        "additionalProperties": False
    }

    resp = client.responses.create(
        model=LLM_MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "step2_ycai_matches",
                "schema": schema,
                "strict": True
            }
        }
    )
    data = json.loads(resp.output_text)

    items: List[MatchItem] = []
    for it in data["matches"]:
        items.append(MatchItem(
            candidate_index=int(it["candidate_index"]),
            score_0_10=float(it["score_0_10"]),
            match_type=str(it["match_type"]),
            rationale=str(it["rationale"]).strip()
        ))
    return MatchPack(matches=items)

# =========================
# Output row builders
# =========================
def row_base(subject_row: Dict[str, Any], subject_name: str, grade: str, track: str, yc_g: str) -> Dict[str, Any]:
    return {
        "Môn + Lớp": f"{subject_name} - Lớp {grade}" if grade else subject_name,
        "Type": track,   # <-- thêm dòng này
        "Chủ đề/Chương": to_str(subject_row.get(SUBJECT_CHAPTER_COL, "")),
        "Tên bài": to_str(subject_row.get(SUBJECT_LESSON_COL, "")),
        SUBJECT_YCG_COL: clean_yccdd(yc_g),
    }

def row_no_match(subject_row, subject_name, grade, track, yc_g, reason):
    r = row_base(subject_row, subject_name, grade, track, yc_g)
    r["Mục tiêu tích hợp (YCCĐ AI4K12)"] = "Không có YC-AI phù hợp"
    r["Giải thích match"] = reason
    return r

def row_match(subject_row, subject_name, grade, track, yc_g,
              ai_row, cosine, llm_score, match_type, rationale):
    r = row_base(subject_row, subject_name, grade, track, yc_g)
    r["Mục tiêu tích hợp (YCCĐ AI4K12)"] = clean_yccdd(to_str(ai_row.get(AI_YCAI_COL, "")))
    r["Giải thích match"] = rationale
    return r


# =========================
# Main
# =========================
def main():
    subject_df = pd.read_csv(SUBJECT_CSV, encoding="utf-8-sig")
    ai_df = pd.read_csv(AI4K12_CSV, encoding="utf-8-sig")

    # Validate minimum needed columns
    for col in [SUBJECT_BOOK_COL, SUBJECT_YCG_COL]:
        if col not in subject_df.columns:
            raise ValueError(f"SUBJECT missing required col: {col}")

    for col in [AI_CLASS_COL, AI_YCAI_COL]:
        if col not in ai_df.columns:
            raise ValueError(f"AI4K12 missing required col: {col}")

    # Normalize text columns
    subject_df[SUBJECT_YCG_COL] = subject_df[SUBJECT_YCG_COL].astype(str).map(lambda x: normalize_text(x, 2000))
    if SUBJECT_TEXT_COL in subject_df.columns:
        subject_df[SUBJECT_TEXT_COL] = subject_df[SUBJECT_TEXT_COL].astype(str).map(lambda x: normalize_text(x, 3000))
    else:
        subject_df[SUBJECT_TEXT_COL] = ""

    ai_df[AI_YCAI_COL] = ai_df[AI_YCAI_COL].astype(str).map(lambda x: normalize_text(x, 2000))
    ai_df[AI_CLASS_COL] = ai_df[AI_CLASS_COL].astype(str).map(normalize_grade_cell)
    if AI_TEXT_COL in ai_df.columns:
        ai_df[AI_TEXT_COL] = ai_df[AI_TEXT_COL].astype(str).map(lambda x: normalize_text(x, 3000))
    else:
        ai_df[AI_TEXT_COL] = ""

    # Drop empty YCG / YCAI
    subject_df = subject_df[subject_df[SUBJECT_YCG_COL].str.len() > 0].reset_index(drop=True)
    ai_df = ai_df[ai_df[AI_YCAI_COL].str.len() > 0].reset_index(drop=True)

    print(f"[INFO] SUBJECT rows: {len(subject_df)} | AI4K12 rows: {len(ai_df)}")

    # Pre-split AI by grade + embed cache
    ai_by_grade: Dict[str, pd.DataFrame] = {}
    ai_vecs_by_grade: Dict[str, np.ndarray] = {}

    def get_ai_grade_df(grade: str) -> pd.DataFrame:
        if grade not in ai_by_grade:
            sub = ai_df[ai_df[AI_CLASS_COL].astype(str).str.strip() == str(grade).strip()].copy()
            sub = sub.reset_index(drop=True)
            ai_by_grade[grade] = sub
        return ai_by_grade[grade]

    def get_ai_grade_vecs(grade: str) -> Optional[np.ndarray]:
        sub = get_ai_grade_df(grade)
        if len(sub) == 0:
            return None
        if grade in ai_vecs_by_grade:
            return ai_vecs_by_grade[grade]

        texts = sub[AI_YCAI_COL].tolist()
        vecs = []
        for i in tqdm(range(0, len(texts), BATCH_EMBED), desc=f"Embedding AI grade={grade}"):
            vecs.append(embed_texts(texts[i:i+BATCH_EMBED]))
        ai_vecs_by_grade[grade] = np.vstack(vecs)
        return ai_vecs_by_grade[grade]

    out_rows: List[Dict[str, Any]] = []

    for i in tqdm(range(len(subject_df)), desc="Step2 match (YC-G -> YC-AI)"):
        srow = subject_df.iloc[i].to_dict()

        book = to_str(srow.get(SUBJECT_BOOK_COL, ""))
        subject_name = parse_subject_from_book(book)
        grade = parse_grade(book)  # suy ra lớp từ tên pdf
        track = parse_track(book, subject_name)

        yc_g = to_str(srow.get(SUBJECT_YCG_COL, ""))
        context = to_str(srow.get(SUBJECT_TEXT_COL, ""))

        if not grade:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason="Không suy ra được lớp từ tên PDF"))
            continue

        ai_sub = get_ai_grade_df(grade)
        ai_vecs = get_ai_grade_vecs(grade)
        if ai_vecs is None or len(ai_sub) == 0:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason=f"Không có AI4K12 cho lớp {grade}"))
            continue

        # Embed YC-G
        try:
            g_vec = embed_texts([normalize_text(yc_g, 2000)])
        except Exception as e:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason=f"Embed YC-G fail: {type(e).__name__}"))
            continue

        sim = cosine_sim_matrix(g_vec, ai_vecs)[0]

        # 1) lấy topK theo cosine (giảm dần)
        top_idx_all = np.argsort(-sim)[: min(TOP_K, len(sim))].tolist()
        if not top_idx_all:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason="No candidates after filtering"))
            continue

        # 2) filter: chỉ giữ những candidate có cosine >= COSINE_GATE
        top_idx = [j for j in top_idx_all if float(sim[j]) >= COSINE_GATE]

        # 3) nếu tất cả đều thấp -> no match
        if len(top_idx) == 0:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, 
                reason=f"Không có YC-AI phù hợp"
            ))
            continue

        # 4) (tuỳ chọn) giới hạn lại số ứng viên sau filter để prompt ngắn hơn
        top_idx = top_idx[:TOP_K]

        candidates = [ai_sub.iloc[j].to_dict() for j in top_idx]

        # LLM choose 0..N
        try:
            pack = llm_choose_many_step2(subject_name, yc_g, context, candidates)
        except Exception as e:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason=f"LLM fail: {type(e).__name__}"))
            continue

        if len(pack.matches) == 0:
            out_rows.append(row_no_match(srow, subject_name, grade, track, yc_g, reason="LLM: no suitable YC-AI"))
            continue

        # Write each match => 1 row
        for mi in pack.matches:
            if mi.candidate_index < 0 or mi.candidate_index >= len(top_idx):
                continue
            ai_local = top_idx[mi.candidate_index]
            ai_row = ai_sub.iloc[ai_local].to_dict()
            out_rows.append(row_match(
                srow, subject_name, grade, track, yc_g,
                ai_row=ai_row,
                cosine=float(sim[ai_local]),
                llm_score=float(mi.score_0_10),
                match_type=mi.match_type,
                rationale=mi.rationale
            ))

    out_df = pd.DataFrame(out_rows)
    final_cols = [
        "Môn + Lớp",
        "Type",          # <-- thêm ở đây
        "Chủ đề/Chương",
        "Tên bài",
        SUBJECT_YCG_COL,
        "Mục tiêu tích hợp (YCCĐ AI4K12)",
        "Giải thích match"
    ]
    out_df = out_df.reindex(columns=final_cols)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()