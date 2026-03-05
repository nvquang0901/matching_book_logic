# ============================================================
# PIPELINE ALL-IN-ONE
# (1) Merge Step2 (GDCD->AI) + Step3 (AI->3439) => merged_v2
# (2) Step4: generate MTTH + Gợi ý hoạt động => step4_v2
# ============================================================

import os
import re
import json
import math
import unicodedata
from typing import Any, Dict, List

import pandas as pd
from tqdm import tqdm
from tenacity import retry, wait_random_exponential, stop_after_attempt
from openai import OpenAI


# =========================
# INPUT / OUTPUT
# =========================
SUBJECT_NAME = "Lich Su"
GDCD_AI = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step1_match_lichsu_ai.csv"
AI_3439 = r"E:\QuangNV\Matching_book_logic\data_export\AIBUDDY_and_3439\done_match_ai_3439_fixed.csv"

# OUT_MERGED = r"E:\QuangNV\Matching_book_logic\data_export\final_merged_gdcd_ai_3439_v2.csv"
OUT_STEP4  = r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\03032026_step3_final_lichsu_mtth.csv"

# =========================
# COLUMNS
# =========================
C_CHAPTER = "Chủ đề/Chương"
C_LESSON  = "Tên bài"
C_YCG     = "Mục tiêu (YCCĐ " + SUBJECT_NAME + ")"
C_YCAI    = "Mục tiêu tích hợp (YCCĐ AI4K12)"

S_YCAI    = "Mục tiêu tích hợp (YCCĐ AI4K12)"
S_3439    = "Nội dung AI tích hợp theo 3439"

OUT_MTTH  = "Mục tiêu tích hợp (Hài hòa)"
OUT_GYHD  = "Gợi ý hoạt động"

# =========================
# JOIN CLEANING
# =========================
HEADER_PATS = [
    r"^sau bài học này[, ]*em sẽ[:：]?\s*",
    r"^sau bài học[, ]*em sẽ[:：]?\s*",
    r"^sau bài học này[, ]*học sinh sẽ[:：]?\s*",
    r"^sau bài học[, ]*học sinh sẽ[:：]?\s*",
    r"^sau bài học này[:：]?\s*",
    r"^sau bài học[:：]?\s*",
]

def clean_for_join(x: Any) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = unicodedata.normalize("NFC", str(x)).strip()

    # remove header
    for pat in HEADER_PATS:
        s = re.sub(pat, "", s, flags=re.IGNORECASE)

    # remove bullets line-by-line, then join
    lines = []
    for line in s.splitlines():
        line = line.strip()
        line = re.sub(r"^[-–•\u2022]\s*", "", line)
        if line:
            lines.append(line)
    s = " ".join(lines)

    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = " ".join(s.split())
    return s

# =========================
# STEP4 HELPERS
# =========================
def to_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()

def normalize_text(s: str, max_chars: int = 2200) -> str:
    s = " ".join(to_str(s).split())
    if len(s) > max_chars:
        s = s[:max_chars]
    return s

def strip_bullets(s: str) -> str:
    s = to_str(s)
    if not s:
        return ""
    lines = []
    for line in s.splitlines():
        line = line.strip()
        line = re.sub(r"^[-–•\u2022]\s*", "", line)
        if line:
            lines.append(line)
    return "; ".join(lines)

# =========================
# LLM CONFIG
# =========================
LLM_MODEL = "gpt-5.2"
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY env var")


def build_prompt_step4(yc_g: str, yc_ai: str, yc_3439: str) -> str:
    yc_g_n = normalize_text(strip_bullets(yc_g), 1600)
    yc_ai_n = normalize_text(strip_bullets(yc_ai), 1200)
    yc_3439_n = normalize_text(strip_bullets(yc_3439), 1200)

    return "\n".join([
        "Bạn là chuyên gia thiết kế dạy học tích hợp theo CTGDPT 2018.",
        "NHIỆM VỤ (BƯỚC 4): Từ 1 bộ ghép YC-G + YC-AI + YC-3439, hãy tạo:",
        f"1) {OUT_MTTH} (1 câu, thể hiện nâng cao nhận thức).",
        f"2) {OUT_GYHD} (mô tả hoạt động 10–20 phút, học sinh phải phân tích/so sánh/tranh luận/kiểm chứng).",
        "",
        "NGUYÊN TẮC BẮT BUỘC:",
        "1) YC-G là trung tâm nội dung môn gốc.",
        "2) Không sao chép nguyên văn YC-G hoặc YC-AI.",
        "3) Không biến tiết học thành tiết dạy AI; AI chỉ là công cụ/bối cảnh/lăng kính.",
        "4) MTTH phải ở mức tư duy cao hơn YC-G (so sánh/đánh giá/nhận thức/phản biện...).",
        "5) Không nhắc mã 3439 trong MTTH.",
        "",
        "TRỤC TÍCH HỢP (chọn 1 trục phù hợp nhất):",
        "(1) So sánh lịch sử – hiện đại / đặt vấn đề trong bối cảnh AI",
        "(2) Chuyển dịch vai trò con người / trách nhiệm",
        "(3) Giá trị không thể thay thế / yếu tố con người",
        "(4) Kiểm chứng – phản biện / tư duy phản biện khi dùng AI",
        "",
        "ĐẦU VÀO:",
        f"YC-G: {yc_g_n}",
        f"YC-AI: {yc_ai_n}",
        f"YC-3439 (nguyên văn): {yc_3439_n}",
        "",
        "ĐẦU RA (JSON strict):",
        "{",
        f'  "{OUT_MTTH}": "string",',
        f'  "{OUT_GYHD}": "string"',
        "}",
        "Ràng buộc: không thêm field khác."
    ])

@retry(wait=wait_random_exponential(min=1, max=30), stop=stop_after_attempt(5))
def llm_step4(yc_g: str, yc_ai: str, yc_3439: str) -> Dict[str, str]:
    prompt = build_prompt_step4(yc_g, yc_ai, yc_3439)

    schema = {
        "type": "object",
        "properties": {
            OUT_MTTH: {"type": "string", "minLength": 5},
            OUT_GYHD: {"type": "string", "minLength": 5},
        },
        "required": [OUT_MTTH, OUT_GYHD],
        "additionalProperties": False
    }

    resp = client.responses.create(
        model=LLM_MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "step4_mtth_gyhd",
                "schema": schema,
                "strict": True
            }
        }
    )
    data = json.loads(resp.output_text)
    return {
        OUT_MTTH: to_str(data.get(OUT_MTTH, "")),
        OUT_GYHD: to_str(data.get(OUT_GYHD, "")),
    }


# =========================
# STEP 1: MERGE STEP2 + STEP3
# =========================
# =========================
# STEP 1: MERGE STEP2 + STEP3
# =========================
def _norm_key(s: Any) -> str:
    """Normalize for join keys (stable, not too aggressive)."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFC", str(s)).strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*:\s*", ":", s)
    # normalize "Bài 01" -> "bài 1"
    s = re.sub(r"\b(bài)\s*0+(\d+)\b", r"\1 \2", s, flags=re.IGNORECASE)
    return s

def _extract_grade_from_monlop(x: Any) -> str:
    """Extract grade number from e.g. 'Tin học 3' or 'Tin hoc - Lop 3'."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x)
    m = re.search(r"(\d+)", s)
    return m.group(1) if m else ""

# def step_merge():
#     df2 = pd.read_csv(GDCD_AI, encoding="utf-8-sig")
#     df3 = pd.read_csv(AI_3439, encoding="utf-8-sig")

#     # ---- validate minimal columns ----
#     for c in [C_CHAPTER, C_LESSON, C_YCG, C_YCAI]:
#         if c not in df2.columns:
#             raise ValueError(f"GDCD_AI missing col: {c}. Have: {list(df2.columns)}")

#     for c in [S_YCAI, S_3439]:
#         if c not in df3.columns:
#             raise ValueError(f"AI_3439 missing col: {c}. Have: {list(df3.columns)}")

#     # ---- build normalized Type ----
#     df2["_type"] = df2["Type"].astype(str).str.strip().str.upper().fillna("") if "Type" in df2.columns else ""
#     df3["_type"] = df3["Type"].astype(str).str.strip().str.upper().fillna("") if "Type" in df3.columns else ""

#     # ---- build grade ----
#     # df2: "Môn + Lớp" (vd Tin học 3); df3: "Lớp"
#     df2["_grade"] = df2["Môn + Lớp"].apply(_extract_grade_from_monlop) if "Môn + Lớp" in df2.columns else ""
#     df3["_grade"] = df3["Lớp"].astype(str).str.strip().fillna("") if "Lớp" in df3.columns else ""

#     # ---- KEY STRATEGY 1 (preferred): chapter + lesson ----
#     df2["_key_title"] = (df2[C_CHAPTER].fillna("").astype(str) + " || " + df2[C_LESSON].fillna("").astype(str)).map(_norm_key)
#     df3["_key_title"] = (df3[C_CHAPTER].fillna("").astype(str) + " || " + df3[C_LESSON].fillna("").astype(str)).map(_norm_key)

#     # ---- KEY STRATEGY 2 (fallback): YC-AI text cleaned (your existing clean_for_join) ----
#     df2["_key_ai"] = df2[C_YCAI].map(clean_for_join)
#     df3["_key_ai"] = df3[S_YCAI].map(clean_for_join)

#     # ---- Dedup step3 to avoid many-to-one explosion ----
#     # Prefer dedupe by title-key first
#     df3_t = df3.drop_duplicates(subset=["_grade", "_type", "_key_title"], keep="first").copy()

#     # 1) Merge by title key
#     merged = df2.merge(
#         df3_t[["_grade", "_type", "_key_title", S_3439]],
#         on=["_grade", "_type", "_key_title"],
#         how="left"
#     )

#     # 2) Fallback merge by AI key for rows still missing 3439
#     missing_mask = merged[S_3439].isna()
#     if missing_mask.any():
#         df3_a = df3.drop_duplicates(subset=["_grade", "_type", "_key_ai"], keep="first").copy()
#         tmp = merged.loc[missing_mask, ["_grade", "_type", "_key_ai"]].merge(
#             df3_a[["_grade", "_type", "_key_ai", S_3439]],
#             on=["_grade", "_type", "_key_ai"],
#             how="left"
#         )
#         merged.loc[missing_mask, S_3439] = tmp[S_3439].values

#     merged[S_3439] = merged[S_3439].fillna("Không có YC-3439 phù hợp")

#     out = merged[[C_CHAPTER, C_LESSON, C_YCG, C_YCAI, S_3439]].copy()

#     hit = (merged[S_3439] != "Không có YC-3439 phù hợp").mean()
#     print(f"[INFO] Match rate: {hit*100:.2f}%")
#     print("[DEBUG] join_cols used: ['_grade','_type','_key_title'] + fallback ['_grade','_type','_key_ai']")

#     return out
def step_merge():
    df2 = pd.read_csv(GDCD_AI, encoding="utf-8-sig")
    df3 = pd.read_csv(AI_3439, encoding="utf-8-sig")

    for c in [C_CHAPTER, C_LESSON, C_YCG, C_YCAI]:
        if c not in df2.columns:
            raise ValueError(f"GDCD_AI missing col: {c}")

    for c in [S_YCAI, S_3439]:
        if c not in df3.columns:
            raise ValueError(f"AI_3439 missing col: {c}")

    # ---- normalize grade to pure number ----
    df2["_grade"] = df2["Môn + Lớp"].apply(_extract_grade_from_monlop)
    df3["_grade"] = df3["Lớp"].apply(_extract_grade_from_monlop)

    # ---- build AI text key ----
    df2["_key_ai"] = df2[C_YCAI].map(clean_for_join)
    df3["_key_ai"] = df3[S_YCAI].map(clean_for_join)

    # ---- dedupe step3 ----
    df3_best = df3.drop_duplicates(
        subset=["_grade", "_key_ai"],
        keep="first"
    )

    # ---- merge only by grade + AI key ----
    merged = df2.merge(
        df3_best[["_grade", "_key_ai", S_3439]],
        on=["_grade", "_key_ai"],
        how="left"
    )

    merged[S_3439] = merged[S_3439].fillna("Không có YC-3439 phù hợp")

    hit = (merged[S_3439] != "Không có YC-3439 phù hợp").mean()
    print(f"[INFO] Match rate: {hit*100:.2f}%")

    return merged[[C_CHAPTER, C_LESSON, C_YCG, C_YCAI, S_3439]].copy()
# =========================
# STEP 2: STEP4 GENERATION
# =========================
def step4_generate(df: pd.DataFrame):
    mtths: List[str] = []
    gyhds: List[str] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Step4 (MTTH + GYHD)"):
        yc_g = to_str(row.get(C_YCG, ""))
        yc_ai = to_str(row.get(C_YCAI, ""))
        yc_3439 = to_str(row.get(S_3439, ""))

        if not yc_3439 or "Không có YC-3439" in yc_3439:
            yc_3439 = "Không có YC-3439 phù hợp"

        try:
            out = llm_step4(yc_g, yc_ai, yc_3439)
            mtth = out[OUT_MTTH]
            gyhd = out[OUT_GYHD]
        except Exception:
            mtth = "Phân tích và đánh giá nội dung môn gốc trong bối cảnh ứng dụng AI để nâng cao nhận thức và trách nhiệm khi sử dụng công nghệ."
            gyhd = "Thảo luận nhóm 10–15 phút: học sinh nêu lợi ích/rủi ro khi dùng AI liên quan nội dung bài; đối chiếu với SGK/nguồn đáng tin và thống nhất nguyên tắc sử dụng AI có trách nhiệm."

        mtths.append(mtth)
        gyhds.append(gyhd)

    df_out = df.copy()
    df_out[OUT_MTTH] = mtths
    df_out[OUT_GYHD] = gyhds
    df_out.to_csv(OUT_STEP4, index=False, encoding="utf-8-sig")
    print(f"[DONE] Step4 saved: {OUT_STEP4}")


# =========================
# MAIN
# =========================
def main():
    merged_df = step_merge()
    step4_generate(merged_df)

if __name__ == "__main__":
    main()