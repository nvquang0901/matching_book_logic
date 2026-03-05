import os
import pandas as pd


def transform_tinhoc_csv(
    in_csv: str,
    out_csv: str,
    encoding_in: str = "utf-8-sig",
    encoding_out: str = "utf-8-sig",
):
    """
    Transform CSV:
      - pdf_file -> Sách (bỏ .pdf)
      - topic -> Chủ đề/Chương
      - lesson -> Tên bài
      - objectives -> Mục tiêu (YCCĐ)
      - tạo combined_text = topic + lesson + objectives
    """
    df = pd.read_csv(in_csv, encoding=encoding_in)

    required = ["pdf_file", "topic", "lesson", "section_title", "objectives"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    book = (
        df["pdf_file"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.pdf$", "", regex=True)
    )

    topic = df["topic"].fillna("").astype(str).str.strip()
    lesson = df["lesson"].fillna("").astype(str).str.strip()
    section_title = df["section_title"].fillna("").astype(str).str.strip()
    objectives = df["objectives"].fillna("").astype(str).str.strip()

    combined = (topic + "\n" + lesson + "\n" + objectives).str.strip()

    df_out = pd.DataFrame({
        "Sách": book,
        "Chủ đề/Chương": topic,
        "Tên bài": lesson,
        "section_title": section_title,
        "Mục tiêu (YCCĐ)": objectives,
        "combined_text": combined,
    })

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_out.to_csv(out_csv, index=False, encoding=encoding_out)

    return out_csv


def main(config: dict):
    print(f"[READ] {config['IN_CSV']}")
    out_file = transform_tinhoc_csv(
        in_csv=config["IN_CSV"],
        out_csv=config["OUT_CSV"],
        encoding_in=config.get("ENCODING_IN", "utf-8-sig"),
        encoding_out=config.get("ENCODING_OUT", "utf-8-sig"),
    )
    print(f"[DONE] Wrote: {out_file}")


# ================= CONFIG =================
CONFIG = {
    "IN_CSV":  r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step02_extract_muctieu_lichsu.csv",
    "OUT_CSV": r"E:\QuangNV\Matching_book_logic\data_export\KNTT\LichSu\02032026_step03_extract_data_lichsu_with_combined.csv",
    "ENCODING_IN":  "utf-8-sig",
    "ENCODING_OUT": "utf-8-sig",
}

# ================= RUN =================
if __name__ == "__main__":
    main(CONFIG)