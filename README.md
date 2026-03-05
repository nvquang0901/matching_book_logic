# Tổng quan bộ mã xử lý Mục tiêu và Matching

Tài liệu này mô tả chi tiết các bước xử lý trong thư mục `src/` nhằm trích xuất thông tin từ sách giáo khoa (PDF), tìm Mục tiêu học tập và ghép nối với yêu cầu AI (AI4K12) và 3439, cuối cùng tạo ra Mục tiêu tích hợp hài hòa và Gợi ý hoạt động.

Mỗi file Python là một bước riêng trong pipeline. Cấu trúc chung:

1. **step0_1_extract_menu.py** – tìm Mục lục từ file PDF và gửi ảnh trang mục lục cho GPT-5.2 Vision để lấy JSON danh sách bài học.
2. **step0_2_extract_muc_tieu.py** – dùng JSON mục lục để dò trang PDF, trích mục tiêu/yêu cầu cần đạt của từng bài.
3. **step0_3_final_extract_combined.py** – chuyển đổi CSV kết quả thành định dạng chung, tạo trường `combined_text` để truy vấn embedding.
4. **step1_match_subject_with_aibuddy.py** – ghép từng yêu cầu môn gốc với các yêu cầu tích hợp AI (AI4K12) cùng lớp.
5. **step_fixed2_match_aibuddy_with_3439.py** – với mỗi YC-AI chọn một mục tiêu 3439 phù hợp.
6. **step3_merge_and_create_mtth_and_gyhd.py** – nối kết quả hai bước trên, rồi dùng LLM tạo Mục tiêu tích hợp hài hòa (MTTH) và Gợi ý hoạt động (GYHD).

---

## 1. step0_1_extract_menu.py

Mục tiêu: từ thư mục PDF môn học (ví dụ Lịch Sử), tìm trang mục lục (TOC) và trích chính xác các `topic`/`lesson`/`page_number`.

### Logic chính
- Duyệt mỗi PDF trong `INPUT_DIR`.
- Kiểm tra 5 trang đầu bằng text; nếu không có từ khoá `MỤC LỤC` thì dựa vào GPT-5.2 Vision để quyết định trang nào là mục lục.
- Lấy ảnh JPEG trang đó bằng PyMuPDF, nén sao cho <1.2 MB (thuật toán `render_jpeg_adaptive`).
- Gọi API OpenAI với prompt `TOC_EXTRACTION_PROMPT` để nhận trả về JSON dạng:
  ```json
  {
    "items": [
      { "topic": "...", "lesson": "...", "page_number": 12 },
      ...
    ]
  }
  ```
- Hàm `normalize_items` đảm bảo page_number là số, tiền tố `Bài X:` chuẩn hoá và loại trùng.
- Lưu kết quả vào `OUT_JSON`.

### Ví dụ
Input: PDF trang đầu có mục lục nằm ở trang 3. API trả:
```json
{"items":[{"topic":"Chương 1","lesson":"Bài 1: Khởi nguồn","page_number":5},...]}
```
Sau normalize thì giữ nguyên nếu hợp lệ.

---

## 2. step0_2_extract_muc_tieu.py

Mục tiêu: từ JSON mục lục và folder PDF, tìm trang bắt đầu bài học và trích khối "mục tiêu/yêu cầu".

### Logic chính
- Đọc JSON TOC (đường dẫn `TOC_JSON_PATH`).
- Mở từng PDF tương ứng trong `PDF_DIR`.
- Với mỗi mục trong TOC:
  - Dự đoán chỉ số trang PDF (`guess_idx`) = `printed_page - 1` (nếu hợp lệ).
  - Tìm trang chứa tiêu đề bài bằng nội dung text trong vòng +/- `WINDOW_AROUND_PRINTED_PAGE` (10 trang); nếu fail dùng GPT-vision kiểm tra từng trang.
  - Nếu vẫn không tìm được trang, ghi hàng `PAGE_NOT_FOUND`.
  - Khi tìm được trang, render ảnh và gọi `extract_objectives_from_page`, prompt hỏi GPT tìm khối tiêu đề kiểu "Yêu cầu cần đạt" hoặc tương tự, trả JSON như:
    ```json
    {"section_found":true,"section_title":"Yêu cầu cần đạt","objectives":["...","..."]}
    ```
  - Lưu `objectives` vào CSV.
- CSV kết quả có các cột `pdf_file, topic, lesson, page_number, pdf_page_index, section_found, section_title, objectives, note`.

### Ví dụ
Input: bài "Bài 2" In PDF bắt đầu ở trang 12. Sau xử lý hàng:
```
pdf_file,topic,lesson,page_number,pdf_page_index,section_found,section_title,objectives,note
LS_k12.pdf,Chương 1,Bài 2: ... ,12,11,True,Yêu cầu cần đạt,"Hiểu được ...; Phân tích ...", 
```

---

## 3. step0_3_final_extract_combined.py

Mục tiêu: chuẩn hoá CSV của bước 2 để dễ dùng cho bước embedding / matching.

### Logic chính
- Đọc CSV input (nói chung dữ liệu Lịch sử/Địa lí/Tin học...).
- Đổi tên vài cột theo kiểu Việt Nam:
  - `pdf_file` → `Sách` (bỏ đuôi .pdf)
  - `topic` → `Chủ đề/Chương`
  - `lesson` → `Tên bài`
  - `objectives` → `Mục tiêu (YCCĐ)`
- Tạo cột `combined_text` = `topic + "\n" + lesson + "\n" + objectives` để cung cấp ngữ cảnh cho embedding.
- Ghi ra file output.

### Ví dụ
```
Sách,Chủ đề/Chương,Tên bài,section_title,Mục tiêu (YCCĐ),combined_text
LS_k12,Chương 1,Bài 2: ...,Yêu cầu cần đạt,"Hiểu...","Chương 1\nBài 2: ...\nHiểu..."
```

---

## 4. step1_match_subject_with_aibuddy.py

Mục tiêu: Ghép yêu cầu của môn gốc (SUBJECT_CSV) với yêu cầu tích hợp AI (AI4K12_CSV) đúng lớp.

### Quy trình
1. **Chuẩn hoá dữ liệu**
   - Làm sạch văn bản, loại bỏ đầu dòng "Sau bài học này, em sẽ...", loại bullet.
   - Chuẩn hoá lớp từ tên sách bằng regex (`parse_grade`) và xác định mảng `track` (CDHT/THUD...).
   - Sơn lại dữ liệu chỉ giữ hàng không rỗng.
2. **Embedding và tìm kiếm tương đồng**
   - Nhóm AI4K12 theo lớp, chuyển mỗi YC-AI thành vector bằng `text-embedding-3-small`, cache theo lớp.
   - Tính cosine giữa YC-G và tất cả YC-AI cùng lớp.
   - Lấy top K (mặc định 10) thỏa `COSINE_GATE` (0.17). Nếu không có ứng viên vượt ngưỡng → ghi "Không có YC-AI phù hợp".
3. **Bước LLM chọn nhiều (step2)**
   - Với danh sách ứng viên lọc, gọi GPT (`gpt-5.2`) kèm schema JSON để chọn 1..3 YC-AI phù hợp, trả `candidate_index/score/match_type/rationale`.
   - Schema nghiêm ngặt và prompt tiên đề hàng loạt nguyên tắc tích hợp.
4. **Xuất kết quả**
   - Mỗi kết quả LLM đem ra một dòng mới trong CSV final, chứa cả lý do match.

### Ví dụ dòng output
```
Môn + Lớp,Type,Chủ đề/Chương,Tên bài,Mục tiêu (YCCĐ Lich Su),Mục tiêu tích hợp (YCCĐ AI4K12),Giải thích match
Lich Su - Lớp 10,,Chương 1,Bài 2: ...,Phân tích nguyên nhân...,AI chú thích dữ liệu lịch sử...,AI giúp học sinh... (rationale)
```

---

## 5. step_fixed2_match_aibuddy_with_3439.py

Mục tiêu: Với mỗi YC-AI (đã lọc lớp) chọn một yêu cầu 3439 phù hợp.

### Quy trình
- Đọc `AI4K12_CSV` và JSON phẳng `all_grade_3439_flat_v2.json`.
- Làm sạch bullet, suy lấy lớp từ ID 3439.
- Nhóm 3439 theo lớp và ghép Cache embeddings.
- Với mỗi YC-AI:
  - Tương tự bước trước, tạo embedding và truy vấn top-k theo cosine, áp ngưỡng `COSINE_GATE` 0.18.
  - Lọc mềm dựa vào `mã` (A/B/C/D) ước đoán theo từ khoá và cấp độ hành động.
  - Nếu còn nhiều candidate, duyệt LLM (`llm_choose_one`) để chọn đúng một. Nếu LLM lỗi, dùng cosine cao nhất.
  - Ghi cột kết quả `Nội dung AI tích hợp theo 3439` dạng `id. text` hoặc thông báo không có.

### Ví dụ dòng output
```
Lớp,Mục tiêu tích hợp (YCCĐ AI4K12),...,Nội dung AI tích hợp theo 3439
10,Ứng dụng AI để phân tích dữ liệu lịch sử...,...,3439.3.2. Phân tích tác động AI...
```

---

## 6. step3_merge_and_create_mtth_and_gyhd.py

Mục tiêu: Kết hợp dữ liệu rời từ bước 4 (môn gốc → AI → 3439) và sinh Mục tiêu tích hợp hài hòa + Gợi ý hoạt động bằng LLM.

### Bước 1: Merge
- Đọc CSV từ `GDCD_AI` (kết quả step1) và `AI_3439` (kết quả step_fixed2).
- Tạo các khóa chuẩn hoá:
  - `_grade`: số lớp trích từ chuỗi ký tự `Môn + Lớp` hoặc `Lớp`.
  - `_key_ai`: văn bản YC-AI đã làm sạch bullet và normalize (lower, bỏ dấu). Hàm `clean_for_join` thực hiện.
- Dedupe bảng 3439 giữ bản ghi đầu tiên cho mỗi `(grade, key_ai)`.
- Gộp bằng `grade + key_ai` để thêm cột `Nội dung AI tích hợp theo 3439`.
- Các dòng không tìm thấy sẽ được gán giá trị placeholder "Không có YC-3439 phù hợp".

### Bước 2: Sinh MTTH & GYHD
- Với mỗi hàng kết quả, chuẩn hoá văn bản (loại bullet, cắt ngắn) và nạp vào prompt `build_prompt_step4` gồm:
  - YC-G, YC-AI, YC-3439.
  - Các nguyên tắc: focus YC-G, không sao chép, MTTH tư duy cao hơn, cấm đề cập mã 3439...
- LLM trả JSON chứa 2 chuỗi: MTTH (một câu nâng cao nhận thức) và GYHD (mô tả hoạt động 10–20 phút).
- Nếu LLM lỗi, dùng mẫu fallback.
- Kết quả được viết vào `OUT_STEP4`.

### Ví dụ prompt -> output
Input: 
```
YC-G: Ôn lại sự kiện A...
YC-AI: Sử dụng AI để phân tích nguồn...
YC-3439: 3.2 Phân tích dữ liệu...
```
Output JSON:
```
{"Mục tiêu tích hợp (Hài hòa)": "Học sinh nhận thức được lợi ích và hạn chế AI khi nghiên cứu lịch sử.",
 "Gợi ý hoạt động": "Trong nhóm, so sánh phương pháp truyền thống và AI..."}
```

---

## Lời khuyên sử dụng
1. Chuẩn bị biến môi trường `OPENAI_API_KEY` trước khi chạy các script.
2. Chạy tuần tự từ step0 đến step3.
3. Điều chỉnh các tham số (directory, ngưỡng cosine, TOP_K...) trong mỗi file nếu cần cho môn khác.
4. Có thể dùng `pip install -r requirements.txt` (tạo thêm) gồm `pymupdf pandas openai tenacity tqdm numpy requests`.

---

Tài liệu này nhằm giúp bạn hiểu từng phần xử lý, dễ dàng mở rộng hoặc debug khi cần. Nếu cần ví dụ cụ thể cho một môn khác, chỉ cần thay đường dẫn CSV/PDF và chỉnh `SUBJECT_NAME`.
