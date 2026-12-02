# Dự đoán rủi ro vỡ nợ khi vay thế chấp (Đề tài 5, môn Học máy)

Nhóm: `<tên nhóm>` | Lớp: `<mã lớp>` | Giảng viên: `<tên giảng viên>`

## 1. Bài toán

Dự đoán khách hàng vay thế chấp có vỡ nợ hay không (biến mục tiêu `BAD`) từ 12 thông tin về khoản vay,
tài sản và lịch sử tín dụng. Đầu ra của mô hình là xác suất vỡ nợ (PD), sau đó cắt ngưỡng theo chi phí kinh doanh
(bỏ sót một khách vỡ nợ đắt gấp `<5>` lần từ chối nhầm một khách tốt).

## 2. Cấu trúc thư mục

```
01_Report/            Báo cáo PDF và thư mục figures/ (hình dùng trong báo cáo)
02_Slide/             Slide thuyết trình PDF
03_SourceCode/
  data/               hmeq.csv, DATA_SOURCE.md, sample_new_applicants.csv
  notebooks/          01_EDA_Preprocessing.ipynb, 02_Modeling_Evaluation.ipynb
  models/             best_model.joblib, model_meta.json và các bảng kết quả (.csv, .json)
  credit_utils.py     Chia dữ liệu, tạo đặc trưng, tiền xử lý, Pipeline
  credit_eval.py      Các hàm đánh giá (chỉ số, ngưỡng theo chi phí, phân tích lỗi)
  predict.py          Dự đoán hồ sơ mới từ dòng lệnh
  app.py              Webapp demo (Streamlit)
  requirements.txt    Thư viện kèm phiên bản chính xác
04_Video_Demo/        Video demo 3 phút (nếu có)
```

## 3. Cài đặt

Yêu cầu Python `<3.11>`. Chạy từ thư mục gốc của repo:

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash). macOS/Linux: source .venv/bin/activate
pip install -r 03_SourceCode/requirements.txt
```

## 4. Chạy lại toàn bộ

1. Mở và chạy lần lượt `03_SourceCode/notebooks/01_EDA_Preprocessing.ipynb` rồi `02_Modeling_Evaluation.ipynb`
   (Restart & Run All). Notebook 02 mất khoảng `<số phút>` phút; đặt `RUN_SEARCH = False` để dùng lại tham số đã lưu.
2. Kết quả sinh ra: hình trong `01_Report/figures/`, bảng và mô hình trong `03_SourceCode/models/`.

## 5. Dự đoán hồ sơ mới

```bash
cd 03_SourceCode
python predict.py --csv data/sample_new_applicants.csv
python predict.py --json-file data/sample_applicant.json
```

Cột nào chưa có thông tin thì để trống: Pipeline tự xử lý giá trị thiếu.

## 6. Chạy webapp

```bash
cd 03_SourceCode
streamlit run app.py
```

## 7. Kết quả chính

Điền từ `03_SourceCode/models/test_metrics.csv` (tập test, ngưỡng chọn từ dự đoán out-of-fold trên tập train):

| Mô hình | ROC-AUC | PR-AUC  | Recall  | Precision | KS      |
| ------- | ------- | ------- | ------- | --------- | ------- |
| `<...>` | `<...>` | `<...>` | `<...>` | `<...>`   | `<...>` |

## 8. Dữ liệu và nguồn

Xem `03_SourceCode/data/DATA_SOURCE.md` (tên bộ dữ liệu, tác giả đăng, đường dẫn, ngày tải).

## 9. Thành viên

| Họ tên  | MSSV    | Vai trò | Đóng góp |
| ------- | ------- | ------- | -------- |
| `<...>` | `<...>` | `<...>` | `<...>`% |

## 10. Tái lập kết quả

Mọi bước ngẫu nhiên dùng `random_state=42`. File `.joblib` chỉ nạp được với đúng phiên bản scikit-learn ghi trong
`models/model_meta.json` và `requirements.txt`.
