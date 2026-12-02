# Nguồn dữ liệu: HMEQ (Home Equity)

## 1. Thông tin chung

- **Tên bộ dữ liệu:** HMEQ_Data - Predict clients who default on their loan
- **Link trang dữ liệu:** https://www.kaggle.com/datasets/ajay1735/hmeq-data
- **Người đăng:** Ajay Vallala
- **Ngày tải:** 16/09/2026
- **Vị trí lưu trữ trong dự án:** `03_SourceCode/data/hmeq.csv`
- **Quy mô dữ liệu:** 5.960 bản ghi (hồ sơ vay vốn), 13 thuộc tính (1 biến mục tiêu `BAD` và 12 biến đặc trưng).
- **Nguồn gốc:** Bộ dữ liệu được trích xuất từ hồ sơ tín dụng của một tổ chức tài chính chuyên cung cấp các khoản vay thế chấp bằng giá trị tài sản nhà ở (Home Equity Loans) tại Hoa Kỳ. Dữ liệu gốc được tổng hợp và chia sẻ trong các nghiên cứu về chấm điểm tín dụng (Credit Risk Scoring) và học máy (mẫu chuẩn của hệ thống SAS Enterprise Miner / giáo trình _Credit Risk Analytics_ của Bart Baesens, Daniel Roesch, Harald Scheule).

## 2. Từ điển dữ liệu (Data Dictionary)

| Biến      | Loại      | Ý nghĩa                                                         |
| :-------- | :-------- | :-------------------------------------------------------------- |
| `BAD`     | Nhãn      | `1` = vỡ nợ hoặc quá hạn nghiêm trọng, `0` = trả đúng hạn       |
| `LOAN`    | Số        | Số tiền xin vay                                                 |
| `MORTDUE` | Số        | Dư nợ thế chấp hiện tại                                         |
| `VALUE`   | Số        | Giá trị căn nhà hiện tại                                        |
| `REASON`  | Phân loại | Mục đích vay: `DebtCon` (gộp nợ) hoặc `HomeImp` (sửa nhà)       |
| `JOB`     | Phân loại | Nhóm nghề: `Mgr`, `Office`, `Other`, `ProfExe`, `Sales`, `Self` |
| `YOJ`     | Số        | Số năm ở công việc hiện tại                                     |
| `DEROG`   | Số        | Số báo cáo xấu nghiêm trọng                                     |
| `DELINQ`  | Số        | Số dòng tín dụng quá hạn                                        |
| `CLAGE`   | Số        | Tuổi dòng tín dụng lâu đời nhất (tháng)                         |
| `NINQ`    | Số        | Số lần truy vấn tín dụng gần đây                                |
| `CLNO`    | Số        | Số dòng tín dụng                                                |
| `DEBTINC` | Số        | Tỷ lệ nợ trên thu nhập                                          |
