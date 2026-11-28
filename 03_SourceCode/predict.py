"""Dự đoán rủi ro vỡ nợ cho hồ sơ vay mới bằng mô hình đã huấn luyện (models/best_model.joblib).

Cách dùng (chạy từ thư mục 03_SourceCode):
  python predict.py --csv data/sample_new_applicants.csv
  python predict.py --json-file data/sample_applicant.json
  python predict.py --json "{\\"LOAN\\": 15000, \\"VALUE\\": 90000, \\"DELINQ\\": 1}"

Cột nào không có thông tin thì bỏ trống (CSV) hoặc bỏ khỏi JSON: pipeline tự xử lý giá trị thiếu.
Dùng trong code khác:
  from predict import predict_one
  predict_one({"LOAN": 15000, "VALUE": 90000})
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import credit_utils  # bắt buộc phải import: joblib cần tìm lại CreditFeatures và Winsorizer khi nạp mô hình

ROOT = Path(__file__).resolve().parent          # đường dẫn không phụ thuộc thư mục đang đứng khi chạy lệnh
MODEL = joblib.load(ROOT / "models" / "best_model.joblib")
META = json.loads((ROOT / "models" / "model_meta.json").read_text(encoding="utf-8"))
FEATURES = META["features"]
THRESHOLD = META["threshold"]


def risk_band(pd_value):
    """Chia mức rủi ro theo ngưỡng quyết định của nhóm (định nghĩa này nêu rõ trong báo cáo)."""
    if pd_value < THRESHOLD / 2:
        return "Thấp"
    if pd_value < THRESHOLD:
        return "Trung bình"
    return "Cao"


def clean_input(df):
    """Đưa dữ liệu nhập tay về đúng dạng mô hình đã học: đủ cột, thiếu = NaN, cột số là số."""
    X = df.reindex(columns=FEATURES).copy()          # cột không có trong dữ liệu nhập sẽ thành NaN
    for c in credit_utils.NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")  # "", None, chữ lạ -> NaN
    for c in credit_utils.CAT_COLS:
        s = X[c].replace("", np.nan)
        X[c] = s.where(s.notna(), np.nan).astype(object)
    return X


def predict_df(df):
    """Nhận DataFrame hồ sơ, trả về DataFrame gồm xác suất vỡ nợ (PD), mức rủi ro và quyết định."""
    proba = MODEL.predict_proba(clean_input(df))[:, 1]
    return pd.DataFrame({
        "PD": np.round(proba, 4),
        "muc_rui_ro": [risk_band(p) for p in proba],
        "quyet_dinh": np.where(proba >= THRESHOLD, "TỪ CHỐI / XEM XÉT", "DUYỆT"),
    })


def predict_one(record):
    """Dự đoán cho một hồ sơ dạng dict. Ví dụ: predict_one({"LOAN": 15000, "VALUE": 90000})."""
    return predict_df(pd.DataFrame([record])).iloc[0].to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", help="đường dẫn file CSV chứa một hoặc nhiều hồ sơ")
    group.add_argument("--json", help="một hồ sơ viết dạng chuỗi JSON")
    group.add_argument("--json-file", help="đường dẫn file JSON chứa một hồ sơ")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    elif args.json_file:
        df = pd.DataFrame([json.loads(Path(args.json_file).read_text(encoding="utf-8"))])
    else:
        df = pd.DataFrame([json.loads(args.json)])

    result = predict_df(df)
    print(f"Mô hình: {META['model']} | ngưỡng quyết định: {THRESHOLD:.2f}")
    print(pd.concat([df.reset_index(drop=True), result], axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
