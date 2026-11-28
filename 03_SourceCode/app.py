"""Webapp demo chấm điểm rủi ro vỡ nợ.

Chạy từ thư mục 03_SourceCode:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import predict  # nạp mô hình một lần và dùng lại đúng hàm dự đoán của predict.py

ROOT = Path(__file__).resolve().parent
UNKNOWN = "Không rõ"

NUM_FIELDS = [  # (tên cột, nhãn hiển thị, bước nhảy)
    ("LOAN", "Số tiền xin vay", 1000.0),
    ("MORTDUE", "Dư nợ thế chấp hiện tại", 1000.0),
    ("VALUE", "Giá trị căn nhà", 1000.0),
    ("YOJ", "Số năm ở công việc hiện tại", 1.0),
    ("DEROG", "Số báo cáo xấu nghiêm trọng", 1.0),
    ("DELINQ", "Số dòng tín dụng quá hạn", 1.0),
    ("CLAGE", "Tuổi dòng tín dụng lâu đời nhất (tháng)", 10.0),
    ("NINQ", "Số lần truy vấn tín dụng gần đây", 1.0),
    ("CLNO", "Số dòng tín dụng", 1.0),
    ("DEBTINC", "Tỷ lệ nợ trên thu nhập (%)", 1.0),
]
REASONS = ["DebtCon", "HomeImp", UNKNOWN]
JOBS = ["Mgr", "Office", "Other", "ProfExe", "Sales", "Self", UNKNOWN]

PRESETS = {
    "Hồ sơ mẫu: rủi ro thấp": dict(LOAN=15000, MORTDUE=45000, VALUE=120000, REASON="HomeImp", JOB="ProfExe",
                                   YOJ=12, DEROG=0, DELINQ=0, CLAGE=250, NINQ=0, CLNO=22, DEBTINC=28),
    "Hồ sơ mẫu: rủi ro cao": dict(LOAN=45000, MORTDUE=90000, VALUE=95000, REASON="DebtCon", JOB="Other",
                                  YOJ=1, DEROG=3, DELINQ=4, CLAGE=60, NINQ=6, CLNO=8, DEBTINC=55),
    "Hồ sơ mẫu: thiếu tỷ lệ nợ trên thu nhập": dict(LOAN=20000, MORTDUE=70000, VALUE=100000, REASON="DebtCon",
                                                    JOB="Sales", YOJ=3, DEROG=0, DELINQ=1, CLAGE=130, NINQ=2,
                                                    CLNO=14, DEBTINC=None),
}

st.set_page_config(page_title="Chấm điểm rủi ro vỡ nợ")
st.title("Dự đoán rủi ro vỡ nợ khi vay thế chấp")
st.write("Chọn một hồ sơ mẫu hoặc tự nhập. Thông tin nào chưa có thì tick \"Không rõ\": "
         "mô hình vẫn dự đoán được vì đã học cách xử lý giá trị thiếu.")
st.caption("Sản phẩm học tập của bài tập lớn môn Học máy, không dùng để ra quyết định cho vay thật.")

preset_name = st.selectbox("Hồ sơ mẫu", list(PRESETS))
preset = PRESETS[preset_name]

record = {}
left, right = st.columns(2)
for i, (key, label, step) in enumerate(NUM_FIELDS):
    col = left if i % 2 == 0 else right
    na_key = f"{preset_name}_{key}_na"
    is_unknown = st.session_state.get(na_key, preset[key] is None)   # trạng thái ô "Không rõ" hiện tại
    value = col.number_input(label, min_value=0.0, value=float(preset[key] or 0.0), step=step,
                             disabled=is_unknown, key=f"{preset_name}_{key}")
    col.checkbox(UNKNOWN, value=preset[key] is None, key=na_key)
    record[key] = None if is_unknown else value

reason = left.selectbox("Mục đích vay", REASONS, index=REASONS.index(preset["REASON"] or UNKNOWN),
                        key=f"{preset_name}_REASON")
job = right.selectbox("Nhóm nghề nghiệp", JOBS, index=JOBS.index(preset["JOB"] or UNKNOWN),
                      key=f"{preset_name}_JOB")
record["REASON"] = None if reason == UNKNOWN else reason
record["JOB"] = None if job == UNKNOWN else job

if st.button("Dự đoán", type="primary"):
    result = predict.predict_one(record)
    pd_value = float(result["PD"])
    st.metric("Xác suất vỡ nợ (PD)", f"{pd_value:.1%}")
    st.progress(min(pd_value, 1.0))
    message = (f"Mức rủi ro: {result['muc_rui_ro']}. "
               f"Quyết định theo ngưỡng {predict.THRESHOLD:.2f}: {result['quyet_dinh']}.")
    {"Thấp": st.success, "Trung bình": st.warning, "Cao": st.error}[result["muc_rui_ro"]](message)

imp_file = ROOT / "models" / "feature_importance.csv"
if imp_file.exists():
    st.subheader("Mô hình coi trọng những thông tin nào nhất")
    importance = pd.read_csv(imp_file, index_col=0)["importance"].head(8)
    st.bar_chart(importance)
    st.caption("Mức giảm ROC-AUC khi xáo trộn từng cột trên tập test (permutation importance). "
               "Đây là mức độ chung của mô hình, không phải lý do riêng cho hồ sơ vừa nhập.")
