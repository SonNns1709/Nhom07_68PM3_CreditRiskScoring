"""Các hàm đánh giá dùng chung cho Notebook 02 (Phần 6).

Tách ra file riêng để:
- người phụ trách đánh giá viết và kiểm thử code mà không đụng vào notebook (tránh xung đột Git);
- notebook gọn hơn, mỗi hàm làm đúng một việc và có thể giải thích được khi vấn đáp.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_stat(y_true, proba):
    """KS = khoảng cách lớn nhất giữa tỷ lệ bắt đúng khách xấu (TPR) và tỷ lệ báo nhầm khách tốt (FPR)."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float((tpr - fpr).max())


def metrics_at(y_true, proba, thr=0.5):
    """Bảng chỉ số đầy đủ: nhóm không phụ thuộc ngưỡng + nhóm phụ thuộc ngưỡng `thr`."""
    y = np.asarray(y_true)
    pred = (np.asarray(proba) >= thr).astype(int)
    auc = roc_auc_score(y, proba)
    return {
        "roc_auc": auc,
        "pr_auc": average_precision_score(y, proba),
        "gini": 2 * auc - 1,
        "ks": ks_stat(y, proba),
        "brier": brier_score_loss(y, proba),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "bal_acc": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
    }


def cost_curve(y_true, proba, c_fn=5, c_fp=1, thresholds=None):
    """Chi phí tổng theo từng ngưỡng. FN = bỏ sót khách vỡ nợ, FP = từ chối nhầm khách tốt."""
    y = np.asarray(y_true)
    p = np.asarray(proba)
    ts = np.linspace(0.02, 0.98, 97) if thresholds is None else np.asarray(thresholds)
    cost = np.array([c_fn * ((p < t) & (y == 1)).sum() + c_fp * ((p >= t) & (y == 0)).sum() for t in ts])
    return ts, cost


def best_threshold(y_true, proba, c_fn=5, c_fp=1):
    """Ngưỡng làm chi phí nhỏ nhất. Gọi với dự đoán out-of-fold trên TRAIN, không bao giờ với TEST."""
    ts, cost = cost_curve(y_true, proba, c_fn, c_fp)
    return float(ts[int(np.argmin(cost))])


def business_scenario(y_true, proba, thr, c_fn=5, c_fp=1):
    """Nếu ngân hàng duyệt mọi hồ sơ có xác suất vỡ nợ < thr thì chuyện gì xảy ra?"""
    y = np.asarray(y_true)
    p = np.asarray(proba)
    approved = p < thr
    fn = int((approved & (y == 1)).sum())         # FN: khách sẽ vỡ nợ nhưng vẫn được duyệt
    fp = int(((~approved) & (y == 0)).sum())      # FP: khách tốt bị từ chối nhầm
    return {
        "approval_rate": float(approved.mean()),
        "bad_rate_all": float(y.mean()),
        "bad_rate_approved": float(y[approved].mean()) if approved.any() else float("nan"),
        "bad_caught": float(((~approved) & (y == 1)).sum() / max((y == 1).sum(), 1)),
        "cost_per_applicant": float((c_fn * fn + c_fp * fp) / len(y)),
    }


def error_table(X, y_true, proba, thr):
    """Gắn nhãn TP/FP/TN/FN cho từng hồ sơ để phân tích lỗi."""
    out = X.copy()
    out["BAD"] = np.asarray(y_true)
    out["proba"] = np.asarray(proba)
    out["pred"] = (out["proba"] >= thr).astype(int)
    out["outcome"] = np.select(
        [(out["BAD"] == 1) & (out["pred"] == 1),
         (out["BAD"] == 1) & (out["pred"] == 0),
         (out["BAD"] == 0) & (out["pred"] == 1)],
        ["TP", "FN", "FP"],
        default="TN",
    )
    return out
