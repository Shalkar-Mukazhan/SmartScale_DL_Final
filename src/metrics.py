"""Classification metrics on a fixed five-class label space.

All functions take integer arrays (class ids 0..4). The label space is always
[0, 1, 2, 3, 4], also when a class is missing from a small sample, so results
are comparable between validation, test and bootstrap samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from src.utils import CLASS_NAMES, NUM_CLASSES

LABELS = list(range(NUM_CLASSES))


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """K x K matrix: row = true class, column = predicted class."""
    return sk_confusion_matrix(y_true, y_pred, labels=LABELS)


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = NUM_CLASSES) -> float:
    """Macro-F1 with NumPy only (used inside 10,000-iteration bootstraps).

    For each class c:  F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c); a class with
    2TP + FP + FN = 0 (absent and never predicted) gets F1 = 0, as in
    scikit-learn with zero_division=0. Macro-F1 = mean over the K classes.
    """
    cm = np.bincount(k * np.asarray(y_true) + np.asarray(y_pred), minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro precision/recall/F1 and per-class precision/recall/F1/support."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)   # per class, explicit
    out = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
    }
    for c, name in enumerate(CLASS_NAMES):
        out[f"precision_{name}"] = float(p[c])
        out[f"recall_{name}"] = float(r[c])
        out[f"f1_{name}"] = float(f1[c])
        out[f"support_{name}"] = int(support[c])
    return out


def mean_std_across_seeds(per_seed: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Mean and sample standard deviation (ddof=1) of every numeric metric over seeds.

    per_seed: one row per (model, seed) with metric columns.
    """
    numeric = [c for c in per_seed.columns
               if c not in group_cols + ["seed"] and pd.api.types.is_numeric_dtype(per_seed[c])]
    agg = per_seed.groupby(group_cols)[numeric].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = per_seed.groupby(group_cols).size()
    return agg.reset_index()
