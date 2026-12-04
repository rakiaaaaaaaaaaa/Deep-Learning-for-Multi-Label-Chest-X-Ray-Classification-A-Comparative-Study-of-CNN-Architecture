"""Metrics for multi-label classification and calibration."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix, precision_recall_curve,
)
from .config import LABELS

def safe_macro_auc(y_true, y_prob):
    values = [
        roc_auc_score(y_true[:, j], y_prob[:, j])
        for j in range(y_true.shape[1])
        if len(np.unique(y_true[:, j])) == 2
    ]
    return float(np.mean(values)) if values else float("nan")

def choose_f1_thresholds(y_true, y_prob, min_positive=20):
    thresholds = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() < min_positive or len(np.unique(y_true[:, j])) < 2:
            thresholds.append(0.5)
            continue
        precision, recall, candidates = precision_recall_curve(y_true[:, j], y_prob[:, j])
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
        thresholds.append(float(candidates[int(np.nanargmax(f1))]) if len(candidates) else 0.5)
    return np.asarray(thresholds)

def calibration_ece(y_true, y_prob, bins=15):
    per_label = []
    edges = np.linspace(0, 1, bins + 1)
    for j in range(y_true.shape[1]):
        ece = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (y_prob[:, j] >= lo) & (
                y_prob[:, j] < hi if hi < 1 else y_prob[:, j] <= hi
            )
            if mask.any():
                ece += mask.mean() * abs(y_prob[mask, j].mean() - y_true[mask, j].mean())
        per_label.append(ece)
    return float(np.mean(per_label)), per_label

def per_class_metrics(y_true, y_prob, thresholds, strategy):
    predicted = (y_prob >= thresholds).astype(int)
    rows = []
    for j, label in enumerate(LABELS):
        positives = int(y_true[:, j].sum())
        negatives = len(y_true) - positives
        auc = roc_auc_score(y_true[:, j], y_prob[:, j]) if positives and negatives else np.nan
        ap = average_precision_score(y_true[:, j], y_prob[:, j]) if positives else np.nan
        tn, fp, fn, tp = confusion_matrix(
            y_true[:, j], predicted[:, j], labels=[0, 1]
        ).ravel()
        rows.append({
            "label": label, "positive_support": positives,
            "roc_auc": auc, "average_precision": ap,
            "f1": f1_score(y_true[:, j], predicted[:, j], zero_division=0),
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "threshold": float(thresholds[j]), "threshold_strategy": strategy,
        })
    return pd.DataFrame(rows)
