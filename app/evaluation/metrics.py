import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, brier_score_loss, roc_curve,
                             precision_recall_curve)


def tune_threshold(y_true, probability, grid=None):
    """Pick the threshold that maximises F1 on the VALIDATION set (ties -> lowest threshold)."""
    grid = np.round(np.linspace(0.10, 0.90, 81), 2) if grid is None else grid
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y_true, probability >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t


def _downsample_curve(xs, ys, ts, max_points=200):
    n = len(xs)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    clean = [None if t is None or not np.isfinite(float(t)) else float(t) for t in np.asarray(ts, dtype=float)[idx]]
    return [float(x) for x in np.asarray(xs)[idx]], [float(y) for y in np.asarray(ys)[idx]], clean


def evaluate(y_true, probability, threshold=0.5):
    """Full binary evaluation at a fixed (validation-chosen) threshold.

    Accuracy alone is misleading under class imbalance, so precision/recall/F1/ROC-AUC/PR-AUC,
    specificity, Brier score, confusion matrix and curves are always reported together.
    """
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability, dtype=float)
    pred = (probability >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    two_classes = len(np.unique(y_true)) > 1
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if two_classes else None,
        "pr_auc": float(average_precision_score(y_true, probability)) if two_classes else None,
        "brier_score": float(brier_score_loss(y_true, probability)),
        "confusion_matrix": cm.tolist(),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "threshold": float(threshold),
        "support": {"negative": int((y_true == 0).sum()), "positive": int((y_true == 1).sum())},
        "prevalence": float(y_true.mean()) if len(y_true) else None,
    }
    out["sensitivity_recall"] = out["sensitivity"]  # backward-compatible key
    if two_classes:
        fpr, tpr, th = roc_curve(y_true, probability)
        f, t, th = _downsample_curve(fpr, tpr, th)
        out["roc_curve"] = {"fpr": f, "tpr": t, "thresholds": th}
        prec, rec, pth = precision_recall_curve(y_true, probability)
        r, p, pt = _downsample_curve(rec[:-1], prec[:-1], pth)
        out["pr_curve"] = {"recall": r, "precision": p, "thresholds": pt}
    bins = np.linspace(0, 1, 11)
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probability >= lo) & ((probability < hi) if hi < 1 else (probability <= hi))
        if m.any():
            cal.append({"predicted_probability": float(probability[m].mean()),
                        "observed_frequency": float(y_true[m].mean()), "count": int(m.sum())})
    out["calibration_curve"] = cal
    return out
