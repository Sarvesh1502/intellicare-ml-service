import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss

def evaluate(y_true, probability, threshold=0.5):
    pred = (probability >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, probability)) if len(np.unique(y_true)) > 1 else None,
        "brier_score": float(brier_score_loss(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    out["sensitivity_recall"] = float(tp/(tp+fn)) if tp+fn else 0.0
    out["specificity"] = float(tn/(tn+fp)) if tn+fp else 0.0
    return out
