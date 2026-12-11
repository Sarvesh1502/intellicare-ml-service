"""SHAP feature attributions for the classical models only.

Logistic Regression: exact SHAP values for a linear model with independent features,
    phi_j = coef_j * (x_j - E[x_j]), in log-odds units, with E[x] = training-set feature means.
    This equals what ``shap.LinearExplainer`` returns with that background, computed directly so
    it needs no optional dependency and is exactly testable (sum(phi) + base = logit(p)).
Random Forest: ``shap.TreeExplainer`` (probability units for the positive class).

SHAP describes how the model's output depends on its input features. It does not establish
causality, and it is a different technique from temporal attention weights (see attention.py).
"""
from __future__ import annotations

import numpy as np


def linear_shap(model, X, background_mean):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    coef = np.asarray(model.coef_, dtype=float).reshape(-1)
    mu = np.asarray(background_mean, dtype=float).reshape(-1)
    values = (X - mu) * coef
    base = float(np.asarray(model.intercept_).reshape(-1)[0] + coef @ mu)
    return values, base, "log_odds"


def tree_shap(model, X):
    import shap  # optional at import time; required to explain tree models
    X = np.atleast_2d(np.asarray(X, dtype=float))
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        values = np.asarray(sv[-1])
    else:
        arr = np.asarray(sv)
        values = arr[..., -1] if arr.ndim == 3 else arr
    ev = explainer.expected_value
    base = float(np.asarray(ev).reshape(-1)[-1])
    return values.reshape(X.shape[0], -1), base, "probability"


def explain(kind, model, X, background_mean=None):
    if kind == "logistic_regression":
        return linear_shap(model, X, background_mean)
    if kind == "random_forest":
        return tree_shap(model, X)
    raise ValueError(f"SHAP is not provided for model kind {kind!r}")


def global_importance(values, names, top=None):
    """Model-level view: mean |SHAP| per feature over a set of (test) windows."""
    imp = np.abs(np.asarray(values)).mean(0)
    order = np.argsort(-imp)
    rows = [{"feature": names[i], "mean_abs_shap": float(imp[i])} for i in order]
    return rows[:top] if top else rows
