"""Feature vectors for the classical models, built from one (already scaled) window.

The same function is used in training and inference so the 4 x F feature layout cannot drift.
"""
import numpy as np

AGGREGATES = ("mean", "std", "last", "slope")


def aggregate(X):
    """X: (n, L, F) -> (n, 4F) = [mean | std | last | slope] per feature."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None]
    L = X.shape[1]
    slope = (X[:, -1] - X[:, 0]) / max(L - 1, 1)
    return np.concatenate([X.mean(1), X.std(1), X[:, -1], slope], 1).astype(np.float32)


def aggregate_names(features):
    return [f"{f}__{a}" for a in AGGREGATES for f in features]
