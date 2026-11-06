from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def aggregate_windows(X):
    # Leakage-safe aggregation: the window is already restricted to one patient/time interval.
    return X.mean(axis=1).astype("float32")

def make_logistic():
    return LogisticRegression(max_iter=2000, class_weight="balanced")

def make_random_forest(seed=42):
    return RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced", n_jobs=-1)
