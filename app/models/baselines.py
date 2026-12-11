from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def make_logistic(seed=42):
    # class_weight='balanced' counters the class imbalance of early-warning labels
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


def make_random_forest(seed=42, n_estimators=180, max_depth=10, min_samples_leaf=2):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  class_weight="balanced", random_state=seed, n_jobs=-1)
