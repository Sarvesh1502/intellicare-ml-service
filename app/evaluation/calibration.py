from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

def calibration(y_true, probability, bins=10):
    frac, mean_pred = calibration_curve(y_true, probability, n_bins=bins, strategy="quantile")
    return {"brier_score": float(brier_score_loss(y_true, probability)), "fraction_positive": frac.tolist(), "mean_predicted": mean_pred.tolist()}
