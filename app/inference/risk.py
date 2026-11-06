"""Model-specific risk classification.

HIGH      score >= the model's recorded decision threshold (manifest `metrics.threshold`).
          This is exactly the rule used to compute that model's reported confusion matrix
          (`pred = p >= threshold`), so HIGH == "the model's own positive prediction".
MODERATE  MODERATE_BAND_FRACTION * threshold <= score < threshold   (a "watch" band below the cutoff)
LOW       score < MODERATE_BAND_FRACTION * threshold

The model thresholds come from the training run (validation-set F1 maximisation on a 0.01 grid,
see train_phase3.threshold) and are read from artifacts/manifest.json - nothing is hard-coded.
MODERATE_BAND_FRACTION is a DESIGN CHOICE of this service, not derived from data and not clinically
validated. Scores are uncalibrated outputs of class-weighted models trained on synthetic data.
"""
import math

MODERATE_BAND_FRACTION = 0.5


def moderate_threshold(threshold, fraction=MODERATE_BAND_FRACTION):
    return threshold * fraction


def classify_risk(score, threshold, fraction=MODERATE_BAND_FRACTION):
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f'risk score must be a finite probability in [0, 1], got {score!r}')
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError(f'decision threshold must be in (0, 1], got {threshold!r}')
    if score >= threshold:
        return 'HIGH'
    if score >= moderate_threshold(threshold, fraction):
        return 'MODERATE'
    return 'LOW'
