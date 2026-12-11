"""Pure-logic regression tests for model-specific risk classification."""
import json, math
from pathlib import Path
from app.inference.risk import classify_risk, moderate_threshold, MODERATE_BAND_FRACTION

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / 'artifacts' / 'synthetic-v1' / 'manifest.json').read_text(encoding='utf-8'))
THRESHOLDS = {r['model'].lower().replace('-', '_'): r['metrics']['threshold'] for r in MANIFEST['results']}
# Values recorded by the training run (train_phase3.threshold: validation-F1 maximisation, 0.01 grid).
EXPECTED = {'logistic_regression': 0.70, 'random_forest': 0.56, 'lstm': 0.83, 'gru': 0.66, 'lstm_attention': 0.86}


def expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('expected ValueError was not raised')


def test_manifest_thresholds_are_the_recorded_training_thresholds():
    assert set(THRESHOLDS) == set(EXPECTED)
    for name, value in EXPECTED.items():
        assert math.isclose(THRESHOLDS[name], value, abs_tol=1e-12), (name, THRESHOLDS[name], value)


def test_high_boundary_below_at_above_for_every_model():
    for name, t in THRESHOLDS.items():
        assert classify_risk(math.nextafter(t, 0.0), t) == 'MODERATE', name   # immediately below
        assert classify_risk(t, t) == 'HIGH', name                            # at (matches training rule p >= threshold)
        assert classify_risk(math.nextafter(t, 1.0), t) == 'HIGH', name       # immediately above


def test_moderate_boundary_below_at_above_for_every_model():
    for name, t in THRESHOLDS.items():
        m = moderate_threshold(t)
        assert classify_risk(math.nextafter(m, 0.0), t) == 'LOW', name
        assert classify_risk(m, t) == 'MODERATE', name
        assert classify_risk(math.nextafter(m, 1.0), t) == 'MODERATE', name


def test_extremes_and_model_specific_behaviour():
    for name, t in THRESHOLDS.items():
        assert classify_risk(0.0, t) == 'LOW', name
        assert classify_risk(1.0, t) == 'HIGH', name
    # the same score is classified differently by different models
    assert classify_risk(0.60, THRESHOLDS['random_forest']) == 'HIGH'
    assert classify_risk(0.60, THRESHOLDS['logistic_regression']) == 'MODERATE'
    assert classify_risk(0.60, THRESHOLDS['lstm_attention']) == 'MODERATE'
    assert classify_risk(0.30, THRESHOLDS['logistic_regression']) == 'LOW'      # old shared cutoff would say MODERATE
    assert classify_risk(0.80, THRESHOLDS['lstm']) == 'MODERATE'                # old shared cutoff would say HIGH


def test_high_is_exactly_the_models_positive_prediction_rule():
    for name, t in THRESHOLDS.items():
        for k in range(0, 101):
            p = k / 100
            assert (classify_risk(p, t) == 'HIGH') == (p >= t), (name, p)


def test_band_fraction_is_documented_default():
    assert MODERATE_BAND_FRACTION == 0.5


def test_invalid_scores_and_thresholds_are_rejected():
    for bad in [float('nan'), float('inf'), -0.01, 1.01, None, 'x', True]:
        expect_value_error(lambda b=bad: classify_risk(b, 0.7))
    for bad in [0.0, -0.1, 1.5, float('nan'), None]:
        expect_value_error(lambda b=bad: classify_risk(0.5, b))
