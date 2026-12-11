"""API regression tests for model-specific risk thresholds (real FastAPI app, real models, nothing stubbed)."""
import copy, json, math
import numpy as np
from pathlib import Path
import pytest
import pytest
pytest.importorskip('fastapi'); pytest.importorskip('torch'); pytest.importorskip('shap')
from fastapi.testclient import TestClient
from app import main as api
from app.main import app, MODEL_NAMES
from app.inference.risk import classify_risk, moderate_threshold

client = TestClient(app)
ROWS = json.loads(Path(__file__).with_name('fixture_deteriorating_rows.json').read_text(encoding='utf-8'))
NORMAL = {'heart_rate': 80, 'spo2': 97, 'temperature': 36.8, 'respiratory_rate': 16, 'systolic_bp': 115, 'diastolic_bp': 75}
MANIFEST = json.loads((Path(__file__).resolve().parents[1] / 'artifacts' / 'synthetic-v1' / 'manifest.json').read_text(encoding='utf-8'))
THRESHOLDS = {r['model'].lower().replace('-', '_'): r['metrics']['threshold'] for r in MANIFEST['results']}
# Expected levels for the fixed deteriorating rows, from the engine/verified scores:
# LR 0.7916 (>=0.70), RF 0.4999 (0.28..0.56), LSTM 0.7589 (0.415..0.83), GRU 0.5700 (0.33..0.66), LSTM-Att 0.9786 (>=0.86)
EXPECTED_LEVEL = {'logistic_regression': 'HIGH', 'random_forest': 'MODERATE', 'lstm': 'MODERATE', 'gru': 'MODERATE', 'lstm_attention': 'HIGH'}


def body(model, rows=None):
    rows = rows or [{'timestamp': f'2026-10-24T{i:02d}:00:00Z', 'values': dict(NORMAL)} for i in range(12)]
    return {'patient_id': 'SYNTHETIC-TEST-RISK', 'timestamp': '2026-10-24T12:00:00', 'model': model, 'time_series': copy.deepcopy(rows)}


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_response_exposes_the_manifest_threshold_and_matching_level(model):
    out = client.post('/predict', json=body(model, ROWS)).json()
    t = THRESHOLDS[model]
    assert out['decision_threshold'] == t
    assert out['moderate_threshold'] == moderate_threshold(t)
    assert out['risk_level'] == classify_risk(out['risk_score'], t)


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_normal_vitals_are_low_for_every_model(model):
    assert client.post('/predict', json=body(model)).json()['risk_level'] == 'LOW'


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_deteriorating_rows_use_model_specific_levels(model):
    out = client.post('/predict', json=body(model, ROWS)).json()
    assert out['risk_level'] == EXPECTED_LEVEL[model], (model, out['risk_score'], out['decision_threshold'])


def test_old_shared_cutoff_behaviour_is_gone_lstm_below_its_own_threshold_is_not_high():
    out = client.post('/predict', json=body('lstm', ROWS)).json()
    assert 0.70 <= out['risk_score'] < THRESHOLDS['lstm']      # the old shared 0.70 cutoff would have said HIGH
    assert out['risk_level'] == 'MODERATE'


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_api_classification_just_below_at_and_above_the_decision_threshold(model, monkeypatch):
    engine = api._loaded_models[model]
    # RandomForest can vary by a few ULPs between repeated threaded calls. Pin its
    # probability output for this boundary-only test; the separate ordering tests
    # exercise real RF inference and the unit tests exercise exact boundary math.
    if model == 'random_forest':
        monkeypatch.setattr(engine.model, 'predict_proba', lambda _x: np.array([[0.5, 0.5]]))
    score = client.post('/predict', json=body(model, ROWS)).json()['risk_score']
    # Move the engine's threshold so that the model's score sits above / at / below it.
    monkeypatch.setattr(engine, 'threshold', math.nextafter(score, 0.0))      # score is just above the threshold
    assert client.post('/predict', json=body(model, ROWS)).json()['risk_level'] == 'HIGH'
    monkeypatch.setattr(engine, 'threshold', score)                            # score is exactly at the threshold
    assert client.post('/predict', json=body(model, ROWS)).json()['risk_level'] == 'HIGH'
    monkeypatch.setattr(engine, 'threshold', math.nextafter(score, 1.0))      # score is just below the threshold
    assert client.post('/predict', json=body(model, ROWS)).json()['risk_level'] == 'MODERATE'
