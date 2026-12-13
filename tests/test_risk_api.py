
"""API regression tests for model-specific risk thresholds."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('fastapi')
torch = pytest.importorskip('torch')
pytest.importorskip('shap')

from fastapi.testclient import TestClient

from app import main as api
from app.main import app, MODEL_NAMES
from app.inference.risk import classify_risk, moderate_threshold


client = TestClient(app)

ROWS = json.loads(
    Path(__file__).with_name('fixture_deteriorating_rows.json')
    .read_text(encoding='utf-8')
)

NORMAL = {
    'heart_rate': 80,
    'spo2': 97,
    'temperature': 36.8,
    'respiratory_rate': 16,
    'systolic_bp': 115,
    'diastolic_bp': 75
}

MANIFEST = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / 'artifacts'
        / 'synthetic-v1'
        / 'manifest.json'
    ).read_text(encoding='utf-8')
)

THRESHOLDS = {
    r['model'].lower().replace('-', '_'): r['metrics']['threshold']
    for r in MANIFEST['results']
}

# Expected levels for the fixed deteriorating rows.
EXPECTED_LEVEL = {
    'logistic_regression': 'HIGH',
    'random_forest': 'MODERATE',
    'lstm': 'MODERATE',
    'gru': 'MODERATE',
    'lstm_attention': 'HIGH'
}


def body(model, rows=None):
    rows = rows or [
        {
            'timestamp': f'2026-10-24T{i:02d}:00:00Z',
            'values': dict(NORMAL)
        }
        for i in range(12)
    ]

    return {
        'patient_id': 'SYNTHETIC-TEST-RISK',
        'timestamp': '2026-10-24T12:00:00',
        'model': model,
        'time_series': copy.deepcopy(rows)
    }


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_response_exposes_the_manifest_threshold_and_matching_level(model):
    out = client.post('/predict', json=body(model, ROWS)).json()

    threshold = THRESHOLDS[model]

    assert out['decision_threshold'] == threshold
    assert out['moderate_threshold'] == moderate_threshold(threshold)
    assert out['risk_level'] == classify_risk(
        out['risk_score'],
        threshold
    )


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_normal_vitals_are_low_for_every_model(model):
    out = client.post('/predict', json=body(model)).json()

    assert out['risk_level'] == 'LOW'


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_deteriorating_rows_use_model_specific_levels(model):
    out = client.post('/predict', json=body(model, ROWS)).json()

    assert out['risk_level'] == EXPECTED_LEVEL[model], (
        model,
        out['risk_score'],
        out['decision_threshold']
    )


def test_old_shared_cutoff_behaviour_is_gone_lstm_below_its_own_threshold_is_not_high():
    out = client.post('/predict', json=body('lstm', ROWS)).json()

    assert 0.70 <= out['risk_score'] < THRESHOLDS['lstm']
    assert out['risk_level'] == 'MODERATE'


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_api_classification_just_below_at_and_above_the_decision_threshold(
    model,
    monkeypatch
):
    engine = api.registry().engines[model]

    # Fix the probability at exactly 0.5 for deterministic boundary testing.
    if model in ('logistic_regression', 'random_forest'):
        monkeypatch.setattr(
            engine.model,
            'predict_proba',
            lambda _x: np.array([[0.5, 0.5]])
        )

    elif model in ('lstm', 'gru'):
        monkeypatch.setattr(
            engine.model,
            'forward',
            lambda _x: torch.zeros(1)
        )

    elif model == 'lstm_attention':

        def fixed_attention_forward(_x, return_attention=False):
            logits = torch.zeros(1)

            weights = torch.full(
                (1, engine.sequence_length),
                1.0 / engine.sequence_length
            )

            return (
                (logits, weights)
                if return_attention
                else logits
            )

        monkeypatch.setattr(
            engine.model,
            'forward',
            fixed_attention_forward
        )

    # sigmoid(0) = exactly 0.5
    score = 0.5

    # Case 1: Score is just above threshold -> HIGH
    monkeypatch.setattr(
        engine,
        'threshold',
        math.nextafter(score, 0.0)
    )

    out = client.post('/predict', json=body(model, ROWS)).json()

    assert out['risk_score'] == score
    assert out['risk_level'] == 'HIGH'

    # Case 2: Score equals threshold -> HIGH
    monkeypatch.setattr(engine, 'threshold', score)

    out = client.post('/predict', json=body(model, ROWS)).json()

    assert out['risk_score'] == score
    assert out['risk_level'] == 'HIGH'

    # Case 3: Score is just below threshold -> MODERATE
    monkeypatch.setattr(
        engine,
        'threshold',
        math.nextafter(score, 1.0)
    )

    out = client.post('/predict', json=body(model, ROWS)).json()

    assert out['risk_score'] == score
    assert out['risk_level'] == 'MODERATE'
