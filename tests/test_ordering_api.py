"""API regression tests for chronological ordering (real FastAPI app, real models, nothing stubbed)."""
import copy, json, random
from pathlib import Path
import pytest
import pytest
pytest.importorskip('fastapi'); pytest.importorskip('torch'); pytest.importorskip('shap')
from fastapi.testclient import TestClient
from app.main import app, MODEL_NAMES

client = TestClient(app)
ROWS = json.loads(Path(__file__).with_name('fixture_deteriorating_rows.json').read_text(encoding='utf-8'))   # 12 hourly rows, oldest first
NORMAL = {'heart_rate': 80, 'spo2': 97, 'temperature': 36.8, 'respiratory_rate': 16, 'systolic_bp': 115, 'diastolic_bp': 75}
# Logistic Regression score for ROWS in chronological order (verified through the engine class before this fix;
# before the fix the REVERSED rows scored 0.0000163).
LR_SCORE_CHRONOLOGICAL = 0.7916021693673869


def payload(rows, model='lstm_attention'):
    return {'patient_id': 'SYNTHETIC-TEST-ORDER', 'timestamp': '2026-10-24T12:00:00', 'model': model, 'time_series': copy.deepcopy(rows)}


def post(rows, model):
    return client.post('/predict', json=payload(rows, model))


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_reversed_input_gives_identical_prediction(model):
    forward = post(ROWS, model); reverse = post(list(reversed(ROWS)), model)
    assert forward.status_code == 200 and reverse.status_code == 200, (forward.text, reverse.text)
    f, r = forward.json(), reverse.json()
    # Floating-point inference can differ by a few ULPs across equivalent request orderings.
    assert f['risk_score'] == pytest.approx(r['risk_score'], rel=1e-12, abs=1e-12)
    assert f['risk_level'] == r['risk_level']
    assert f['attention_weights'] == r['attention_weights']
    assert f['feature_contributions'] == r['feature_contributions']


@pytest.mark.parametrize('model', MODEL_NAMES)
def test_shuffled_input_gives_identical_prediction(model):
    shuffled = ROWS[:]; random.Random(3).shuffle(shuffled)
    assert shuffled != ROWS
    assert post(shuffled, model).json()['risk_score'] == pytest.approx(
        post(ROWS, model).json()['risk_score'], rel=1e-12, abs=1e-12)


def test_logistic_regression_reversed_input_no_longer_collapses():
    reverse = post(list(reversed(ROWS)), 'logistic_regression').json()
    assert reverse['risk_score'] == pytest.approx(LR_SCORE_CHRONOLOGICAL, abs=1e-6)
    assert reverse['risk_score'] > 0.5          # the pre-fix value for reversed input was 0.0000163


def test_window_bounds_report_the_oldest_and_newest_observation_used():
    body = post(list(reversed(ROWS)), 'gru').json()
    assert body['window_start'] == ROWS[0]['timestamp']
    assert body['window_end'] == ROWS[-1]['timestamp']


@pytest.mark.parametrize('model', ['logistic_regression', 'lstm'])
def test_the_twelve_most_recent_observations_are_used_when_more_are_sent(model):
    older = [{'timestamp': f'2026-01-02T{8 + i:02d}:00:00Z', 'values': dict(NORMAL)} for i in range(8)]   # 08:00..15:00, before ROWS (16:00..)
    many = older + ROWS
    shuffled = many[:]; random.Random(11).shuffle(shuffled)
    got = post(shuffled, model).json()
    assert got['risk_score'] == post(ROWS, model).json()['risk_score']
    assert got['window_start'] == ROWS[0]['timestamp'] and got['window_end'] == ROWS[-1]['timestamp']


def test_duplicate_timestamp_is_rejected_with_422():
    rows = copy.deepcopy(ROWS); rows[5]['timestamp'] = rows[4]['timestamp']
    r = post(rows, 'gru')
    assert r.status_code == 422 and 'duplicate timestamp' in r.json()['detail']


def test_same_instant_with_different_notation_is_rejected_as_duplicate():
    rows = copy.deepcopy(ROWS); rows[1]['timestamp'] = rows[0]['timestamp'].replace('Z', '+00:00')
    r = post(rows, 'gru')
    assert r.status_code == 422 and 'duplicate timestamp' in r.json()['detail']


@pytest.mark.parametrize('bad', ['not-a-date', '', '2026-01-03', '1698150000', '2026-13-45T10:00:00'])
def test_invalid_timestamp_format_is_rejected_with_422(bad):
    rows = copy.deepcopy(ROWS); rows[3]['timestamp'] = bad
    r = post(rows, 'lstm')
    assert r.status_code == 422 and 'time_series[3].timestamp' in r.json()['detail']


def test_mixed_timezone_and_naive_timestamps_are_rejected_with_422():
    rows = copy.deepcopy(ROWS); rows[0]['timestamp'] = rows[0]['timestamp'].replace('Z', '')
    r = post(rows, 'gru')
    assert r.status_code == 422 and 'UTC offset' in r.json()['detail']


def test_invalid_observation_outside_the_final_window_is_not_silently_discarded():
    older = [{'timestamp': 'garbage', 'values': dict(NORMAL)}] + [{'timestamp': f'2026-01-02T{9 + i:02d}:00:00Z', 'values': dict(NORMAL)} for i in range(6)]
    r = post(older + ROWS, 'logistic_regression')
    assert r.status_code == 422 and 'time_series[0].timestamp' in r.json()['detail']


def test_missing_feature_in_an_observation_outside_the_window_is_still_rejected():
    older = [{'timestamp': f'2026-01-02T{9 + i:02d}:00:00Z', 'values': dict(NORMAL)} for i in range(6)]
    del older[0]['values']['spo2']
    r = post(older + ROWS, 'logistic_regression')
    assert r.status_code == 422 and 'spo2' in r.json()['detail']
