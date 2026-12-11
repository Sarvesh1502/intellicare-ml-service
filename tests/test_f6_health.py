"""F6: /health must return an unhealthy HTTP status when required artifacts fail to load."""
from types import SimpleNamespace

import pytest

from app.health import REQUIRED_MODELS, health_status
from app.inference.engine import ModelRegistry
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KW = dict(auth_required=True, training_enabled=False, scientific_label='x')


def fake_registry(loaded, errors=None, warnings=None):
    engine = SimpleNamespace(sequence_length=12, horizon=3)
    return SimpleNamespace(version='synthetic-vX', engines={m: engine for m in loaded}, errors=errors or {},
                           manifest={'run_id': 'RUN-1'}, version_warnings=warnings or {},
                           available_versions=lambda: ['synthetic-vX'])


def test_all_models_loaded_is_healthy():
    code, body = health_status(fake_registry(REQUIRED_MODELS), **KW)
    assert code == 200 and body['ok'] is True and body['model_artifacts_loaded'] is True
    assert body['run_id'] == 'RUN-1' and body['sequence_length'] == 12


@pytest.mark.parametrize('missing', REQUIRED_MODELS)
def test_any_missing_model_is_unhealthy(missing):
    loaded = [m for m in REQUIRED_MODELS if m != missing]
    code, body = health_status(fake_registry(loaded, {missing: 'FileNotFoundError: x'}), **KW)
    assert code == 503 and body['ok'] is False and body['missing_models'] == [missing]
    assert body['load_errors'] == {missing: 'FileNotFoundError: x'}


def test_missing_manifest_is_unhealthy(tmp_path):
    reg = ModelRegistry(tmp_path, 'synthetic-v9')
    code, body = health_status(reg, **KW)
    assert code == 503 and 'manifest' in body['load_errors'] and len(body['missing_models']) == 5


def test_strict_version_mismatch_is_unhealthy():
    import sklearn
    if sklearn.__version__ == '1.8.0':
        pytest.skip('runtime matches the artifact version')
    reg = ModelRegistry(ROOT / 'artifacts', 'synthetic-v1', strict_versions=True)
    code, body = health_status(reg, **KW)
    assert code == 503 and 'logistic_regression' in body['missing_models']


def test_non_strict_version_warnings_are_reported_but_not_fatal():
    code, body = health_status(fake_registry(REQUIRED_MODELS, warnings={'random_forest': ['pickled with 1.8.0']}), **KW)
    assert code == 200 and body['version_warnings'] == {'random_forest': ['pickled with 1.8.0']}


def test_partial_v2_classical_only_set_is_unhealthy(tmp_path):
    from app.training.pipeline import run_experiment
    run_experiment({'generator': {'patients': 120}, 'sequence_length': 8, 'prediction_horizon': 4,
                    'models': ['logistic_regression'], 'artifact_root': str(tmp_path)}, log=lambda *_: None)
    code, body = health_status(ModelRegistry(tmp_path, 'synthetic-v2'), **KW)
    assert code == 503 and body['loaded_models'] == ['logistic_regression']
    assert set(body['missing_models']) == set(REQUIRED_MODELS) - {'logistic_regression'}


def test_http_endpoint_returns_503(monkeypatch, tmp_path):
    pytest.importorskip('fastapi'); pytest.importorskip('torch'); pytest.importorskip('shap')
    from fastapi.testclient import TestClient
    from app import main, settings
    monkeypatch.setattr(settings, 'MODEL_VERSION', 'does-not-exist')
    main._registries.clear()
    try:
        r = TestClient(main.app).get('/health')
        assert r.status_code == 503 and r.json()['ok'] is False
    finally:
        main._registries.clear()
