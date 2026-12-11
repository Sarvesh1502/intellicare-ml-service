"""API tests for the new endpoints (need fastapi + torch + shap: run in the service environment)."""
import importlib

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('torch')
pytest.importorskip('shap')
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    from app import settings, main
    monkeypatch.setattr(settings, 'API_KEY', 'test-key')
    return TestClient(main.app)


def test_health_is_public_and_reports_auth(client):
    r = client.get('/health')
    assert r.status_code == 200 and r.json()['auth_required'] is True


def test_protected_endpoints_require_key(client):
    for path in ('/experiments', '/explain/global', '/models', '/jobs'):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={'X-API-Key': 'test-key'}).status_code == 200
    assert client.post('/predict', json={}).status_code == 401


def test_export_matches_generator(client):
    r = client.get('/datasets/synthetic-v1/export', headers={'X-API-Key': 'test-key'})
    body = r.json()
    assert r.status_code == 200 and len(body['rows']) == 7560 and len(body['patients']) == 105
    assert {p['split'] for p in body['patients']} == {'train', 'validation', 'test'}


def test_training_disabled_by_default(client):
    assert client.post('/train', json={}, headers={'X-API-Key': 'test-key'}).status_code == 403


def test_experiments_include_roc_and_confusion(client):
    exps = client.get('/experiments', headers={'X-API-Key': 'test-key'}).json()['experiments']
    assert len(exps) == 5
    for e in exps:
        assert 'roc_curve' in e['metrics'] and len(e['metrics']['confusion_matrix']) == 2
