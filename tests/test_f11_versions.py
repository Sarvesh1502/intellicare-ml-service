"""F11: model/dataset version validation. Malformed -> 422, unavailable -> 404, never a fallback."""
import json
from pathlib import Path

import pytest

from app.data.generator import generate
from app.versions import (VersionError, available_versions, check_format, check_generator_version,
                          resolve_model_version)

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
MALFORMED = ['../artifacts', '..', 'synthetic/v1', 'Synthetic-V1', 'synthetic v1', '', ' synthetic-v1', 'x' * 65,
             '-synthetic', 'synthetic-v1\n', '%2e%2e', 'synthetic-v1;rm', None, 123]


@pytest.mark.parametrize('bad', MALFORMED)
def test_malformed_versions_are_rejected(bad):
    if bad == '':
        return  # empty means "not requested" for resolve_model_version (tested below)
    with pytest.raises(VersionError) as e:
        check_format(bad)
    assert e.value.status == 422


def test_available_versions_lists_only_valid_dirs_with_manifest(tmp_path):
    (tmp_path / 'good-v1').mkdir(); (tmp_path / 'good-v1' / 'manifest.json').write_text('{}')
    (tmp_path / 'no-manifest').mkdir()
    (tmp_path / 'Bad Name').mkdir(); (tmp_path / 'Bad Name' / 'manifest.json').write_text('{}')
    (tmp_path / '.staging-x').mkdir(); (tmp_path / '.staging-x' / 'manifest.json').write_text('{}')
    assert available_versions(tmp_path) == ['good-v1']
    assert available_versions(tmp_path / 'missing') == []


def test_resolve_valid_missing_malformed_unavailable():
    assert resolve_model_version('synthetic-v1', artifact_root=ART, default='synthetic-v1') == 'synthetic-v1'
    # missing -> the configured served version (explicit, reported in every response)
    assert resolve_model_version(None, artifact_root=ART, default='synthetic-v1') == 'synthetic-v1'
    assert resolve_model_version('', artifact_root=ART, default='synthetic-v1') == 'synthetic-v1'
    with pytest.raises(VersionError) as e:
        resolve_model_version('../artifacts/synthetic-v1', artifact_root=ART, default='synthetic-v1')
    assert e.value.status == 422
    for unavailable in ('synthetic-v2', 'synthetic-v9', 'v1'):  # well-formed but no artifacts here
        with pytest.raises(VersionError) as e:
            resolve_model_version(unavailable, artifact_root=ART, default='synthetic-v1')
        assert e.value.status == 404 and 'synthetic-v1' in e.value.message


def test_generator_accepts_only_exact_known_versions():
    assert check_generator_version('synthetic-v2') == 'synthetic-v2'
    for v in ('synthetic-v2-anything', 'synthetic-v3', 'synthetic-v2x'):
        with pytest.raises(VersionError) as e:
            check_generator_version(v)
        assert e.value.status == 404
        with pytest.raises(ValueError):
            generate(v)  # the generator itself also refuses (was: any name starting with synthetic-v2)


def test_training_config_validates_dataset_version():
    from app.training.pipeline import ExperimentConfig
    with pytest.raises(VersionError):
        ExperimentConfig.from_dict({'dataset_version': '../escape'})
    with pytest.raises(VersionError) as e:
        ExperimentConfig.from_dict({'dataset_version': 'synthetic-v3'})
    assert e.value.status == 404
    assert ExperimentConfig.from_dict({'dataset_version': 'my-trial.1', 'source': 'file', 'path': 'x.csv'}).dataset_version == 'my-trial.1'


# ---- HTTP level (needs fastapi + torch + shap) --------------------------------------------------
@pytest.fixture()
def client():
    pytest.importorskip('fastapi'); pytest.importorskip('torch'); pytest.importorskip('shap')
    from fastapi.testclient import TestClient
    from app import main
    return TestClient(main.app), main


def _rows(n=12):
    rows = json.loads((ROOT / 'tests' / 'fixture_deteriorating_rows.json').read_text())
    return rows[:max(n, 12)]


def _body(**kw):
    return {'patient_id': 'P1', 'timestamp': '2026-01-01T12:00:00Z', 'model': 'logistic_regression', 'time_series': _rows(), **kw}


def test_http_predict_version_rules(client):
    c, main = client
    ok = c.post('/predict', json=_body(model_version='synthetic-v1'))
    assert ok.status_code == 200 and ok.json()['model_version'] == 'synthetic-v1'
    missing = c.post('/predict', json=_body())
    assert missing.status_code == 200 and missing.json()['model_version'] == main.settings.MODEL_VERSION
    assert c.post('/predict', json=_body(model_version='../artifacts')).status_code == 422
    assert c.post('/predict', json=_body(model_version='synthetic-v9')).status_code == 404
    assert c.post('/predict', json=_body(model='xgboost')).status_code == 422


def test_http_other_endpoints_and_bounded_cache(client):
    c, main = client
    before = set(main._registries)
    assert c.get('/experiments', params={'version': '../..'}).status_code == 422
    assert c.get('/experiments', params={'version': 'nope-v1'}).status_code == 404
    assert c.get('/explain/global', params={'version': 'nope-v1'}).status_code == 404
    assert c.get('/datasets/synthetic-v2x/export').status_code == 404
    assert c.get('/datasets/Synthetic-V1/export').status_code == 422
    assert set(main._registries) == before, 'invalid versions must not be cached'
