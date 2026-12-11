"""End-to-end training -> artifacts -> reload -> inference without retraining."""
import json

import joblib
import numpy as np
import pytest

from app.inference.engine import TrainedModelPredictionEngine
from app.training.pipeline import run_experiment

SMALL = {'dataset_version': 'synthetic-v2', 'generator': {'patients': 120}, 'sequence_length': 8,
         'prediction_horizon': 4, 'models': ['logistic_regression'], 'deep': {'hidden_size': 8, 'num_layers': 1,
         'dropout': 0.0, 'learning_rate': 0.01, 'batch_size': 256, 'epochs': 2, 'patience': 1}}


def _series(df, pid, n):
    g = df[df.patient_id == pid].head(n)
    return [{'timestamp': t.strftime('%Y-%m-%dT%H:%M:%SZ') if hasattr(t, 'strftime') else str(t),
             'values': {f: (None if np.isnan(g.iloc[i][f]) else float(g.iloc[i][f])) for f in
                        ['heart_rate', 'spo2', 'temperature', 'respiratory_rate', 'systolic_bp', 'diastolic_bp']}}
            for i, t in enumerate(g.timestamp)]


def test_classical_training_writes_reloadable_artifacts(tmp_path):
    m = run_experiment({**SMALL, 'artifact_root': str(tmp_path)}, log=lambda *_: None)
    d = tmp_path / 'synthetic-v2'
    saved = json.loads((d / 'manifest.json').read_text())
    assert saved['run_id'] == m['run_id'] and saved['preprocessing']['fit_scope'] == 'TRAIN_ONLY'
    ids = saved['split_patient_ids']
    assert not set(ids['train']) & set(ids['test']) and not set(ids['train']) & set(ids['validation'])
    r = saved['results'][0]
    assert r['explanation']['type'] == 'SHAP' and r['explanation']['global']
    assert 0 < r['metrics']['threshold'] < 1 and 'roc_curve' in r['metrics']
    assert not list(tmp_path.glob('.staging-*'))

    # Load and predict without retraining; the same saved model must give the same probability
    from app.data.generator import generate
    df, _, _ = generate('synthetic-v2', patients=120)
    eng = TrainedModelPredictionEngine(d, 'logistic_regression')
    assert eng.sequence_length == 8
    out = eng.predict(_series(df, ids['test'][0], 20))
    pack = joblib.load(d / 'logistic_regression.joblib')
    _, x = eng.window(_series(df, ids['test'][0], 20))
    from app.preprocessing.features import aggregate
    assert np.isclose(out['risk_score'], pack['model'].predict_proba(aggregate(x))[0, 1])
    assert out['explanation_method'] == 'SHAP' and len(out['feature_contributions']) == 24
    assert np.isclose(sum(c['shap_value'] for c in out['feature_contributions']) + out['explanation_base_value'],
                      np.log(out['risk_score'] / (1 - out['risk_score'])))


def test_inference_forward_fills_missing_values(tmp_path):
    run_experiment({**SMALL, 'artifact_root': str(tmp_path)}, log=lambda *_: None)
    eng = TrainedModelPredictionEngine(tmp_path / 'synthetic-v2', 'logistic_regression')
    base = [{'timestamp': f'2026-01-01T{i:02d}:00:00Z', 'values': {f: v for f, v in zip(eng.meta['features'], [90, 95, 37.5, 20, 110, 70])}} for i in range(10)]
    gap = [dict(p, values=dict(p['values'])) for p in base]
    gap[-1]['values']['heart_rate'] = None        # last value missing -> carried forward (90), not the train median
    _, a = eng.window(base)
    _, b = eng.window(gap)
    assert np.allclose(a, b)


def test_failed_run_leaves_no_partial_artifacts(tmp_path):
    with pytest.raises(ValueError):
        run_experiment({**SMALL, 'artifact_root': str(tmp_path), 'sequence_length': 70}, log=lambda *_: None)
    assert not (tmp_path / 'synthetic-v2').exists() and not list(tmp_path.glob('.staging-*'))


def test_unknown_model_and_bad_lengths_are_rejected():
    with pytest.raises(ValueError):
        run_experiment({**SMALL, 'models': ['xgboost']})
    with pytest.raises(ValueError):
        run_experiment({**SMALL, 'sequence_length': 1})


def test_all_five_models_train_and_reload(tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('shap')
    cfg = {**SMALL, 'models': ['logistic_regression', 'random_forest', 'lstm', 'gru', 'lstm_attention'],
           'artifact_root': str(tmp_path)}
    m = run_experiment(cfg, log=lambda *_: None)
    assert [r['model'] for r in m['results']] == cfg['models']
    from app.data.generator import generate
    df, _, _ = generate('synthetic-v2', patients=120)
    series = _series(df, m['split_patient_ids']['test'][0], 12)
    for name in cfg['models']:
        out = TrainedModelPredictionEngine(tmp_path / 'synthetic-v2', name).predict(series)
        assert 0 <= out['risk_score'] <= 1
        if name == 'lstm_attention':
            assert len(out['attention_weights']) == 8 and np.isclose(sum(out['attention_weights']), 1, atol=1e-5)
            assert out['explanation_method'] == 'temporal_attention' and out['feature_contributions'] == []
        if name == 'random_forest':
            assert out['explanation_method'] == 'SHAP'
