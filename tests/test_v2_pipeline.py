"""Pipeline tests that need only numpy/pandas/scikit-learn (no torch/shap/fastapi)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from app.data.adapter import check_training_dataset
from app.data.generator import FEATURES, generate
from app.evaluation.metrics import evaluate, tune_threshold
from app.explainability.shap_utils import linear_shap, global_importance
from app.preprocessing.features import aggregate, aggregate_names
from app.preprocessing.pipeline import Preprocessor, forward_fill_within_patient
from app.preprocessing.split import patient_level_split, split_patient_ids
from app.preprocessing.windows import SlidingWindowGenerator

ROOT = Path(__file__).resolve().parents[1]
V1 = json.loads((ROOT / 'artifacts' / 'synthetic-v1' / 'manifest.json').read_text(encoding='utf-8'))


# ----------------------------------------------------------------- generator

def test_v1_generator_reproduces_shipped_artifacts_exactly():
    df, _, _ = generate('synthetic-v1')
    assert len(df) == V1['records'] == 7560
    dist = df.synthetic_deterioration.value_counts(normalize=True).sort_index()
    assert math.isclose(dist[1], V1['validation']['target_distribution']['1'])
    tr, va, te = split_patient_ids(df.patient_id.unique(), seed=42)
    assert (tr, va, te) == (V1['split_patient_ids']['train'], V1['split_patient_ids']['validation'], V1['split_patient_ids']['test'])
    s = StandardScaler().fit(df[df.patient_id.isin(tr)][FEATURES])
    assert np.allclose(s.mean_, V1['preprocessing']['mean']) and np.allclose(s.scale_, V1['preprocessing']['scale'])


def test_v2_is_deterministic_has_missingness_and_latent_labels():
    a, pa, _ = generate('synthetic-v2', patients=40)
    b, pb, _ = generate('synthetic-v2', patients=40)
    pd.testing.assert_frame_equal(a, b)
    assert a[FEATURES].isna().mean().mean() > 0.02
    # event state is absorbing and agrees with the patient-level onset hour
    for pid, g in a.groupby('patient_id'):
        s = g.deteriorated.to_numpy()
        assert (np.diff(s) >= 0).all()
        onset = pa.set_index('patient_id').loc[pid, 'event_onset_hour']
        assert (s.any()) == (not pd.isna(onset))
    assert 0 < pa.event_onset_hour.notna().mean() < 1


# ----------------------------------------------------------------- validation of the target

def _frame(target):
    rows = [{'patient_id': f'p{i % 12}', 'timestamp': f'2026-01-01T{i // 12:02d}:00:00Z', 'heart_rate': 80.0, 'deteriorated': t}
            for i, t in enumerate(target)]
    return pd.DataFrame(rows)


def _check(df):
    return check_training_dataset(df, patient_col='patient_id', timestamp_col='timestamp', features=['heart_rate'],
                                  target_col='deteriorated', label_mode='event_state')


def test_target_must_be_binary_and_two_class():
    assert not _check(_frame([0, 2] * 12))['ok']
    assert not _check(_frame([0] * 24))['ok']
    assert _check(_frame([0] * 12 + [1] * 12))['ok']


def test_missing_columns_and_duplicates_are_rejected():
    df = _frame([0] * 12 + [1] * 12)
    assert 'Missing required columns' in _check(df.drop(columns=['deteriorated']))['errors'][0]
    dup = pd.concat([df, df.iloc[:1]])
    assert any('duplicate' in e for e in _check(dup)['errors'])


# ----------------------------------------------------------------- windows / labels

def test_event_state_labels_exclude_post_onset_and_censored_windows():
    # 10 rows, onset at row 7; L=3, H=2
    df = pd.DataFrame({'patient_id': 'p', 'timestamp': pd.date_range('2026-01-01', periods=10, freq='h'),
                       'f': np.arange(10.0), 'deteriorated': [0] * 7 + [1] * 3})
    X, y, meta = SlidingWindowGenerator(3, 2, target_col='deteriorated', label_mode='event_state').build(df, ['f'])
    ends = [int(x[-1, 0]) for x in X]
    assert ends == [2, 3, 4, 5, 6]          # no window ends at/after onset (row 7)
    assert y.tolist() == [0, 0, 0, 1, 1]
    # without an event, the last H windows are censored (horizon not observed)
    df2 = df.assign(deteriorated=0)
    X2, y2, _ = SlidingWindowGenerator(3, 2, target_col='deteriorated', label_mode='event_state').build(df2, ['f'])
    assert [int(x[-1, 0]) for x in X2] == [2, 3, 4, 5, 6, 7] and y2.sum() == 0


def test_windows_never_cross_patients():
    df = pd.DataFrame({'patient_id': ['a'] * 5 + ['b'] * 5, 'timestamp': list(range(5)) * 2,
                       'f': [1.0] * 5 + [2.0] * 5, 'deteriorated': [0] * 10})
    X, _, meta = SlidingWindowGenerator(3, 1, target_col='deteriorated', label_mode='event_state').build(df, ['f'])
    for x, m in zip(X, meta):
        assert len(set(x[:, 0].tolist())) == 1 and x[0, 0] == (1.0 if m['patient_id'] == 'a' else 2.0)


# ----------------------------------------------------------------- leakage-safe preprocessing

def test_preprocessor_fits_on_train_only():
    train = pd.DataFrame({'x': [1.0, 2.0, 3.0, np.nan]})
    other = pd.DataFrame({'x': [1000.0, np.nan]})
    pre = Preprocessor(['x']).fit(train)
    before = pre.metadata()
    out = pre.transform(other)
    assert pre.metadata() == before                      # transforming other data does not refit
    assert before['impute_values'] == [2.0]              # train median
    assert math.isclose(out[1, 0], (2.0 - before['mean'][0]) / before['scale'][0])


def test_forward_fill_is_causal_and_within_patient():
    df = pd.DataFrame({'patient_id': ['a', 'a', 'a', 'b'], 'timestamp': [0, 1, 2, 0], 'x': [np.nan, 5.0, np.nan, np.nan]})
    out = forward_fill_within_patient(df, ['x']).reset_index(drop=True)
    assert np.isnan(out.x[0]) and out.x[2] == 5.0 and np.isnan(out.x[3])  # no backward fill, no cross-patient fill


def test_split_is_patient_disjoint_and_row_order_independent():
    df, _, _ = generate('synthetic-v2', patients=50)
    (a, b, c), ids = patient_level_split(df, return_ids=True)
    (a2, b2, c2), ids2 = patient_level_split(df.sample(frac=1, random_state=1), return_ids=True)
    assert ids == ids2
    assert not set(a.patient_id) & set(b.patient_id) and not set(a.patient_id) & set(c.patient_id)


# ----------------------------------------------------------------- metrics and explainability

def test_metrics_report_more_than_accuracy():
    y = np.array([0] * 90 + [1] * 10)
    p = np.r_[np.linspace(0, .6, 90), np.linspace(.4, 1, 10)]
    m = evaluate(y, p, tune_threshold(y, p))
    for k in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'confusion_matrix', 'roc_curve', 'specificity'):
        assert k in m
    assert sum(map(sum, m['confusion_matrix'])) == 100
    assert m['roc_curve']['fpr'][0] == 0.0 and m['roc_curve']['tpr'][-1] == 1.0
    # an all-negative classifier is 90% accurate but useless — the other metrics expose it
    z = evaluate(y, np.zeros(100), 0.5)
    assert z['accuracy'] == 0.9 and z['recall'] == 0 and z['f1'] == 0


def test_linear_shap_is_exact():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)); y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    m = LogisticRegression().fit(X, y)
    vals, base, units = linear_shap(m, X[:5], X.mean(0))
    logit = np.log(m.predict_proba(X[:5])[:, 1] / m.predict_proba(X[:5])[:, 0])
    assert units == 'log_odds' and np.allclose(vals.sum(1) + base, logit)
    top = global_importance(np.abs(linear_shap(m, X, X.mean(0))[0]), ['a', 'b', 'c', 'd'])
    assert top[0]['feature'] == 'a'


def test_aggregate_layout_matches_names():
    X = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    z = aggregate(X)
    assert z.shape == (2, 8) and len(aggregate_names(['a', 'b'])) == 8
    assert aggregate_names(['a', 'b'])[:2] == ['a__mean', 'b__mean']
    assert z[0, 4] == X[0, -1, 0]  # 'a__last'
