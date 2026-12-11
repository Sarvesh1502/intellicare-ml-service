"""Inference with saved artifacts only — never retrains.

One ``TrainedModelPredictionEngine`` per (dataset version, model). Everything it needs
(features, window length, imputation/scaling values, threshold) comes from the version's
``manifest.json`` and the artifact file, so training and inference cannot drift apart.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np

from app.inference.ordering import order_observations, raw_timestamp
from app.inference.risk import classify_risk, moderate_threshold
from app.preprocessing.features import aggregate, aggregate_names

MODEL_NAMES = ['logistic_regression', 'random_forest', 'lstm', 'gru', 'lstm_attention']
DISPLAY = {'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest', 'lstm': 'LSTM',
           'gru': 'GRU', 'lstm_attention': 'LSTM-Attention'}
ARTIFACT_FILE = {'logistic_regression': 'logistic_regression.joblib', 'random_forest': 'random_forest.joblib',
                 'lstm': 'lstm.pt', 'gru': 'gru.pt', 'lstm_attention': 'lstm_attention.pt'}


class PredictionEngine:
    def predict(self, time_series):
        raise NotImplementedError


def _key(name):
    return str(name).lower().replace('-', '_')


def _row_values(row):
    vals = getattr(row, 'values', None)
    if isinstance(vals, dict):
        return vals
    if isinstance(row, dict):
        return row.get('values', row)
    return {}


def _raw_matrix(series, features):
    return np.asarray([[np.nan if _row_values(r).get(f) is None else float(_row_values(r)[f]) for f in features]
                       for r in series], dtype=np.float32)


def _forward_fill(x):
    x = x.copy()
    for j in range(x.shape[1]):
        for i in range(1, x.shape[0]):
            if not np.isfinite(x[i, j]):
                x[i, j] = x[i - 1, j]
    return x


def _normalize(series, meta, x=None):
    """Impute missing values with the TRAINING imputation values, then apply the TRAINING scaling."""
    if x is None:
        x = _raw_matrix(series, meta['features'])
    imp = np.asarray(meta['impute_values'], dtype=np.float32)
    mean = np.asarray(meta['mean'], dtype=np.float32)
    scale = np.asarray(meta['scale'], dtype=np.float32)
    x = np.where(np.isfinite(x), x, imp)
    return (x - mean) / np.where(scale == 0, 1, scale)


class ArtifactVersionError(RuntimeError):
    """Raised in strict mode when an artifact was saved with a different scikit-learn version."""


def load_joblib_checked(path, strict=False):
    """Load a scikit-learn pickle and report any library-version mismatch.

    Returns (object, warnings). In strict mode a mismatch raises ArtifactVersionError.
    """
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', InconsistentVersionWarning)
        obj = joblib.load(path)
    found = sorted({f'{w.message.estimator_name} pickled with scikit-learn {w.message.original_sklearn_version}, '
                    f'running {w.message.current_sklearn_version}'
                    for w in caught if isinstance(w.message, InconsistentVersionWarning)})
    if found and strict:
        raise ArtifactVersionError(f'{Path(path).name}: ' + '; '.join(found))
    return obj, found


def load_manifest(version_dir):
    with open(Path(version_dir) / 'manifest.json', encoding='utf-8') as f:
        return json.load(f)


class TrainedModelPredictionEngine(PredictionEngine):
    def __init__(self, artifact_dir, model_name, manifest=None, strict_versions=False):
        self.dir = Path(artifact_dir)
        self.version_warnings = []
        self.kind = _key(model_name)
        if self.kind not in MODEL_NAMES:
            raise ValueError(f'Unknown model {model_name!r}')
        manifest = manifest or load_manifest(self.dir)
        result = next((r for r in manifest['results'] if _key(r['model']) == self.kind), None)
        if result is None:
            raise FileNotFoundError(f'{self.kind} is not part of the manifest in {self.dir}')
        pre = manifest.get('preprocessing', {})
        feats = manifest['features']
        self.version = result['version']
        self.dataset_version = manifest.get('dataset_id', self.version)
        self.sequence_length = int(manifest.get('sequence_length') or manifest.get('input_window_hours') or 12)
        self.horizon = manifest.get('prediction_horizon') or manifest.get('prediction_horizon_hours')
        self.forward_fill = bool(pre.get('forward_fill', False))
        self.meta = {'features': feats,
                     'impute_values': pre.get('impute_values', [0] * len(feats)),
                     'mean': pre.get('mean', [0] * len(feats)), 'scale': pre.get('scale', [1] * len(feats))}
        self.threshold = result['metrics']['threshold']
        self.metrics = result['metrics']
        self.explanation_meta = result.get('explanation')
        path = self.dir / ARTIFACT_FILE[self.kind]
        if not path.exists():
            raise FileNotFoundError(f'Artifact missing: {path}')
        if self.kind in ('logistic_regression', 'random_forest'):
            pack, self.version_warnings = load_joblib_checked(path, strict_versions)
            self.model = pack['model']
            self.meta.update({'impute_values': pack['impute_values'], 'mean': pack['mean'], 'scale': pack['scale']})
            # Background for LR SHAP: training-set mean of the aggregated features. v1 artifacts predate
            # this and were explained against an all-zeros background; keep that for reproducibility.
            self.shap_background = pack.get('shap_background_mean') or pre.get('shap_background_mean')
        else:
            import torch
            from app.models.sequence import LSTMClassifier, GRUClassifier
            from app.models.attention import TemporalAttentionLSTM
            ck = torch.load(path, map_location='cpu', weights_only=False)
            cls = {'lstm': LSTMClassifier, 'gru': GRUClassifier, 'lstm_attention': TemporalAttentionLSTM}[self.kind]
            self.model = cls(len(feats), ck['hidden_size'], ck['num_layers'], ck['dropout'])
            self.model.load_state_dict(ck['state_dict'])
            self.model.eval()

    def window(self, time_series):
        ordered = order_observations(time_series)
        if len(ordered) < self.sequence_length:
            raise ValueError(f'At least {self.sequence_length} observations are required for trained inference')
        window = ordered[-self.sequence_length:]
        raw = _raw_matrix(window, self.meta['features'])
        if self.forward_fill:
            # causal: earlier observations (including ones before the window) fill later gaps
            full = _forward_fill(_raw_matrix(ordered, self.meta['features']))
            raw = full[-self.sequence_length:]
        return window, _normalize(window, self.meta, raw)

    def predict(self, time_series):
        window, x = self.window(time_series)
        attention, explanation, base_value, units = [], [], None, None
        if self.kind in ('logistic_regression', 'random_forest'):
            z = aggregate(x)
            p = float(self.model.predict_proba(z)[0, 1])
            names = aggregate_names(self.meta['features'])
            from app.explainability.shap_utils import linear_shap, tree_shap
            if self.kind == 'logistic_regression':
                bg = self.shap_background if self.shap_background is not None else np.zeros(z.shape[1])
                values, base_value, units = linear_shap(self.model, z, bg)
            else:
                values, base_value, units = tree_shap(self.model, z)
            explanation = [{'feature': f, 'shap_value': float(v)} for f, v in zip(names, values.reshape(-1))]
            explanation.sort(key=lambda d: -abs(d['shap_value']))
            method = 'SHAP'
        else:
            import torch
            xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if self.kind == 'lstm_attention':
                    logit, w = self.model(xt, True)
                    attention = w.squeeze(0).tolist()
                else:
                    logit = self.model(xt)
                p = float(torch.sigmoid(logit).item())
            method = 'temporal_attention' if self.kind == 'lstm_attention' else 'SHAP unavailable for this model'
        p = min(max(p, 0.0), 1.0)
        return {'risk_score': p, 'risk_level': classify_risk(p, self.threshold),
                'decision_threshold': self.threshold, 'moderate_threshold': moderate_threshold(self.threshold),
                'window_start': raw_timestamp(window[0]), 'window_end': raw_timestamp(window[-1]),
                'sequence_length': self.sequence_length, 'prediction_horizon': self.horizon,
                'model_key': self.kind, 'model_name': DISPLAY[self.kind], 'model_version': self.version,
                'feature_contributions': explanation, 'explanation_method': method,
                'explanation_units': units, 'explanation_base_value': base_value,
                'attention_weights': attention, 'status': 'EXPERIMENTAL', 'data_mode': 'SYNTHETIC'}


class ModelRegistry:
    """Loads every model of one dataset version and records per-model load errors."""

    def __init__(self, artifact_root, version, strict_versions=False):
        self.root, self.version = Path(artifact_root), version
        self.dir = self.root / version
        self.engines, self.errors, self.manifest = {}, {}, None
        self.version_warnings = {}
        try:
            self.manifest = load_manifest(self.dir)
        except Exception as exc:  # noqa: BLE001 - reported via /health
            self.errors['manifest'] = f'{type(exc).__name__}: {exc}'
            return
        for name in MODEL_NAMES:
            try:
                eng = TrainedModelPredictionEngine(self.dir, name, self.manifest, strict_versions)
                self.engines[name] = eng
                if eng.version_warnings:
                    self.version_warnings[name] = eng.version_warnings
            except Exception as exc:  # noqa: BLE001
                self.errors[name] = f'{type(exc).__name__}: {exc}'

    @property
    def complete(self):
        return len(self.engines) == len(MODEL_NAMES)

    def available_versions(self):
        return sorted(p.name for p in self.root.iterdir() if (p / 'manifest.json').exists()) if self.root.exists() else []
