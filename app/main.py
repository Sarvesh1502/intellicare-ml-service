"""IntelliCare ML service (FastAPI).

Public:   GET /health
API key:  everything else (header ``X-API-Key: $ML_API_KEY``; open only when ML_API_KEY is unset).
"""
import math
import uuid
from threading import Lock

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import jobs, settings
from app.auth import api_key_valid
from app.health import health_status
from app.versions import VersionError, check_generator_version, resolve_model_version
from app.data.generator import generate
from app.inference.engine import MODEL_NAMES, ModelRegistry, load_manifest
from app.inference.ordering import order_observations
from app.schemas import PredictionRequest, PredictionResponse, ValidationRequest, ValidationResponse, TrainRequest
from app.validation import validate_dataframe

app = FastAPI(title='IntelliCare ML Service', version='2.0.0')
if settings.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_methods=['GET', 'POST'],
                       allow_headers=['content-type', 'x-api-key', 'x-correlation-id'])

_registries = {}
_lock = Lock()


def registry(version=None) -> ModelRegistry:
    """Registry for a VALIDATED version. Raises VersionError for malformed or unavailable versions;
    never substitutes another version. Only validated, existing versions are cached (bounded)."""
    version = resolve_model_version(version, artifact_root=settings.ARTIFACT_ROOT, default=settings.MODEL_VERSION)
    with _lock:
        if version not in _registries:
            _registries[version] = ModelRegistry(settings.ARTIFACT_ROOT, version, settings.STRICT_ARTIFACT_VERSIONS)
        return _registries[version]


def served_registry() -> ModelRegistry:
    """The configured served version, even if its directory is missing (so /health can report it)."""
    version = settings.MODEL_VERSION
    with _lock:
        if version not in _registries:
            _registries[version] = ModelRegistry(settings.ARTIFACT_ROOT, version, settings.STRICT_ARTIFACT_VERSIONS)
        return _registries[version]


served_registry()  # load the served version at startup so /health is a real readiness check
_loaded_models = served_registry().engines  # backward-compatible alias used by older tests


@app.exception_handler(VersionError)
def _version_error(_request, exc: VersionError):
    return JSONResponse(status_code=exc.status, content={'detail': exc.message})


def require_key(x_api_key: str | None = Header(default=None)):
    if not api_key_valid(x_api_key, settings.API_KEY):  # constant-time
        raise HTTPException(status_code=401, detail='Missing or invalid X-API-Key')


@app.get('/health')
def health():
    """200 only when all five models of the served version are loaded; otherwise 503 (see app/health.py)."""
    code, body = health_status(served_registry(), auth_required=bool(settings.API_KEY),
                               training_enabled=settings.ALLOW_TRAINING, scientific_label=settings.SCIENTIFIC_LABEL)
    return JSONResponse(content=body, status_code=code)


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


@app.get('/experiments', dependencies=[Depends(require_key)])
def experiments(version: str | None = None):
    reg = registry(version)
    m = reg.manifest
    if not m:
        return {'experiments': [], 'error': reg.errors.get('manifest')}
    out = []
    for r in m['results']:
        key = r['model'].lower().replace('-', '_')
        out.append({'experiment_id': (m.get('run_id') or 'EXP-SYNTH-001') + '-' + r['model'].upper().replace(' ', '-'),
                    'run_id': m.get('run_id'), 'dataset_version': m['dataset_id'], 'model': r['model'],
                    'model_key': key, 'display_name': r.get('display_name'), 'version': r['version'],
                    'status': r['status'], 'metrics': _clean(r['metrics']),
                    'hyperparameters': _clean(r.get('hyperparameters', {})), 'epochs': r.get('epochs'),
                    'training_seconds': r.get('training_seconds'), 'explanation_type': (r.get('explanation') or {}).get('type')})
    return {'dataset_version': m['dataset_id'], 'run_id': m.get('run_id'), 'created_at': m.get('created_at'),
            'sequence_length': m.get('sequence_length') or m.get('input_window_hours'),
            'prediction_horizon': m.get('prediction_horizon') or m.get('prediction_horizon_hours'),
            'label_semantics': m.get('label_semantics', 'legacy_row_label'),
            'features': m['features'], 'split_counts': m.get('split_counts'), 'window_counts': m.get('window_counts'),
            'scientific_label': m.get('scientific_label', settings.SCIENTIFIC_LABEL), 'experiments': out}


@app.get('/explain/global', dependencies=[Depends(require_key)])
def explain_global(version: str | None = None):
    """Model-level explanations stored at training time (SHAP for LR/RF, mean attention for LSTM-Attention)."""
    reg = registry(version)
    if not reg.manifest:
        raise HTTPException(404, 'No manifest for this version')
    out = {}
    for r in reg.manifest['results']:
        e = r.get('explanation')
        out[r['model'].lower().replace('-', '_')] = e or {'type': 'unavailable',
                                                          'note': 'Model-level explanation was not stored for this (legacy) run.'}
    return {'dataset_version': reg.version, 'explanations': _clean(out),
            'note': 'SHAP values (feature attribution) and attention weights (time-step weighting) are different '
                    'techniques; neither establishes causality.'}


@app.get('/models', dependencies=[Depends(require_key)])
def models():
    reg = served_registry()
    return {'active_version': reg.version, 'available_versions': reg.available_versions(),
            'loaded_models': sorted(reg.engines), 'load_errors': reg.errors}


@app.post('/reload', dependencies=[Depends(require_key)])
def reload_models():
    with _lock:
        _registries.clear()
    return health()


@app.post('/validate', response_model=ValidationResponse, dependencies=[Depends(require_key)])
def validate(req: ValidationRequest):
    if not req.records:
        raise HTTPException(422, 'records must not be empty')
    return validate_dataframe(pd.DataFrame(req.records))


@app.get('/datasets/{version}/export', dependencies=[Depends(require_key)])
def export_dataset(version: str):
    """The exact synthetic cohort used for training, so the app can show the same patients."""
    check_generator_version(version)  # 422 malformed / 404 unknown generator version
    obs, pats, meta = generate(version)
    split = {}
    try:
        man = load_manifest(settings.ARTIFACT_ROOT / version)  # version validated above
        for name, ids in man.get('split_patient_ids', {}).items():
            for pid in ids:
                split[pid] = name
    except FileNotFoundError:
        pass
    obs = obs.copy()
    obs['timestamp'] = pd.to_datetime(obs['timestamp']).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    target = meta['target_column']
    patients = []
    for r in pats.to_dict('records'):
        onset = r.get('event_onset_hour')
        patients.append({'patient_id': r['patient_id'], 'age': r.get('age'), 'sex': r.get('sex'),
                         'trajectory_class': r.get('trajectory_class'), 'split': split.get(r['patient_id']),
                         'event_onset_hour': None if onset is None or (isinstance(onset, float) and math.isnan(onset)) else int(onset)})
    rows = [[r['patient_id'], r['timestamp'], *[None if pd.isna(r[f]) else float(r[f]) for f in meta['features']], int(r[target])]
            for r in obs.to_dict('records')]
    return {'meta': _clean(meta), 'columns': ['patient_id', 'timestamp', *meta['features'], target],
            'patients': _clean(patients), 'rows': rows, 'scientific_label': settings.SCIENTIFIC_LABEL}


@app.post('/train', status_code=202, dependencies=[Depends(require_key)])
def train(req: TrainRequest):
    if not settings.ALLOW_TRAINING:
        raise HTTPException(403, 'Training is disabled on this instance (set ML_ALLOW_TRAINING=true).')
    from app.training.pipeline import ExperimentConfig
    try:
        cfg = ExperimentConfig.from_dict(req.model_dump(exclude_none=True)).__dict__
    except VersionError:
        raise
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e))
    cfg['artifact_root'] = str(settings.ARTIFACT_ROOT)
    try:
        return jobs.start(cfg)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get('/jobs', dependencies=[Depends(require_key)])
def list_jobs():
    return {'jobs': [{k: v for k, v in j.items() if k != 'log'} for j in jobs.list_jobs()]}


@app.get('/jobs/{job_id}', dependencies=[Depends(require_key)])
def get_job(job_id: str):
    try:
        j = jobs.read(job_id)
    except ValueError:
        j = None
    if not j:
        raise HTTPException(404, 'Job not found')
    return j


@app.post('/predict', response_model=PredictionResponse, dependencies=[Depends(require_key)])
def predict(req: PredictionRequest, request: Request):
    model = (req.model or 'lstm_attention').strip().lower().replace('-', '_')
    if model not in MODEL_NAMES:
        raise HTTPException(status_code=422, detail='Unsupported model. Choose one of: ' + ', '.join(MODEL_NAMES))
    reg = registry(req.model_version)  # 422 malformed / 404 unavailable; never another version
    engine = reg.engines.get(model)
    if engine is None:
        raise HTTPException(status_code=503, detail=f'Model {model} is not loaded for version {reg.version}')
    need = engine.sequence_length
    if not req.time_series or len(req.time_series) < need:
        raise HTTPException(status_code=422, detail=f'At least {need} observations are required for trained inference')
    required = set(engine.meta['features'])
    for index, point in enumerate(req.time_series):
        values = point.values or {}
        missing = sorted(required - set(values))
        if missing:
            raise HTTPException(status_code=422, detail=f'time_series[{index}].values is missing required features: ' + ', '.join(missing))
        for feature in required:
            value = values[feature]
            if value is not None and not math.isfinite(float(value)):
                raise HTTPException(status_code=422, detail=f'time_series[{index}].values.{feature} must be finite or null')
    try:
        order_observations(req.time_series)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    correlation_id = request.headers.get('x-correlation-id') or str(uuid.uuid4())
    try:
        result = engine.predict(req.time_series)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail='Prediction failed. Check service logs using the correlation ID.')
    if result['model_version'] != reg.version:  # defence in depth: the answer must come from the requested version
        raise HTTPException(status_code=500, detail='Model version mismatch between request and artifact')
    result['timestamp'] = req.timestamp
    result['correlation_id'] = correlation_id
    result['patient_id'] = req.patient_id
    return result
