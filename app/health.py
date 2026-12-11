"""Readiness decision for GET /health, kept free of FastAPI so it can be unit-tested anywhere.

Healthy (HTTP 200) only when every required model of the served version loaded. Otherwise
HTTP 503, so Render's health check (which treats any 2xx/3xx as healthy) does not route traffic
to a service that cannot predict.
"""
from app.inference.engine import MODEL_NAMES

REQUIRED_MODELS = tuple(MODEL_NAMES)


def health_status(reg, *, auth_required, training_enabled, scientific_label):
    body = {'service': 'intellicare-ml-service', 'dataset': reg.version, 'model_version': reg.version,
            'loaded_models': sorted(reg.engines.keys()), 'required_models': list(REQUIRED_MODELS),
            'available_versions': reg.available_versions(), 'auth_required': auth_required,
            'training_enabled': training_enabled, 'scientific_label': scientific_label,
            'version_warnings': getattr(reg, 'version_warnings', {})}
    missing = [m for m in REQUIRED_MODELS if m not in reg.engines]
    if missing:
        return 503, {**body, 'ok': False, 'status': 'UNAVAILABLE', 'model_artifacts_loaded': False,
                     'error': 'trained_artifacts_not_fully_loaded', 'missing_models': missing,
                     'load_errors': reg.errors}
    first = next(iter(reg.engines.values()))
    return 200, {**body, 'ok': True, 'status': 'EXPERIMENTAL', 'model_artifacts_loaded': True,
                 'sequence_length': first.sequence_length, 'prediction_horizon': first.horizon,
                 'run_id': (reg.manifest or {}).get('run_id')}
