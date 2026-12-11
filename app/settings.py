"""Runtime settings, all from environment variables (never hardcoded secrets)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_ROOT = Path(os.getenv('INTELLICARE_ARTIFACT_ROOT', ROOT / 'artifacts'))
# Which trained dataset version /predict serves by default.
MODEL_VERSION = os.getenv('INTELLICARE_MODEL_VERSION', 'synthetic-v1')
# Shared secret the IntelliCare backend sends as X-API-Key. If unset, the service runs open
# (local development only) and /health says so.
API_KEY = os.getenv('ML_API_KEY', '')
# Training on the web instance is opt-in; it runs in a subprocess so requests are never blocked.
ALLOW_TRAINING = os.getenv('ML_ALLOW_TRAINING', 'false').lower() in ('1', 'true', 'yes')
JOB_DIR = Path(os.getenv('INTELLICARE_JOB_DIR', ARTIFACT_ROOT / '.jobs'))
CORS_ORIGINS = [o.strip() for o in os.getenv('ML_CORS_ORIGINS', '').split(',') if o.strip()]
SCIENTIFIC_LABEL = 'Synthetic-data experiment — not clinical evidence.'
# When true, a model artifact pickled with a different scikit-learn version than the one installed
# is treated as a load failure (so /health reports unhealthy) instead of a warning.
STRICT_ARTIFACT_VERSIONS = os.getenv('ML_STRICT_ARTIFACT_VERSIONS', 'false').lower() in ('1', 'true', 'yes')
