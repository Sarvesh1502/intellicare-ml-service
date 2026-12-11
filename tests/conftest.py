import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The original regression tests pin the shipped synthetic-v1 artifacts (their thresholds and
# expected levels are v1-specific). New-version behaviour is tested explicitly in test_v2_*.py.
os.environ.setdefault('INTELLICARE_MODEL_VERSION', 'synthetic-v1')
os.environ.pop('ML_API_KEY', None)
