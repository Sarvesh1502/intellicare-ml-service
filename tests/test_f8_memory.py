"""F8: the memory measurement must never report an incomplete measurement as complete."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_measurement_script_reports_stages_and_completeness(tmp_path):
    out = tmp_path / 'mem.json'
    subprocess.run([sys.executable, 'scripts/measure_memory.py', '--version', 'synthetic-v1', '--predictions', '2',
                    '--json', str(out)], cwd=ROOT, check=True, capture_output=True, timeout=600)
    r = json.loads(out.read_text())
    names = [s['stage'] for s in r['stages']]
    for required in ('import torch', 'import shap', 'FastAPI app + models loaded', 'predictions, all five models', 'cohort export (largest response)'):
        assert required in names
    assert r['peak_mb'] > 50
    have_all = all(importlib.util.find_spec(m) for m in ('torch', 'shap', 'fastapi'))
    assert r['complete'] == have_all, 'a measurement without torch/shap/fastapi must be marked incomplete'
    if not have_all:
        assert any(s['status'] == 'SKIPPED' for s in r['stages'])


def test_render_yaml_does_not_present_free_plan_as_verified():
    text = (ROOT / 'render.yaml').read_text()
    assert 'UNVERIFIED' in text and '1c-2g' in text
    assert (ROOT / 'docs' / 'MEMORY.md').exists()
