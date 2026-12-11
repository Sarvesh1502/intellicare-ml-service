"""Measure the ML service's memory footprint, stage by stage (Linux only).

    python scripts/measure_memory.py                    # served version from INTELLICARE_MODEL_VERSION
    python scripts/measure_memory.py --version synthetic-v1 --predictions 50 --json out.json

Stages: interpreter -> scientific stack -> torch -> shap -> FastAPI app import (loads all models of
the served version, as uvicorn does at startup) -> predictions with every model (incl. SHAP and
attention) -> cohort export (the largest single response). Stages whose packages are missing are
reported as SKIPPED, and the result is then marked INCOMPLETE: an incomplete measurement must not
be used to choose a Render instance size.

For the decisive test, run the real image under the same memory cap as the Render plan:
    docker build -t intellicare-ml . && docker run --rm -m 512m -e ML_API_KEY=x -p 10000:10000 intellicare-ml
and exercise /predict for all five models (see docs/MEMORY.md).
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024
    return float('nan')


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


stages = []


def stage(name, fn):
    t = time.time()
    try:
        detail = fn()
        status = 'OK'
    except ImportError as e:
        detail, status = f'missing package: {e.name}', 'SKIPPED'
    stages.append({'stage': name, 'status': status, 'rss_mb': round(rss_mb(), 1), 'peak_mb': round(peak_mb(), 1),
                   'seconds': round(time.time() - t, 2), 'detail': detail})
    print(f"{name:<38} {status:<8} rss={stages[-1]['rss_mb']:>7.1f} MB  peak={stages[-1]['peak_mb']:>7.1f} MB  {detail or ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default=os.getenv('INTELLICARE_MODEL_VERSION', 'synthetic-v1'))
    ap.add_argument('--predictions', type=int, default=20)
    ap.add_argument('--json')
    a = ap.parse_args()
    os.environ['INTELLICARE_MODEL_VERSION'] = a.version
    state = {}

    stage('interpreter', lambda: None)

    def sci():
        import numpy, pandas, sklearn, joblib  # noqa: F401
        return f'sklearn {sklearn.__version__}'
    stage('numpy/pandas/scikit-learn', sci)

    def tor():
        import torch
        return f'torch {torch.__version__} cuda={torch.version.cuda}'
    stage('import torch', tor)

    def shp():
        import shap
        return f'shap {shap.__version__}'
    stage('import shap', shp)

    def app_import():
        from app import main  # loads every model of the served version, like uvicorn startup
        state['reg'] = main.registry()
        return f"loaded {sorted(state['reg'].engines)}; errors {sorted(state['reg'].errors)}"
    stage('FastAPI app + models loaded', app_import)

    def registry_only():
        if 'reg' in state:
            return 'already loaded by app import'
        from app import settings
        from app.inference.engine import ModelRegistry
        state['reg'] = ModelRegistry(settings.ARTIFACT_ROOT, a.version)
        return f"loaded {sorted(state['reg'].engines)}; errors {sorted(state['reg'].errors)}"
    stage('model registry (without FastAPI)', registry_only)

    def predict():
        from app.data.generator import FEATURES, generate
        df, _, _ = generate(a.version)
        reg = state['reg']
        ran = {}
        for name, eng in reg.engines.items():
            n = 0
            for pid in df.patient_id.unique()[:a.predictions]:
                g = df[df.patient_id == pid].head(24)
                series = [{'timestamp': str(t), 'values': {f: (None if v != v else float(v)) for f, v in zip(FEATURES, row)}}
                          for t, row in zip(g.timestamp, g[FEATURES].to_numpy())]
                try:
                    eng.predict(series); n += 1
                except ImportError:
                    raise
            ran[name] = n
        missing = sorted(set(['logistic_regression', 'random_forest', 'lstm', 'gru', 'lstm_attention']) - set(ran))
        if missing:
            raise ImportError(name='models not loaded: ' + ', '.join(missing))
        return f'predictions per model: {ran}'
    stage('predictions, all five models', predict)

    def export():
        from app.data.generator import generate
        obs, pats, meta = generate(a.version)
        rows = obs.astype(object).where(obs.notna(), None).values.tolist()
        payload = json.dumps({'rows': rows, 'patients': pats.astype(object).where(pats.notna(), None).to_dict('records')}, default=str)
        return f'{a.version}: {len(rows)} rows, {len(payload) / 1e6:.1f} MB JSON'
    stage('cohort export (largest response)', export)

    complete = all(s['status'] == 'OK' for s in stages if s['stage'] != 'model registry (without FastAPI)')
    result = {'version': a.version, 'complete': complete, 'peak_mb': round(peak_mb(), 1), 'stages': stages,
              'python': sys.version.split()[0]}
    print(f"\nPEAK RSS: {result['peak_mb']} MB  -> measurement {'COMPLETE' if complete else 'INCOMPLETE (do not size the instance from this)'}")
    if complete:
        print('Fits a 512 MB plan with 25% headroom' if result['peak_mb'] <= 384 else 'Needs more than 512 MB: use the 1 CPU / 2 GB plan (1c-2g) or larger')
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
