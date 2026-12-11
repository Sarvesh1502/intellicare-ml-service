"""Training entry point.

    python -m training.train --config configs/config.yaml            # train all five models
    python -m training.train --config configs/config.yaml --models logistic_regression random_forest
    python -m training.train --job JOB-xxxx                           # used by the background job runner

Writes artifacts to <artifact_root>/<dataset_version>/ and prints a JSON summary.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import jobs, settings  # noqa: E402
from app.training.pipeline import run_experiment  # noqa: E402


def summary(manifest):
    return {'run_id': manifest['run_id'], 'dataset_version': manifest['dataset_id'],
            'split_counts': manifest['split_counts'], 'window_counts': manifest['window_counts'],
            'models': [{'model': r['model'], 'threshold': r['metrics']['threshold'],
                        **{k: r['metrics'][k] for k in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc')}}
                       for r in manifest['results']]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/config.yaml')
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--artifact-root')
    ap.add_argument('--job')
    a = ap.parse_args(argv)
    if a.job:
        job = jobs.read(a.job)
        cfg = dict(job['config'])
        cfg.setdefault('artifact_root', str(settings.ARTIFACT_ROOT))
        lines = []

        def log(msg):
            lines.append(str(msg)); print(msg, flush=True)
            jobs.write(a.job, log=lines[-200:])
        jobs.write(a.job, status='RUNNING', started_at=jobs.now())
        try:
            manifest = run_experiment(cfg, log=log)
            jobs.write(a.job, status='COMPLETED', finished_at=jobs.now(), result=summary(manifest))
        except Exception as exc:  # noqa: BLE001
            log(traceback.format_exc())
            jobs.write(a.job, status='FAILED', finished_at=jobs.now(), error=str(exc))
            return 1
        return 0
    cfg = yaml.safe_load(Path(a.config).read_text(encoding='utf-8')) or {}
    if a.models:
        cfg['models'] = a.models
    if a.artifact_root:
        cfg['artifact_root'] = a.artifact_root
    manifest = run_experiment(cfg)
    print(json.dumps(summary(manifest), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
