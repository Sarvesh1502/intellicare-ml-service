"""Background training jobs.

Each job runs ``python -m training.train --job <id>`` in a separate process, so the API process
never blocks on training. Job state is a JSON file under JOB_DIR (status, log tail, result).
One job at a time: a second request while one is running gets HTTP 409.
"""
from __future__ import annotations

import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app import settings


def _path(job_id: str) -> Path:
    if not job_id.replace('-', '').isalnum():
        raise ValueError('invalid job id')
    return settings.JOB_DIR / f'{job_id}.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(job_id, **fields):
    p = _path(job_id)
    data = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'job_id': job_id}
    data.update(fields)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    tmp.replace(p)
    return data


def read(job_id):
    p = _path(job_id)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def list_jobs():
    if not settings.JOB_DIR.exists():
        return []
    jobs = [json.loads(p.read_text(encoding='utf-8')) for p in settings.JOB_DIR.glob('*.json')]
    return sorted(jobs, key=lambda j: j.get('created_at', ''), reverse=True)


def running():
    return [j for j in list_jobs() if j.get('status') in ('QUEUED', 'RUNNING')]


def start(config: dict) -> dict:
    if running():
        raise RuntimeError('A training job is already running')
    job_id = 'JOB-' + uuid.uuid4().hex[:12]
    write(job_id, status='QUEUED', created_at=now(), config=config, log=[])
    log_file = settings.JOB_DIR / f'{job_id}.log'
    with open(log_file, 'w', encoding='utf-8') as out:
        subprocess.Popen([sys.executable, '-m', 'training.train', '--job', job_id],
                         cwd=str(settings.ROOT), stdout=out, stderr=subprocess.STDOUT)
    return read(job_id)
