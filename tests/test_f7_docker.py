"""F7: the Docker image must install the CPU-only PyTorch build, never the CUDA build."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / 'Dockerfile').read_text()
CPU_INDEX = 'https://download.pytorch.org/whl/cpu'


def run_lines():
    return [l for l in re.sub(r'\\\n', ' ', DOCKERFILE).splitlines() if l.strip().startswith('RUN ')]


def test_torch_installed_only_from_cpu_index_before_other_requirements():
    runs = run_lines()
    torch_idx = next(i for i, l in enumerate(runs) if 'TORCH_SPEC' in l or ' torch' in l)
    req_idx = next(i for i, l in enumerate(runs) if '-r requirements.txt' in l)
    assert f'--index-url {CPU_INDEX}' in runs[torch_idx]
    assert torch_idx < req_idx


def test_no_extra_index_url_in_any_command():
    assert all('--extra-index-url' not in l for l in run_lines())


def test_build_fails_on_cuda_or_nvidia_packages_or_sklearn_mismatch():
    assert "torch.version.cuda is None" in DOCKERFILE
    assert re.search(r"grep -i '\^nvidia-'.*exit 1", re.sub(r'\\\n', ' ', DOCKERFILE))
    assert 'scikit-learn==' in DOCKERFILE and 'sklearn.__version__ == pin' in DOCKERFILE


def test_torch_spec_consistent_with_requirements():
    spec = re.search(r'ARG TORCH_SPEC="([^"]+)"', DOCKERFILE).group(1).replace(' ', '')
    req = next(l.split('#')[0].strip() for l in (ROOT / 'requirements.txt').read_text().splitlines() if l.startswith('torch'))
    assert spec == req.replace(' ', '')


def test_dockerignore_excludes_local_state():
    ignored = (ROOT / '.dockerignore').read_text().split()
    for item in ('.git', '.venv', '.env', 'artifacts/.jobs'):
        assert item in ignored


def _docker_available():
    if not shutil.which('docker') or os.getenv('INTELLICARE_DOCKER_BUILD_TEST') != '1':
        return False
    return subprocess.run(['docker', 'info'], capture_output=True).returncode == 0


@pytest.mark.skipif(not _docker_available(), reason='needs a Docker daemon and INTELLICARE_DOCKER_BUILD_TEST=1')
def test_real_image_is_cpu_only():
    subprocess.run(['docker', 'build', '-t', 'intellicare-ml-test', str(ROOT)], check=True)
    out = subprocess.run(['docker', 'run', '--rm', 'intellicare-ml-test', 'python', '-c',
                          'import torch,sklearn;print(torch.version.cuda, sklearn.__version__)'],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == 'None' and out[1] == '1.8.0'
