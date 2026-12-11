"""F5: the runtime scikit-learn version must match the version the shipped artifacts were pickled with."""
import re
from pathlib import Path

import pytest
import sklearn

from app.inference.engine import ArtifactVersionError, ModelRegistry, load_joblib_checked

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'artifacts' / 'synthetic-v1'
PICKLES = ['logistic_regression.joblib', 'random_forest.joblib']


def pinned(name):
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        line = line.split('#')[0].strip()
        if re.match(rf'^{re.escape(name)}\s*[=<>!~]', line, re.I):
            return line
    return None


def pickle_sklearn_versions(path):
    """Versions recorded inside the pickle (sklearn stores `_sklearn_version` in each estimator's state)."""
    data = Path(path).read_bytes()
    return set(m.decode() for m in re.findall(rb'_sklearn_version.{1,12}?(\d+\.\d+\.\d+)', data, re.S))


def test_scikit_learn_is_pinned_exactly_to_the_artifact_version():
    line = pinned('scikit-learn')
    assert line and re.fullmatch(r'scikit-learn==\d+\.\d+\.\d+', line.replace(' ', '')), line
    version = line.split('==')[1]
    for f in PICKLES:
        assert pickle_sklearn_versions(V1 / f) == {version}, f


def test_numpy_major_version_matches_the_pickles():
    # random_forest.joblib references numpy._core, which exists only in NumPy >= 2.
    assert b'numpy._core' in (V1 / 'random_forest.joblib').read_bytes()
    assert re.search(r'numpy>=2(\.\d+)*,<3', pinned('numpy').replace(' ', ''))


def test_original_upper_bounds_restored():
    assert pinned('pandas').replace(' ', '') == 'pandas>=2.2,<3'
    assert pinned('pyarrow').replace(' ', '') == 'pyarrow>=17,<22'


RUNTIME_MATCHES = sklearn.__version__ == pinned('scikit-learn').split('==')[1]


@pytest.mark.skipif(RUNTIME_MATCHES, reason='runtime already matches the pin; no mismatch to detect')
def test_mismatch_is_reported_and_strict_mode_refuses_to_load():
    _, found = load_joblib_checked(V1 / 'random_forest.joblib', strict=False)
    assert found and all('1.8.0' in f for f in found)
    with pytest.raises(ArtifactVersionError):
        load_joblib_checked(V1 / 'random_forest.joblib', strict=True)
    reg = ModelRegistry(ROOT / 'artifacts', 'synthetic-v1', strict_versions=True)
    assert 'logistic_regression' in reg.errors and 'random_forest' in reg.errors
    assert 'ArtifactVersionError' in reg.errors['random_forest']
    assert not reg.complete


@pytest.mark.skipif(not RUNTIME_MATCHES, reason=f'needs {pinned("scikit-learn")} installed (runtime is {sklearn.__version__})')
def test_pinned_runtime_loads_artifacts_without_warnings_in_strict_mode():
    for f in PICKLES:
        _, found = load_joblib_checked(V1 / f, strict=True)
        assert found == []


def test_new_runs_record_library_versions(tmp_path):
    from app.training.pipeline import run_experiment
    import joblib
    m = run_experiment({'generator': {'patients': 120}, 'sequence_length': 8, 'prediction_horizon': 4,
                        'models': ['logistic_regression'], 'artifact_root': str(tmp_path)}, log=lambda *_: None)
    assert m['library_versions']['scikit-learn'] == sklearn.__version__
    pack = joblib.load(tmp_path / 'synthetic-v2' / 'logistic_regression.joblib')
    assert pack['library_versions']['scikit-learn'] == sklearn.__version__
