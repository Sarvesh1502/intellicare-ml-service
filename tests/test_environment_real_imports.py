"""Guard: the real test run must use the REAL torch / shap / fastapi (nothing stubbed)."""
import importlib


def _assert_real(name, attr):
    mod = importlib.import_module(name)
    assert getattr(mod, '__file__', None), f'{name} has no __file__ - looks like a stub'
    assert getattr(mod, '__version__', None), f'{name} has no __version__ - looks like a stub'
    assert hasattr(mod, attr), f'{name} lacks {attr} - looks like a stub'
    return mod


def test_torch_is_real():
    torch = _assert_real('torch', 'nn')
    assert isinstance(torch.nn.Module, type) and torch.nn.Module is not object
    assert torch.tensor([1.0]).sum().item() == 1.0


def test_shap_is_real():
    shap = _assert_real('shap', 'TreeExplainer')
    assert hasattr(shap, 'LinearExplainer')


def test_fastapi_is_real():
    fastapi = _assert_real('fastapi', 'FastAPI')
    from fastapi.testclient import TestClient
    assert TestClient is not None
