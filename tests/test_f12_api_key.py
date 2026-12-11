"""F12: the ML API key is compared in constant time and never accepted partially."""
import inspect

from app.auth import api_key_valid


def test_api_key_rules():
    key = 'k' * 43
    assert api_key_valid(key, key)
    for wrong in (None, '', key[:-1], key + 'x', 'K' * 43, key.upper(), 123):
        assert not api_key_valid(wrong, key)
    assert api_key_valid(None, '') and api_key_valid('anything', '')  # unset key: open (local dev only; /health reports it)


def test_uses_constant_time_comparison():
    assert 'compare_digest' in inspect.getsource(api_key_valid)
    main_src = (inspect.getfile(api_key_valid).replace('auth.py', 'main.py'))
    assert 'api_key_valid(x_api_key, settings.API_KEY)' in open(main_src).read()
