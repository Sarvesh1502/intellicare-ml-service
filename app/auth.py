"""API-key check for the ML service (FastAPI-free so it is unit-testable)."""
import hmac


def api_key_valid(provided, expected):
    """Constant-time comparison. An unset expected key means the service runs open (local dev only)."""
    if not expected:
        return True
    if not isinstance(provided, str):
        return False
    return hmac.compare_digest(provided.encode('utf-8'), expected.encode('utf-8'))
