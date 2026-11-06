"""Chronological ordering and timestamp validation for observation series.

Pure Python (no torch / FastAPI imports) so it can be unit-tested anywhere.

Rules
* every observation must carry a non-empty ISO 8601 date-time string (date-only values are rejected)
* ALL observations are validated, including ones that would fall outside the final 12-row window,
  so no invalid observation is ever silently discarded
* timestamps must be unique as instants: '...T10:00:00Z' and '...T10:00:00+00:00' are duplicates.
  Duplicates are rejected (not merged or dropped) because the correct observation is ambiguous
* all timestamps must either carry a UTC offset or none may (mixing cannot be ordered reliably)
* the series is returned in ascending chronological order; the input list is never mutated
Spacing between observations is NOT validated (the models were trained on hourly data).
"""
from datetime import datetime, timezone


class TimestampError(ValueError):
    """Raised for malformed, duplicate or inconsistent timestamps (maps to HTTP 422)."""


def _raw_timestamp(row):
    ts = getattr(row, 'timestamp', None)
    if ts is None and isinstance(row, dict):
        ts = row.get('timestamp')
    return ts


def parse_timestamp(value, index=None):
    where = f'time_series[{index}].timestamp' if index is not None else 'timestamp'
    if not isinstance(value, str) or not value.strip():
        raise TimestampError(f'{where} must be a non-empty ISO 8601 date-time string, got {value!r}')
    text = value.strip()
    if 'T' not in text and ' ' not in text:
        raise TimestampError(f'{where} must include a time of day (ISO 8601 date-time), got {value!r}')
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise TimestampError(f'{where} is not a valid ISO 8601 date-time: {value!r}') from None


def order_observations(series):
    """Return a new list sorted oldest -> newest; raise TimestampError on any problem."""
    series = list(series)
    parsed = [parse_timestamp(_raw_timestamp(row), i) for i, row in enumerate(series)]
    aware = [d.tzinfo is not None and d.utcoffset() is not None for d in parsed]
    if any(aware) and not all(aware):
        raise TimestampError('timestamps must either all include a UTC offset (or Z) or none of them may')
    keys = [d.astimezone(timezone.utc) if a else d for d, a in zip(parsed, aware)]
    seen = {}
    for i, key in enumerate(keys):
        if key in seen:
            raise TimestampError(
                f'duplicate timestamp: time_series[{seen[key]}] and time_series[{i}] both represent {key.isoformat()}')
        seen[key] = i
    return [series[i] for i in sorted(range(len(series)), key=lambda i: keys[i])]


def raw_timestamp(row):
    """Original timestamp string of an observation (for reporting the window used)."""
    return _raw_timestamp(row)
