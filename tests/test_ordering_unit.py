"""Pure-logic regression tests for chronological ordering (no torch / FastAPI needed)."""
import random
from types import SimpleNamespace as NS
from app.inference.ordering import order_observations, parse_timestamp, TimestampError


def obs(ts): return NS(timestamp=ts, values={'heart_rate': 80})


def hourly(n, start_hour=0):
    return [f'2026-10-24T{start_hour + i:02d}:00:00' for i in range(n)]


def expect_error(fn, *fragments):
    try:
        fn()
    except TimestampError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError('expected TimestampError was not raised')


def test_reversed_input_is_returned_in_chronological_order():
    ts = hourly(12)
    out = order_observations([obs(t) for t in reversed(ts)])
    assert [o.timestamp for o in out] == ts


def test_shuffled_input_is_returned_in_chronological_order():
    ts = hourly(20)
    shuffled = ts[:]; random.Random(7).shuffle(shuffled)
    assert [o.timestamp for o in order_observations([obs(t) for t in shuffled])] == ts


def test_the_twelve_most_recent_observations_are_selected_not_the_last_twelve_received():
    ts = hourly(20)
    received = list(reversed(ts))                      # newest first: "last 12 received" would be the OLDEST 12
    window = order_observations([obs(t) for t in received])[-12:]
    assert [o.timestamp for o in window] == ts[-12:]


def test_input_list_is_not_mutated():
    received = [obs(t) for t in reversed(hourly(5))]
    before = [o.timestamp for o in received]
    order_observations(received)
    assert [o.timestamp for o in received] == before


def test_dict_rows_are_supported():
    rows = [{'timestamp': t, 'values': {}} for t in reversed(hourly(3))]
    assert [r['timestamp'] for r in order_observations(rows)] == hourly(3)


def test_offsets_are_ordered_by_instant_not_by_text():
    a = '2026-10-24T10:00:00+05:30'   # 04:30Z
    b = '2026-10-24T06:00:00Z'         # 06:00Z
    c = '2026-10-24T07:00:00+00:00'   # 07:00Z
    assert [o.timestamp for o in order_observations([obs(c), obs(b), obs(a)])] == [a, b, c]


def test_duplicate_timestamp_is_rejected_not_dropped():
    expect_error(lambda: order_observations([obs('2026-10-24T10:00:00'), obs('2026-10-24T11:00:00'), obs('2026-10-24T10:00:00')]),
                 'duplicate timestamp', 'time_series[0]', 'time_series[2]')


def test_same_instant_in_different_notation_is_a_duplicate():
    expect_error(lambda: order_observations([obs('2026-10-24T10:00:00Z'), obs('2026-10-24T10:00:00+00:00')]), 'duplicate timestamp')


def test_invalid_timestamp_formats_are_rejected():
    for bad in ['not-a-date', '', '   ', '2026-10-24', '1698150000', '2026-13-45T10:00:00', None, 12345]:
        expect_error(lambda b=bad: order_observations([obs('2026-10-24T09:00:00'), obs(b)]), 'time_series[1].timestamp')


def test_missing_timestamp_attribute_is_rejected():
    expect_error(lambda: order_observations([NS(values={})]), 'time_series[0].timestamp')


def test_mixed_naive_and_timezone_aware_timestamps_are_rejected():
    expect_error(lambda: order_observations([obs('2026-10-24T09:00:00'), obs('2026-10-24T10:00:00Z')]), 'all include a UTC offset')


def test_invalid_observation_outside_the_final_window_is_still_rejected():
    ts = hourly(20)
    bad = [obs('garbage')] + [obs(t) for t in ts]       # would be dropped by a naive "take last 12"
    expect_error(lambda: order_observations(bad), 'time_series[0].timestamp')


def test_parse_timestamp_accepts_iso_variants():
    for ok in ['2026-10-24T10:00:00', '2026-10-24T10:00:00Z', '2026-10-24T10:00:00+05:30', '2026-10-24 10:00:00', '2026-10-24T10:00:00.250']:
        parse_timestamp(ok)
