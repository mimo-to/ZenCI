from datetime import timedelta

import pytest
from timedur.iso import parse_iso_duration


def test_fractional_seconds_all_lengths() -> None:
    assert parse_iso_duration("PT0.25S") == timedelta(milliseconds=250)
    assert parse_iso_duration("PT2.123456S") == timedelta(seconds=2, microseconds=123456)
    assert parse_iso_duration("PT0.000009S") == timedelta(microseconds=9)
    assert parse_iso_duration("PT0.1234569S") == timedelta(microseconds=123456)


def test_zero_duration_with_explicit_unit() -> None:
    assert parse_iso_duration("PT0S") == timedelta(0)
    assert parse_iso_duration("P0D") == timedelta(0)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "P",
        "PT",
        "P1DT",
        "P2D T1H",
        "-PT5S",
        "PT-5S",
        "P1M",
        "P1Y",
        "PT1.S",
        "PT1S\n",
        "1H",
    ],
)
def test_rejects_malformed_or_empty_durations(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_iso_duration(bad)
