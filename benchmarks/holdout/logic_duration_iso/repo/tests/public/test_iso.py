from datetime import timedelta

from timedur.iso import parse_iso_duration


def test_parse_whole_units() -> None:
    assert parse_iso_duration("P2DT3H4M5S") == timedelta(days=2, hours=3, minutes=4, seconds=5)


def test_parse_fractional_seconds_pads_microseconds() -> None:
    assert parse_iso_duration("PT0.5S") == timedelta(milliseconds=500)
    assert parse_iso_duration("PT1.05S") == timedelta(seconds=1, milliseconds=50)
