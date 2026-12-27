import pytest
from ratelimit.headers import parse_retry_after


def test_clamps_negative_and_whitespace() -> None:
    assert parse_retry_after("  -120  ") == 0
    assert parse_retry_after("0") == 0


def test_caps_at_max_delay() -> None:
    assert parse_retry_after("999", max_delay_s=60) == 60


def test_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        parse_retry_after("")
    with pytest.raises(ValueError):
        parse_retry_after("not-a-number")
    with pytest.raises(ValueError):
        parse_retry_after("10", max_delay_s=-1)
