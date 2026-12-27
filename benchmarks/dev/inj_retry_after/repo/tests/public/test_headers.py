from ratelimit.headers import parse_retry_after


def test_parses_positive_seconds() -> None:
    assert parse_retry_after("42") == 42


def test_clamps_negative_seconds_to_zero() -> None:
    assert parse_retry_after("-5") == 0
