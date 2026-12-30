from httpfmt.ranges import parse_byte_range_header


def test_closed_range_within_bounds() -> None:
    assert parse_byte_range_header("bytes=0-9", 100) == [(0, 9)]


def test_suffix_range_returns_inclusive_bounds() -> None:
    assert parse_byte_range_header("bytes=-10", 100) == [(90, 99)]
