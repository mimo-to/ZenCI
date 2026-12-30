import pytest
from httpfmt.ranges import UnsatisfiableRangeError, parse_byte_range_header


def test_closed_range_clamps_end_to_resource_last_byte() -> None:
    assert parse_byte_range_header("bytes=50-500", 100) == [(50, 99)]


def test_suffix_range_larger_than_resource_clamps_start_to_zero() -> None:
    assert parse_byte_range_header("bytes=-500", 100) == [(0, 99)]


def test_case_insensitive_unit_and_multi_range_order_preserved() -> None:
    assert parse_byte_range_header("BYTES= 10-19 , 0-4 , 95-", 100) == [
        (10, 19),
        (0, 4),
        (95, 99),
    ]


def test_skips_unsatisfiable_members_when_another_matches() -> None:
    assert parse_byte_range_header("bytes=-0, 200-210, 5-6", 10) == [(5, 6)]


@pytest.mark.parametrize(
    ("header", "size"),
    [
        ("bytes=0-0", 0),
        ("bytes=-1", 0),
        ("bytes=-0", 10),
        ("bytes=10-12", 10),
        ("bytes=10-", 10),
    ],
)
def test_unsatisfiable_ranges_raise(header: str, size: int) -> None:
    with pytest.raises(UnsatisfiableRangeError):
        parse_byte_range_header(header, size)


@pytest.mark.parametrize(
    "header",
    [
        "items=0-5",
        "bytes=",
        "bytes=-",
        "bytes=5-2",
        "bytes=1-2, ",
        "bytes=abc",
        "0-5",
    ],
)
def test_malformed_headers_raise_value_error(header: str) -> None:
    with pytest.raises(ValueError):
        parse_byte_range_header(header, 10)


def test_negative_total_size_raises() -> None:
    with pytest.raises(ValueError):
        parse_byte_range_header("bytes=0-1", -1)
