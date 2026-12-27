import pytest
from intervals.merge import merge_intervals


def test_empty_input() -> None:
    assert merge_intervals([]) == []


def test_chained_adjacent_and_unsorted() -> None:
    assert merge_intervals([(5, 7), (1, 3), (3, 5), (10, 12)]) == [(1, 7), (10, 12)]


def test_nested_and_single_point_adjacent() -> None:
    assert merge_intervals([(2, 2), (2, 8), (4, 6), (8, 8)]) == [(2, 8)]


def test_negative_bounds() -> None:
    assert merge_intervals([(-10, -5), (-5, -1), (0, 2)]) == [(-10, -1), (0, 2)]


def test_rejects_inverted_interval() -> None:
    with pytest.raises(ValueError, match="exceeds end"):
        merge_intervals([(4, 2)])
