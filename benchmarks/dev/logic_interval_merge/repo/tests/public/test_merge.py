from intervals.merge import merge_intervals


def test_merges_overlapping_intervals() -> None:
    assert merge_intervals([(1, 4), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]


def test_merges_adjacent_intervals() -> None:
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
