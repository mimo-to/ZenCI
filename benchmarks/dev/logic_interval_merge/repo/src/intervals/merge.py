from collections.abc import Iterable


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent closed integer intervals [start, end]."""
    items = sorted(intervals)
    for start, end in items:
        if start > end:
            raise ValueError(f"interval start {start} exceeds end {end}")
    if not items:
        return []

    merged: list[tuple[int, int]] = [items[0]]
    for start, end in items[1:]:
        last_start, last_end = merged[-1]
        if start < last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged
