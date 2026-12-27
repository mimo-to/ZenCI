from datetime import datetime

import pytest
from cronexpr.cron import next_run_after


def test_dom_only_and_dow_only() -> None:
    after = datetime(2025, 6, 1, 10, 0)
    assert next_run_after("30 8 13 * *", after) == datetime(2025, 6, 13, 8, 30)
    assert next_run_after("0 9 * * 5", after) == datetime(2025, 6, 6, 9, 0)
    assert next_run_after("0 9 * * 7", datetime(2025, 6, 1, 9, 0)) == datetime(2025, 6, 8, 9, 0)


def test_both_restricted_hits_dom_before_dow_and_when_both_match() -> None:
    # 2025-06-10 is Tuesday; 2025-06-13 is Friday the 13th.
    assert next_run_after("0 9 10 * 5", datetime(2025, 6, 9, 12, 0)) == datetime(2025, 6, 10, 9, 0)
    assert next_run_after("0 9 13 * 5", datetime(2025, 6, 7, 0, 0)) == datetime(2025, 6, 13, 9, 0)


def test_leap_day_and_year_rollover() -> None:
    assert next_run_after("0 0 29 2 *", datetime(2025, 1, 1, 0, 0)) == datetime(2028, 2, 29, 0, 0)
    assert next_run_after("5 0 1 1 *", datetime(2025, 12, 31, 23, 59)) == datetime(2026, 1, 1, 0, 5)


def test_step_range_and_exact_minute_advances() -> None:
    assert next_run_after("10-30/10 9 * * *", datetime(2025, 4, 1, 9, 10)) == datetime(
        2025, 4, 1, 9, 20
    )


def test_rejects_invalid_expressions() -> None:
    after = datetime(2025, 1, 1, 0, 0)
    for bad in ("* * * *", "60 * * * *", "0 25 * * *", "*/0 * * * *", "0 0 32 * *"):
        with pytest.raises(ValueError):
            next_run_after(bad, after)
