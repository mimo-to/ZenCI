from datetime import datetime

from cronexpr.cron import next_run_after


def test_every_fifteen_minutes() -> None:
    after = datetime(2025, 3, 1, 10, 17)
    assert next_run_after("*/15 * * * *", after) == datetime(2025, 3, 1, 10, 30)


def test_both_dom_and_dow_restricted_uses_or() -> None:
    # 2025-06-06 is Friday (dow=5); 2025-06-13 is Friday the 13th.
    after = datetime(2025, 6, 1, 0, 0)
    assert next_run_after("0 9 13 * 5", after) == datetime(2025, 6, 6, 9, 0)
