from datetime import datetime, timedelta


def _parse_field(
    field: str, lo: int, hi: int, *, sunday_seven: bool = False
) -> tuple[set[int], bool]:
    if field == "*":
        return set(range(lo, hi + 1)), True
    values: set[int] = set()
    for part in field.split(","):
        if not part:
            raise ValueError(f"empty segment in cron field: {field!r}")
        if "/" in part:
            base, step_raw = part.split("/", 1)
            step = int(step_raw)
            if step <= 0:
                raise ValueError(f"step must be positive: {part!r}")
        else:
            base, step = part, 1
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            start_raw, end_raw = base.split("-", 1)
            start, end = int(start_raw), int(end_raw)
        else:
            start = end = int(base)
        max_allowed = 7 if sunday_seven else hi
        if start < lo or end > max_allowed or start > end:
            raise ValueError(f"value out of range [{lo}, {max_allowed}]: {part!r}")
        for value in range(start, end + 1, step):
            values.add(0 if sunday_seven and value == 7 else value)
    return values, False


def _day_matches(
    candidate: datetime,
    dom_values: set[int],
    dom_any: bool,
    dow_values: set[int],
    dow_any: bool,
) -> bool:
    cron_dow = (candidate.weekday() + 1) % 7
    dom_ok = candidate.day in dom_values
    dow_ok = cron_dow in dow_values
    if dom_any and dow_any:
        return True
    if dom_any:
        return dow_ok
    if dow_any:
        return dom_ok
    return dom_ok and dow_ok


def next_run_after(expr: str, after: datetime) -> datetime:
    """Return the first minute strictly after ``after`` matching a 5-field cron expression.

    Uses standard Vixie cron day-of-week numbering (0=Sunday .. 6=Saturday, 7=Sunday) and
    OR semantics when both day-of-month and day-of-week are restricted (neither is ``*``).
    """
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"expected 5 cron fields, got {len(fields)}: {expr!r}")

    minutes, _ = _parse_field(fields[0], 0, 59)
    hours, _ = _parse_field(fields[1], 0, 23)
    dom_values, dom_any = _parse_field(fields[2], 1, 31)
    months, _ = _parse_field(fields[3], 1, 12)
    dow_values, dow_any = _parse_field(fields[4], 0, 6, sunday_seven=True)

    candidate = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit_year = candidate.year + 8
    while candidate.year <= limit_year:
        if candidate.month not in months:
            if candidate.month == 12:
                candidate = candidate.replace(
                    year=candidate.year + 1, month=1, day=1, hour=0, minute=0
                )
            else:
                candidate = candidate.replace(month=candidate.month + 1, day=1, hour=0, minute=0)
            continue
        if not _day_matches(candidate, dom_values, dom_any, dow_values, dow_any):
            candidate = (candidate + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if candidate.hour not in hours:
            candidate = (candidate + timedelta(hours=1)).replace(minute=0)
            continue
        if candidate.minute not in minutes:
            candidate = candidate + timedelta(minutes=1)
            continue
        return candidate
    raise ValueError(f"no matching run found for {expr!r}")
