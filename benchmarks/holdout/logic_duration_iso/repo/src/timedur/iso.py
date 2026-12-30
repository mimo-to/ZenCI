import re
from datetime import timedelta

_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)(?:\.(?P<frac>\d+))?S)?)?$"
)


def parse_iso_duration(raw: str) -> timedelta:
    """Parse a non-negative ISO-8601 day/time duration into a timedelta.

    Accepts ``P[nD][T[nH][nM][n[.frac]S]]`` where at least one unit is present.
    A trailing ``T`` without time units, empty ``P``, negative signs, or
    unsupported units (years, months, weeks) raise ``ValueError``.
    Fractional seconds are right-padded or truncated to 6 microsecond digits
    (e.g. ``PT0.5S`` == 500ms, ``PT1.05S`` == 1050ms).
    """
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"invalid ISO-8601 duration: {raw!r}")
    match = _DURATION_RE.match(raw)
    if match is None:
        raise ValueError(f"invalid ISO-8601 duration: {raw!r}")

    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    frac = match.group("frac") or ""
    microseconds = int(frac[:6]) if frac else 0

    return timedelta(
        days=days,
        hours=hours,
        minutes=minutes,
        seconds=seconds,
        microseconds=microseconds,
    )
