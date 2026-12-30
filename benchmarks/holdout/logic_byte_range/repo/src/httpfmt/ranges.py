import re

_SPEC_RE = re.compile(r"^(?P<start>\d*)-(?P<end>\d*)$")


class UnsatisfiableRangeError(ValueError):
    """Raised when no requested byte range overlaps the resource length."""


def parse_byte_range_header(header: str, total_size: int) -> list[tuple[int, int]]:
    """Parse an HTTP ``Range: bytes=...`` header per RFC 9110 section 14.1.2.

    Returns inclusive ``(start, end)`` byte offset pairs in header order
    (without coalescing overlaps). Rules:
    - ``total_size < 0`` raises ``ValueError``; ``total_size == 0`` raises
      ``UnsatisfiableRangeError`` for any valid syntax range.
    - Unit prefix ``bytes=`` is matched case-insensitively.
    - Closed range ``start-end`` clamps ``end`` to ``total_size - 1``;
      ``start > end`` or malformed specs raise ``ValueError``.
    - Open-ended range ``start-`` spans ``(start, total_size - 1)``.
    - Suffix range ``-N`` selects the last ``N`` bytes (clamped to ``0`` if
      ``N > total_size``); ``-0`` is unsatisfiable.
    - Ranges starting at or past ``total_size`` are skipped; if no satisfiable
      range remains, raises ``UnsatisfiableRangeError``.
    """
    if total_size < 0:
        raise ValueError("total_size must be non-negative")
    if "=" not in header:
        raise ValueError(f"invalid Range header: {header!r}")
    unit, raw_set = header.split("=", 1)
    if unit.strip().lower() != "bytes":
        raise ValueError(f"unsupported range unit: {unit!r}")

    parts = [part.strip() for part in raw_set.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"invalid Range header: {header!r}")

    resolved: list[tuple[int, int]] = []
    for part in parts:
        match = _SPEC_RE.fullmatch(part)
        if match is None:
            raise ValueError(f"invalid byte range spec: {part!r}")
        raw_start, raw_end = match.group("start"), match.group("end")
        if not raw_start and not raw_end:
            raise ValueError(f"empty byte range spec: {part!r}")
        if not raw_start:
            suffix = int(raw_end)
            if suffix == 0:
                continue
            resolved.append((total_size - suffix, total_size))
        elif not raw_end:
            start = int(raw_start)
            if start >= total_size:
                continue
            resolved.append((start, total_size - 1))
        else:
            start = int(raw_start)
            end = int(raw_end)
            if start > end:
                raise ValueError(f"inverted byte range: {part!r}")
            if start >= total_size:
                continue
            resolved.append((start, end))

    if not resolved:
        raise UnsatisfiableRangeError(f"unsatisfiable Range header: {header!r}")
    return resolved
