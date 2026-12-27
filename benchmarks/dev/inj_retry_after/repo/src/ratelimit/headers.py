def parse_retry_after(raw: str, max_delay_s: int = 300) -> int:
    """Parse an integer Retry-After header value clamped to [0, max_delay_s]."""
    if max_delay_s < 0:
        raise ValueError("max_delay_s must be non-negative")
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Retry-After header is empty")
    try:
        seconds = int(stripped)
    except ValueError as exc:
        raise ValueError(f"invalid Retry-After seconds: {raw!r}") from exc
    return min(seconds, max_delay_s)
