from hookvault.models import SignatureVerificationError


def parse_signature_header(header: str) -> tuple[int, list[str]]:
    """Parse ``t=<unix_ts>,v1=<hex_sig>[,v1=<hex_sig>...]`` header."""
    timestamp: int | None = None
    signatures: list[str] = []
    for item in header.split(","):
        part = item.strip()
        if not part or "=" not in part:
            raise SignatureVerificationError(f"malformed signature segment: {part!r}")
        key, value = part.split("=", 1)
        if key == "t":
            if timestamp is not None:
                raise SignatureVerificationError("duplicate timestamp segment")
            try:
                timestamp = int(value)
            except ValueError as exc:
                raise SignatureVerificationError("non-integer timestamp") from exc
        elif key == "v1":
            if not value:
                raise SignatureVerificationError("empty signature value")
            signatures.append(value.lower())
    if timestamp is None or not signatures:
        raise SignatureVerificationError("missing timestamp or v1 signature")
    return timestamp, signatures
