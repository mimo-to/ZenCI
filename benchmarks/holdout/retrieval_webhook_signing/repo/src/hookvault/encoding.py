import hashlib
import hmac


def compute_signature(secret: str, timestamp: int, raw_body: bytes) -> str:
    signed_payload = f"{timestamp}.".encode("ascii") + raw_body
    return hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()


def digests_match(expected: str, provided: str) -> bool:
    return hmac.compare_digest(expected, provided)
