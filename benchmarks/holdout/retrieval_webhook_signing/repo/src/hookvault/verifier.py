from collections.abc import Sequence

from hookvault.encoding import compute_signature, digests_match
from hookvault.headers import parse_signature_header
from hookvault.models import SignatureVerificationError, SigningKey
from hookvault.rotation import get_candidate_secrets


class WebhookVerifier:
    """Verifies HMAC-SHA256 webhook signatures with key rotation and replay checks."""

    def __init__(self, keys: Sequence[SigningKey], *, max_skew_s: int = 300) -> None:
        if max_skew_s < 0:
            raise ValueError("max_skew_s must be non-negative")
        self._keys = tuple(keys)
        self._max_skew_s = max_skew_s

    def verify(self, raw_body: bytes, header: str, *, now: int) -> None:
        timestamp, provided = parse_signature_header(header)
        if abs(now - timestamp) > self._max_skew_s:
            raise SignatureVerificationError("webhook timestamp outside tolerance window")
        secrets = get_candidate_secrets(self._keys, now)
        if not secrets:
            raise SignatureVerificationError("no active signing keys")
        for secret in secrets:
            expected = compute_signature(secret, timestamp, raw_body)
            if any(digests_match(expected, sig) for sig in provided):
                return
        raise SignatureVerificationError("no matching signature")
