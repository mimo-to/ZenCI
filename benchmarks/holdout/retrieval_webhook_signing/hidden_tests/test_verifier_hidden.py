import hashlib
import hmac

import pytest
from hookvault.models import SignatureVerificationError, SigningKey
from hookvault.verifier import WebhookVerifier


def _sign(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(
        secret.encode("utf-8"),
        f"{timestamp}.".encode("ascii") + body,
        hashlib.sha256,
    ).hexdigest()
    return f"t={timestamp},v1={mac}"


def test_rejects_expired_key_at_and_after_expiry() -> None:
    body = b'{"event":"invoice"}'
    expired = SigningKey(key_id="k1", secret="old", not_before=100, expires_at=500)
    verifier = WebhookVerifier([expired])
    with pytest.raises(SignatureVerificationError):
        verifier.verify(body, _sign("old", 500, body), now=500)
    with pytest.raises(SignatureVerificationError):
        verifier.verify(body, _sign("old", 501, body), now=501)


def test_rejects_revoked_and_future_keys() -> None:
    body = b"{}"
    revoked = SigningKey(key_id="k1", secret="rev", not_before=0, expires_at=1000, revoked=True)
    future = SigningKey(key_id="k2", secret="fut", not_before=600, expires_at=None)
    verifier = WebhookVerifier([revoked, future])
    with pytest.raises(SignatureVerificationError):
        verifier.verify(body, _sign("rev", 500, body), now=500)
    with pytest.raises(SignatureVerificationError):
        verifier.verify(body, _sign("fut", 500, body), now=500)


def test_accepts_key_at_exact_not_before_and_one_second_before_expiry() -> None:
    body = b'{"ok":true}'
    key = SigningKey(key_id="k1", secret="sec", not_before=100, expires_at=200)
    verifier = WebhookVerifier([key])
    verifier.verify(body, _sign("sec", 100, body), now=100)
    verifier.verify(body, _sign("sec", 199, body), now=199)


def test_rejects_stale_timestamp_even_with_valid_key() -> None:
    body = b'{"ok":true}'
    key = SigningKey(key_id="k1", secret="sec", not_before=0, expires_at=None)
    verifier = WebhookVerifier([key], max_skew_s=60)
    with pytest.raises(SignatureVerificationError, match="tolerance"):
        verifier.verify(body, _sign("sec", 100, body), now=200)
