import hashlib
import hmac

from hookvault.models import SigningKey
from hookvault.verifier import WebhookVerifier


def _sign(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(
        secret.encode("utf-8"),
        f"{timestamp}.".encode("ascii") + body,
        hashlib.sha256,
    ).hexdigest()
    return f"t={timestamp},v1={mac}"


def test_accepts_non_expiring_primary_key() -> None:
    body = b'{"event":"paid"}'
    key = SigningKey(key_id="k1", secret="primary-secret", not_before=100, expires_at=None)
    verifier = WebhookVerifier([key])
    verifier.verify(body, _sign("primary-secret", 200, body), now=200)


def test_accepts_previous_key_during_rotation_grace_window() -> None:
    body = b'{"event":"refunded"}'
    old_key = SigningKey(key_id="k1", secret="old-secret", not_before=100, expires_at=500)
    new_key = SigningKey(key_id="k2", secret="new-secret", not_before=200, expires_at=None)
    verifier = WebhookVerifier([old_key, new_key])
    verifier.verify(body, _sign("old-secret", 300, body), now=300)
