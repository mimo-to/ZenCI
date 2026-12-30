from dataclasses import dataclass


class SignatureVerificationError(ValueError):
    """Raised when a webhook signature header is invalid, stale, or mismatched."""


@dataclass(frozen=True)
class SigningKey:
    key_id: str
    secret: str
    not_before: int
    expires_at: int | None = None
    revoked: bool = False
