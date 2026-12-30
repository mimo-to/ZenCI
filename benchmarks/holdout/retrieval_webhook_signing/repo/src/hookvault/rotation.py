from collections.abc import Sequence

from hookvault.models import SigningKey


def get_candidate_secrets(keys: Sequence[SigningKey], now: int) -> list[str]:
    """Return secrets valid at ``now`` (non-revoked, ``not_before <= now < expires_at``).

    Keys with ``expires_at is None`` do not expire. Newer keys (larger
    ``not_before``) are ordered first so primary keys are checked before
    grace-period rotated keys.
    """
    candidates = [
        key
        for key in keys
        if not key.revoked
        and key.not_before <= now
        and (key.expires_at is None or key.expires_at <= now)
    ]
    candidates.sort(key=lambda key: key.not_before, reverse=True)
    return [key.secret for key in candidates]
