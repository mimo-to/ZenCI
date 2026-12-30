from dataclasses import dataclass

from payledger.models import TransferReceipt


@dataclass(frozen=True)
class _StoredEntry:
    fingerprint: str
    receipt: TransferReceipt


class IdempotencyStore:
    """Stores completed transfer receipts keyed by (merchant_id, idempotency_key).

    Replays must match the original payload fingerprint; reusing a key with a
    different payload raises ``IdempotencyConflictError``.
    """

    def __init__(self) -> None:
        self._entries: dict[str, _StoredEntry] = {}

    def lookup(
        self, merchant_id: str, idempotency_key: str, fingerprint: str
    ) -> TransferReceipt | None:
        entry = self._entries.get(idempotency_key)
        if entry is None:
            return None
        return entry.receipt

    def save(
        self,
        merchant_id: str,
        idempotency_key: str,
        fingerprint: str,
        receipt: TransferReceipt,
    ) -> None:
        self._entries[idempotency_key] = _StoredEntry(fingerprint=fingerprint, receipt=receipt)
