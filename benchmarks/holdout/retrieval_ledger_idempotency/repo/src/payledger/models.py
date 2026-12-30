from dataclasses import dataclass


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with a different payload."""


class InsufficientFundsError(ValueError):
    """Raised when the source account lacks sufficient balance."""


@dataclass(frozen=True)
class TransferRequest:
    merchant_id: str
    idempotency_key: str
    source_account: str
    destination_account: str
    amount_cents: int
    currency: str = "USD"


@dataclass(frozen=True)
class TransferReceipt:
    transfer_id: str
    merchant_id: str
    idempotency_key: str
    amount_cents: int
    currency: str
    replayed: bool = False
