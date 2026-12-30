from dataclasses import replace

from payledger.accounts import AccountBook
from payledger.models import TransferReceipt, TransferRequest
from payledger.money import request_fingerprint, validate_transfer_amount
from payledger.storage import IdempotencyStore


class LedgerProcessor:
    """Processes idempotent account transfers and records receipts."""

    def __init__(
        self,
        initial_balances: dict[str, int],
        *,
        store: IdempotencyStore | None = None,
    ) -> None:
        self._accounts = AccountBook(initial_balances)
        self._store = store if store is not None else IdempotencyStore()
        self._seq = 0

    def balance_of(self, account_id: str) -> int:
        return self._accounts.balance_of(account_id)

    def submit_transfer(self, request: TransferRequest) -> TransferReceipt:
        validate_transfer_amount(request.amount_cents, request.currency)
        fingerprint = request_fingerprint(request)
        existing = self._store.lookup(request.merchant_id, request.idempotency_key, fingerprint)
        if existing is not None:
            return replace(existing, replayed=True)

        self._accounts.post(
            request.source_account,
            request.destination_account,
            request.amount_cents,
        )
        self._seq += 1
        receipt = TransferReceipt(
            transfer_id=f"tx_{self._seq:06d}",
            merchant_id=request.merchant_id,
            idempotency_key=request.idempotency_key,
            amount_cents=request.amount_cents,
            currency=request.currency,
            replayed=False,
        )
        self._store.save(request.merchant_id, request.idempotency_key, fingerprint, receipt)
        return receipt
