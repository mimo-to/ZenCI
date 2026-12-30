import hashlib
import json

from payledger.models import TransferRequest


def validate_transfer_amount(amount_cents: int, currency: str) -> None:
    if amount_cents <= 0:
        raise ValueError("amount_cents must be positive")
    if len(currency) != 3 or not currency.isupper():
        raise ValueError(f"invalid ISO currency code: {currency!r}")


def request_fingerprint(request: TransferRequest) -> str:
    payload = {
        "merchant_id": request.merchant_id,
        "source_account": request.source_account,
        "destination_account": request.destination_account,
        "amount_cents": request.amount_cents,
        "currency": request.currency,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
