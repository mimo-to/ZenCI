import pytest
from payledger.models import IdempotencyConflictError, TransferRequest
from payledger.processor import LedgerProcessor


def test_replaying_identical_request_returns_cached_receipt() -> None:
    proc = LedgerProcessor({"acct_a": 1000, "acct_b": 0})
    req = TransferRequest("m1", "key-1", "acct_a", "acct_b", 250)
    first = proc.submit_transfer(req)
    second = proc.submit_transfer(req)
    assert first.replayed is False
    assert second.replayed is True
    assert second.transfer_id == first.transfer_id
    assert proc.balance_of("acct_a") == 750
    assert proc.balance_of("acct_b") == 250


def test_reusing_key_with_different_amount_raises_conflict() -> None:
    proc = LedgerProcessor({"acct_a": 1000, "acct_b": 0})
    proc.submit_transfer(TransferRequest("m1", "key-1", "acct_a", "acct_b", 250))
    with pytest.raises(IdempotencyConflictError):
        proc.submit_transfer(TransferRequest("m1", "key-1", "acct_a", "acct_b", 300))
