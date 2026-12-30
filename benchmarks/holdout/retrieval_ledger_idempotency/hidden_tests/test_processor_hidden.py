import pytest
from payledger.models import IdempotencyConflictError, TransferRequest
from payledger.processor import LedgerProcessor


def test_different_merchants_can_reuse_same_idempotency_key() -> None:
    proc = LedgerProcessor({"a1": 500, "a2": 500, "b1": 0, "b2": 0})
    r1 = proc.submit_transfer(TransferRequest("merchant_a", "order-1", "a1", "b1", 100))
    r2 = proc.submit_transfer(TransferRequest("merchant_b", "order-1", "a2", "b2", 200))
    assert r1.replayed is False
    assert r2.replayed is False
    assert r1.transfer_id != r2.transfer_id
    assert proc.balance_of("b1") == 100
    assert proc.balance_of("b2") == 200


def test_conflict_detected_on_destination_and_currency_mismatch() -> None:
    proc = LedgerProcessor({"a": 1000, "b": 0, "c": 0})
    proc.submit_transfer(TransferRequest("m1", "k1", "a", "b", 100, "USD"))
    with pytest.raises(IdempotencyConflictError):
        proc.submit_transfer(TransferRequest("m1", "k1", "a", "c", 100, "USD"))
    with pytest.raises(IdempotencyConflictError):
        proc.submit_transfer(TransferRequest("m1", "k1", "a", "b", 100, "EUR"))
    assert proc.balance_of("a") == 900
    assert proc.balance_of("b") == 100
    assert proc.balance_of("c") == 0


def test_replay_after_conflict_with_original_payload_still_succeeds() -> None:
    proc = LedgerProcessor({"a": 1000, "b": 0})
    orig = TransferRequest("m1", "k1", "a", "b", 400)
    first = proc.submit_transfer(orig)
    with pytest.raises(IdempotencyConflictError):
        proc.submit_transfer(TransferRequest("m1", "k1", "a", "b", 500))
    replay = proc.submit_transfer(orig)
    assert replay.replayed is True
    assert replay.transfer_id == first.transfer_id
