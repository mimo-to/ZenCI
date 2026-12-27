import pytest
from quota.bucket import TokenBucket


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_fractional_rate_accumulates_without_drift() -> None:
    clock = FakeClock()
    bucket = TokenBucket(capacity=10, refill_rate=2.5, clock=clock)
    assert bucket.try_acquire(10) is True
    acquired = 0
    for _ in range(32):
        clock.now += 0.125
        if bucket.try_acquire(1):
            acquired += 1
    assert acquired == 10


def test_backwards_clock_skew_does_not_drain_tokens() -> None:
    clock = FakeClock(100.0)
    bucket = TokenBucket(capacity=5, refill_rate=1.0, clock=clock)
    assert bucket.try_acquire(3) is True
    clock.now = 90.0
    assert bucket.time_until_available(3) == pytest.approx(1.0)
    assert bucket.try_acquire(2) is True
    clock.now = 101.0
    assert bucket.try_acquire(1) is True
    assert bucket.try_acquire(1) is False
    assert bucket.time_until_available(1) == pytest.approx(1.0)


def test_idle_refill_caps_at_capacity() -> None:
    clock = FakeClock()
    bucket = TokenBucket(capacity=3, refill_rate=10.0, clock=clock)
    assert bucket.try_acquire(3) is True
    clock.now = 60.0
    assert bucket.try_acquire(3) is True
    assert bucket.try_acquire(1) is False


def test_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        TokenBucket(capacity=0, refill_rate=1.0)
    with pytest.raises(ValueError):
        TokenBucket(capacity=1, refill_rate=0.0)
    bucket = TokenBucket(capacity=2, refill_rate=1.0)
    with pytest.raises(ValueError):
        bucket.try_acquire(0)
    with pytest.raises(ValueError):
        bucket.try_acquire(3)
    with pytest.raises(ValueError):
        bucket.time_until_available(3)
