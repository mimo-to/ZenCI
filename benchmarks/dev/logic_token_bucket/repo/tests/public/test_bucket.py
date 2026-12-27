from quota.bucket import TokenBucket


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_burst_respects_capacity() -> None:
    clock = FakeClock()
    bucket = TokenBucket(capacity=2, refill_rate=1.0, clock=clock)
    assert bucket.try_acquire(1) is True
    assert bucket.try_acquire(1) is True
    assert bucket.try_acquire(1) is False


def test_frequent_polling_does_not_starve_refill() -> None:
    clock = FakeClock()
    bucket = TokenBucket(capacity=1, refill_rate=1.0, clock=clock)
    assert bucket.try_acquire(1) is True
    for _ in range(4):
        clock.now += 0.2
        assert bucket.try_acquire(1) is False
    clock.now += 0.2
    assert bucket.try_acquire(1) is True
