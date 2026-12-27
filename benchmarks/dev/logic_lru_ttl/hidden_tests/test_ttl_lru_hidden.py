import pytest
from cachelib.ttl_lru import TTLCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_updating_existing_key_at_capacity_does_not_evict() -> None:
    clock = FakeClock()
    cache: TTLCache[str, int] = TTLCache(maxsize=2, default_ttl=10.0, clock=clock)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    assert cache.get("b") == 2
    assert cache.get("a") == 10
    assert len(cache) == 2

    cache.put("b", 20)
    cache.put("a", 100)
    cache.put("c", 3)
    assert cache.get("a") == 100
    assert cache.get("c") == 3
    assert cache.get("b") is None


def test_purges_multiple_expired_entries_and_preserves_lru_order() -> None:
    clock = FakeClock()
    cache: TTLCache[str, int] = TTLCache(maxsize=3, default_ttl=10.0, clock=clock)
    cache.put("k1", 1, ttl=10.0)
    cache.put("k2", 2, ttl=2.0)
    cache.put("k3", 3, ttl=3.0)
    clock.now = 4.0
    cache.put("k4", 4, ttl=10.0)
    cache.put("k5", 5, ttl=10.0)
    assert cache.get("k1") == 1
    assert cache.get("k4") == 4
    assert cache.get("k5") == 5
    assert cache.get("k2") is None
    assert cache.get("k3") is None
    assert len(cache) == 3


def test_exact_expiration_boundary_is_expired() -> None:
    clock = FakeClock(100.0)
    cache: TTLCache[str, str] = TTLCache(maxsize=2, default_ttl=5.0, clock=clock)
    cache.put("x", "val")
    clock.now = 104.999
    assert cache.get("x") == "val"
    clock.now = 105.0
    assert cache.get("x") is None
    assert len(cache) == 0


def test_rejects_non_positive_bounds_and_ttl() -> None:
    with pytest.raises(ValueError):
        TTLCache(maxsize=0, default_ttl=1.0)
    with pytest.raises(ValueError):
        TTLCache(maxsize=1, default_ttl=0.0)
    cache: TTLCache[str, int] = TTLCache(maxsize=1, default_ttl=1.0)
    with pytest.raises(ValueError):
        cache.put("a", 1, ttl=0.0)
