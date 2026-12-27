from cachelib.ttl_lru import TTLCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_evicts_least_recently_used_when_all_live() -> None:
    clock = FakeClock()
    cache: TTLCache[str, int] = TTLCache(maxsize=2, default_ttl=10.0, clock=clock)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_purges_expired_before_evicting_live_entry() -> None:
    clock = FakeClock()
    cache: TTLCache[str, int] = TTLCache(maxsize=2, default_ttl=10.0, clock=clock)
    cache.put("live", 1, ttl=20.0)
    cache.put("short", 2, ttl=5.0)
    clock.now = 6.0
    cache.put("new", 3, ttl=20.0)
    assert cache.get("live") == 1
    assert cache.get("short") is None
    assert cache.get("new") == 3
