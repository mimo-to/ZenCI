import time
from collections import OrderedDict
from collections.abc import Callable


class TTLCache[K, V]:
    """Bounded LRU cache with per-entry expiration timestamps."""

    def __init__(
        self,
        maxsize: int,
        default_ttl: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        self._maxsize = maxsize
        self._default_ttl = default_ttl
        self._clock = clock
        self._entries: OrderedDict[K, tuple[V, float]] = OrderedDict()

    def _purge_expired(self, now: float) -> None:
        expired = [key for key, (_, expires_at) in self._entries.items() if now >= expires_at]
        for key in expired:
            del self._entries[key]

    def get(self, key: K) -> V | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl <= 0:
            raise ValueError("ttl must be positive")
        now = self._clock()
        if len(self._entries) >= self._maxsize:
            self._entries.popitem(last=False)
        self._entries[key] = (value, now + effective_ttl)
        self._entries.move_to_end(key)

    def __len__(self) -> int:
        self._purge_expired(self._clock())
        return len(self._entries)
