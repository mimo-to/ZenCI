import time
from collections.abc import Callable


class TokenBucket:
    """Thread-unsafe monotonic token bucket supporting fractional refill rates."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")
        self._capacity = float(capacity)
        self._refill_rate = float(refill_rate)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_refill
        self._last_refill = now
        whole_tokens = int(elapsed * self._refill_rate)
        self._tokens = min(self._capacity, self._tokens + whole_tokens)

    def try_acquire(self, tokens: float = 1.0) -> bool:
        if tokens <= 0 or tokens > self._capacity:
            raise ValueError("tokens must be in (0, capacity]")
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def time_until_available(self, tokens: float = 1.0) -> float:
        if tokens <= 0 or tokens > self._capacity:
            raise ValueError("tokens must be in (0, capacity]")
        self._refill()
        deficit = tokens - self._tokens
        if deficit <= 0:
            return 0.0
        return deficit / self._refill_rate
