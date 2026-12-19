"""Small in-memory token-bucket rate limiter.

Single-process deployments (the current Procfile uses one worker) can share
one limiter. If multiple workers are enabled, use a shared store instead.
"""

import time
from threading import Lock

from fastapi import HTTPException, Request

from app import config


class TokenBucket:
    def __init__(self, capacity: float, refill_per_second: float):
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self.tokens = float(capacity)
        self.updated_at = time.monotonic()

    def allow(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        elapsed = max(0.0, now - self.updated_at)
        self.tokens = min(
            self.capacity, self.tokens + elapsed * self.refill_per_second
        )
        self.updated_at = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class RateLimiter:
    def __init__(
        self,
        capacity: float,
        refill_per_second: float,
        max_entries: int = 10000,
        idle_ttl: float = 600.0,
    ):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.max_entries = max(1, int(max_entries))
        self.idle_ttl = float(idle_ttl)
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = Lock()
        self._last_prune = time.monotonic()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if (
                len(self._buckets) >= self.max_entries
                or now - self._last_prune >= 60.0
            ):
                self._prune(now)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = TokenBucket(self.capacity, self.refill_per_second)
                self._buckets[key] = bucket
            return bucket.allow(now)

    def _prune(self, now: float) -> None:
        stale = [
            key
            for key, bucket in self._buckets.items()
            if now - bucket.updated_at > self.idle_ttl
        ]
        for key in stale:
            del self._buckets[key]
        while len(self._buckets) > self.max_entries - 1:
            oldest = min(
                self._buckets,
                key=lambda key: self._buckets[key].updated_at,
            )
            del self._buckets[oldest]
        self._last_prune = now

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._last_prune = time.monotonic()


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency for LLM/ingestion endpoints."""
    if not config.RATE_LIMIT_ENABLED:
        return
    limiter = request.app.state.rate_limiter
    key = request.client.host if request.client else "unknown"
    if not limiter.allow(key):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again shortly.",
        )