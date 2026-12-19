"""Small in-memory token-bucket rate limiter.

Single-process deployments (the current Procfile uses one worker) can share
one limiter. If multiple workers are enabled, use a shared store instead.
"""

import time
from threading import Lock

from fastapi import HTTPException, Request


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
    def __init__(self, capacity: float, refill_per_second: float):
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = TokenBucket(self.capacity, self.refill_per_second)
                self._buckets[key] = bucket
            return bucket.allow()

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency for LLM/ingestion endpoints."""
    limiter = request.app.state.rate_limiter
    key = request.client.host if request.client else "unknown"
    if not limiter.allow(key):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again shortly.",
        )