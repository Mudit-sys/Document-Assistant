"""Rate limiter unit tests."""

from fastapi.testclient import TestClient

from app.main import app
from app.rate_limit import RateLimiter, TokenBucket


def test_token_bucket_refills():
    bucket = TokenBucket(capacity=1, refill_per_second=1)
    assert bucket.allow(now=100.0) is True
    assert bucket.allow(now=100.0) is False
    assert bucket.allow(now=101.0) is True


def test_rate_limiter_is_per_key():
    limiter = RateLimiter(capacity=1, refill_per_second=0)
    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("a") is False


def test_middleware_returns_429_when_limit_exceeded(monkeypatch):
    monkeypatch.setattr(
        app.state, "rate_limiter", RateLimiter(capacity=1, refill_per_second=0)
    )
    client = TestClient(app)

    first = client.post("/api/chat", json={"query": "x", "mode": "typo"})
    second = client.post("/api/chat", json={"query": "x", "mode": "typo"})

    assert first.status_code == 422
    assert second.status_code == 429