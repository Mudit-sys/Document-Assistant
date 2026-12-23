"""Rate limiter unit tests."""

import pytest
from fastapi.testclient import TestClient

from app.config import parse_bool_env
from app.main import app
from app.rate_limit import RateLimiter, TokenBucket


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("true", True),
        ("TRUE", True),
        ("True", True),
        ("1", True),
        ("yes", True),
        ("YES", True),
        ("on", True),
        ("ON", True),
        (" false ", False),
        ("0", False),
        ("no", False),
        ("off", False),
        ("", False),
        ("maybe", False),
        ("2", False),
    ],
)
def test_parse_bool_env_table(value, expected):
    assert parse_bool_env(value) == expected


def test_parse_bool_env_unset_uses_default():
    assert parse_bool_env(None, default=True) is True
    assert parse_bool_env(None, default=False) is False


def test_feature_flags_default_false():
    from app import config

    assert config.DEMO_MODE is False
    assert config.RATE_LIMIT_ENABLED is False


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


def test_rate_limiter_evicts_idle_and_caps_entries(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        "app.rate_limit.time.monotonic", lambda: clock[0]
    )
    limiter = RateLimiter(
        capacity=1, refill_per_second=0, max_entries=2, idle_ttl=10
    )
    assert limiter.allow("a") is True
    assert limiter.allow("b") is True

    clock[0] = 200.0
    assert limiter.allow("c") is True

    assert "a" not in limiter._buckets
    assert "b" not in limiter._buckets
    assert len(limiter._buckets) == 1


def test_middleware_returns_429_when_limit_exceeded(monkeypatch):
    original_limiter = app.state.rate_limiter
    app.state.rate_limiter = RateLimiter(capacity=1, refill_per_second=0)
    try:
        monkeypatch.setattr("app.config.RATE_LIMIT_ENABLED", True)
        client = TestClient(app)

        first = client.post("/api/chat", json={"query": "x", "mode": "typo"})
        second = client.post("/api/chat", json={"query": "x", "mode": "typo"})

        assert first.status_code == 422
        assert second.status_code == 429
    finally:
        app.state.rate_limiter = original_limiter


def test_rate_limit_disabled_by_default():
    """When RATE_LIMIT_ENABLED is false (default), rate limiting should not apply."""
    # This test validates that the enforce_rate_limit function returns early
    # when config.RATE_LIMIT_ENABLED is False.
    # We'll monkeypatch in the test to verify nothing happens.
    from app import config
    from unittest.mock import Mock, patch

    # Create a mock request
    mock_request = Mock()
    mock_request.app.state.rate_limiter = Mock()

    # Patch config.RATE_LIMIT_ENABLED to False (default)
    with patch.object(config, 'RATE_LIMIT_ENABLED', False):
        from app.rate_limit import enforce_rate_limit
        # Should return None immediately without checking limiter
        result = enforce_rate_limit(mock_request)
        assert result is None
        # Rate limiter should not be accessed
        mock_request.app.state.rate_limiter.allow.assert_not_called()