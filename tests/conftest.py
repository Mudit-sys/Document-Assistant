"""Shared test fixtures."""

import pytest

from app.main import app


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    app.state.rate_limiter.reset()
    yield
    app.state.rate_limiter.reset()