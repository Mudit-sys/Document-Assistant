"""Demo mode tests."""

from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import demo
from app.demo import demo_mode


def test_demo_mode_disabled_by_default():
    """With DEMO_MODE=false (default), demo_mode should do nothing."""
    from app import config
    with patch.object(config, 'DEMO_MODE', False):
        mock_request = Mock()
        result = demo_mode(mock_request)
        assert result is None


def test_demo_mode_enabled_raises_403():
    """When DEMO_MODE=true, demo_mode should raise HTTP 403."""
    from app import config
    with patch.object(config, 'DEMO_MODE', True):
        mock_request = Mock()
        with pytest.raises(Exception) as exc_info:
            demo_mode(mock_request)
        assert exc_info.value.status_code == 403
        assert "disabled in demo mode" in str(exc_info.value.detail)