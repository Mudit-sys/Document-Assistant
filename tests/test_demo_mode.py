"""Demo mode tests."""

from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from app import config
from app.demo import demo_mode
from app.main import app
from app.state import brain

client = TestClient(app)


@pytest.fixture
def demo_enabled(monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", True)
    ensure_loaded = Mock(side_effect=AssertionError("ensure_loaded must not run"))
    reset = Mock(side_effect=AssertionError("brain.reset must not run"))
    monkeypatch.setattr(brain, "ensure_loaded", ensure_loaded)
    monkeypatch.setattr(brain, "reset", reset)
    return ensure_loaded, reset


def test_demo_mode_disabled_by_default():
    """With DEMO_MODE=false (default), demo_mode should do nothing."""
    with patch.object(config, "DEMO_MODE", False):
        mock_request = Mock()
        result = demo_mode(mock_request)
        assert result is None


def test_demo_mode_enabled_raises_403():
    """When DEMO_MODE=true, demo_mode should raise HTTP 403."""
    with patch.object(config, "DEMO_MODE", True):
        mock_request = Mock()
        with pytest.raises(Exception) as exc_info:
            demo_mode(mock_request)
        assert exc_info.value.status_code == 403
        assert "disabled in demo mode" in str(exc_info.value.detail)


def test_demo_mode_blocks_upload(monkeypatch, tmp_path, demo_enabled):
    """Upload returns 403 in demo mode without loading brain or writing files."""
    ensure_loaded, _ = demo_enabled
    import app.api.ingest as ingest_api

    monkeypatch.setattr(ingest_api, "DATASET_DIR", str(tmp_path))
    network = Mock(side_effect=AssertionError("network must not be called"))
    monkeypatch.setattr("requests.get", network)

    response = client.post(
        "/api/upload",
        files={"file": ("test.pdf", b"test content", "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 403
    assert "disabled in demo mode" in response.json()["detail"]
    ensure_loaded.assert_not_called()
    network.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_demo_mode_blocks_scrape(monkeypatch, demo_enabled):
    """Scrape returns 403 in demo mode without loading brain or network access."""
    ensure_loaded, _ = demo_enabled
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    network = Mock(side_effect=AssertionError("network must not be called"))
    monkeypatch.setattr("requests.get", network)

    response = client.post(
        "/api/scrape",
        data={"link": "https://example.com", "chat_id": "test-chat"},
    )

    assert response.status_code == 403
    assert "disabled in demo mode" in response.json()["detail"]
    ensure_loaded.assert_not_called()
    network.assert_not_called()


def test_demo_mode_blocks_youtube(monkeypatch, demo_enabled):
    """YouTube returns 403 in demo mode without loading brain or network access."""
    ensure_loaded, _ = demo_enabled
    network = Mock(side_effect=AssertionError("network must not be called"))
    monkeypatch.setattr("requests.get", network)

    response = client.post(
        "/api/youtube",
        data={"link": "https://youtu.be/test", "chat_id": "test-chat"},
    )

    assert response.status_code == 403
    assert "disabled in demo mode" in response.json()["detail"]
    ensure_loaded.assert_not_called()
    network.assert_not_called()


def test_demo_mode_blocks_wipe(monkeypatch, tmp_path, demo_enabled):
    """Wipe returns 403 in demo mode without resetting brain or deleting files."""
    _, reset = demo_enabled
    import app.api.ingest as ingest_api

    db_path = tmp_path / "db"
    dataset_path = tmp_path / "data"
    db_path.mkdir()
    dataset_path.mkdir()
    db_file = db_path / "keep.txt"
    dataset_file = dataset_path / "keep.txt"
    db_file.write_text("test", encoding="utf-8")
    dataset_file.write_text("test", encoding="utf-8")
    monkeypatch.setattr(ingest_api, "DB_PATH", str(db_path))
    monkeypatch.setattr(ingest_api, "DATASET_DIR", str(dataset_path))

    response = client.post("/api/wipe")

    assert response.status_code == 403
    assert "disabled in demo mode" in response.json()["detail"]
    reset.assert_not_called()
    assert db_file.exists()
    assert dataset_file.exists()


def test_demo_mode_false_allows_operations(monkeypatch):
    """With DEMO_MODE=false, the dependency explicitly allows the request."""
    monkeypatch.setattr(config, "DEMO_MODE", False)
    assert demo_mode(Mock()) is None
