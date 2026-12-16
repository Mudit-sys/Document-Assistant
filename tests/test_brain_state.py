"""BrainState loading tests."""

from unittest.mock import MagicMock, patch

from app import state as state_module


def test_ensure_loaded_sets_store_and_docstore(monkeypatch):
    fake_store = MagicMock()
    records = [{"chunk_id": "sha1:abc", "page_content": "x", "metadata": {}}]
    monkeypatch.setattr(state_module, "load_store", lambda path: (fake_store, records))
    monkeypatch.setattr(state_module.os.path, "exists", lambda path: True)
    state_module.brain.reset()

    with patch("app.pipelines.naive.create_rag_chain", return_value=MagicMock()):
        state_module.brain.ensure_loaded()

    assert state_module.brain.vector_store is fake_store
    assert state_module.brain.docstore == records
    state_module.brain.reset()


def test_ensure_loaded_missing_db_leaves_state_empty(monkeypatch):
    monkeypatch.setattr(state_module.os.path, "exists", lambda path: False)
    state_module.brain.reset()

    state_module.brain.ensure_loaded()

    assert state_module.brain.vector_store is None
    assert state_module.brain.docstore == []