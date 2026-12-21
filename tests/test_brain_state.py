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


def test_ensure_loaded_rebuilds_chain_after_model_switch(monkeypatch):
    fake_store = MagicMock()
    fake_chain = MagicMock()
    state_module.brain.reset()
    state_module.brain.vector_store = fake_store

    with patch(
        "app.pipelines.naive.create_rag_chain", return_value=fake_chain
    ) as create_chain:
        state_module.brain.ensure_loaded()

    assert state_module.brain.rag_chain is fake_chain
    create_chain.assert_called_once_with(fake_store)
    state_module.brain.reset()


def test_ensure_loaded_missing_db_leaves_state_empty(monkeypatch):
    monkeypatch.setattr(state_module.os.path, "exists", lambda path: False)
    state_module.brain.reset()

    state_module.brain.ensure_loaded()

    assert state_module.brain.vector_store is None
    assert state_module.brain.docstore == []


def test_ensure_loaded_records_load_error(monkeypatch):
    monkeypatch.setattr(state_module.os.path, "exists", lambda path: True)
    monkeypatch.setattr(
        state_module,
        "load_store",
        lambda path: (_ for _ in ()).throw(ValueError("bad jsonl")),
    )
    state_module.brain.reset()

    state_module.brain.ensure_loaded()

    assert state_module.brain.vector_store is None
    assert state_module.brain.load_error == "bad jsonl"
    state_module.brain.reset()


def test_index_exists_detects_any_index_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(state_module.config, "DB_PATH", str(tmp_path))
    assert state_module.brain.index_exists() is False
    (tmp_path / "chunks.jsonl").write_text("", encoding="utf-8")
    assert state_module.brain.index_exists() is True