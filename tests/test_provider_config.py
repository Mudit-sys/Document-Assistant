"""Provider/model catalog, runtime selection, and config API tests."""

import sys
import types
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import config, llm
from app.main import app

client = TestClient(app)

GROQ_MODEL_IDS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
]
NVIDIA_MODEL_IDS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
]


@pytest.fixture(autouse=True)
def isolate_llm_runtime(monkeypatch):
    """Keep process-wide provider state and fake LLM clients test-local."""
    configured_provider = getattr(config, "LLM_PROVIDER", "groq")
    provider = configured_provider if configured_provider in {"groq", "nvidia"} else "groq"
    model = (
        getattr(config, "NVIDIA_MODEL", NVIDIA_MODEL_IDS[0])
        if provider == "nvidia"
        else config.GROQ_MODEL
    )
    monkeypatch.setattr(llm, "_selected_provider", provider, raising=False)
    monkeypatch.setattr(llm, "_selected_model", model, raising=False)
    monkeypatch.setattr(llm, "_llm_cache", {}, raising=False)
    monkeypatch.setattr("app.api.misc.brain.ensure_loaded", lambda: None)


def _set_api_keys(monkeypatch, *, groq=True, nvidia=False):
    if groq:
        monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if nvidia:
        monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-test-key")
    else:
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)


def test_config_catalog_contains_providers_and_models_without_secrets(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=False)

    response = client.get("/api/config")

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"provider", "model", "providers"}
    assert data["provider"] == "groq"
    assert data["model"] == config.GROQ_MODEL

    providers = {provider["id"]: provider for provider in data["providers"]}
    assert set(providers) == {"groq", "nvidia"}
    assert providers["groq"]["label"] == "Groq"
    assert providers["nvidia"]["label"] == "NVIDIA NIM"
    assert providers["groq"]["configured"] is True
    assert providers["nvidia"]["configured"] is False
    assert set(providers["groq"]) == {"id", "label", "configured", "models"}

    assert [model["id"] for model in providers["groq"]["models"]] == GROQ_MODEL_IDS
    assert [model["id"] for model in providers["nvidia"]["models"]] == NVIDIA_MODEL_IDS
    assert all(
        set(model) == {"id", "label"}
        for provider in providers.values()
        for model in provider["models"]
    )
    assert "groq-test-key" not in response.text
    assert "nvidia-test-key" not in response.text


def test_config_marks_provider_configured_when_its_key_is_present(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)

    data = client.get("/api/config").json()

    providers = {provider["id"]: provider for provider in data["providers"]}
    assert providers["groq"]["configured"] is True
    assert providers["nvidia"]["configured"] is True
    assert "groq-test-key" not in str(data)
    assert "nvidia-test-key" not in str(data)


def test_post_updates_runtime_selection_and_metrics(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)
    selected_model = "nvidia/nemotron-3.5-lightning-30b-a3b"

    response = client.post(
        "/api/config/llm",
        json={"provider": "nvidia", "model": selected_model},
    )

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"provider", "model", "providers"}
    assert data["provider"] == "nvidia"
    assert data["model"] == selected_model

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["model"] == selected_model


def test_chat_after_provider_switch_rebuilds_chain(monkeypatch):
    from unittest.mock import MagicMock

    from app import state as app_state

    _set_api_keys(monkeypatch, groq=True, nvidia=True)
    app_state.brain.reset()
    app_state.brain.vector_store = MagicMock()
    app_state.brain.rag_chain = MagicMock()

    fake_chain = MagicMock()
    fake_chain.invoke.return_value = {"answer": "NVIDIA answer", "context": []}

    try:
        with patch(
            "app.pipelines.naive.create_rag_chain", return_value=fake_chain
        ):
            response = client.post(
                "/api/chat",
                json={
                    "query": "hello",
                    "mode": "naive",
                    "chat_id": "provider-switch",
                },
            )
        assert response.status_code == 200
        assert response.json()["answer"] == "NVIDIA answer"
    finally:
        app_state.brain.reset()


def test_changing_llm_resets_cached_chains(monkeypatch):
    from app import state as app_state

    _set_api_keys(monkeypatch, groq=True, nvidia=False)
    app_state.brain.rag_chain = object()
    app_state.brain.graph = object()

    llm.set_selected_llm("groq", config.GROQ_MODEL)

    assert app_state.brain.rag_chain is None
    assert app_state.brain.graph is None


def test_post_rejects_unknown_provider(monkeypatch):
    _set_api_keys(monkeypatch)

    response = client.post(
        "/api/config/llm",
        json={"provider": "unknown", "model": config.GROQ_MODEL},
    )

    assert response.status_code == 400
    assert client.get("/api/config").json()["provider"] == "groq"


def test_post_rejects_model_outside_provider_catalog(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)

    response = client.post(
        "/api/config/llm",
        json={"provider": "groq", "model": NVIDIA_MODEL_IDS[0]},
    )

    assert response.status_code == 400
    assert client.get("/api/config").json()["model"] == config.GROQ_MODEL


def test_post_rejects_unconfigured_nvidia(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=False)

    response = client.post(
        "/api/config/llm",
        json={"provider": "nvidia", "model": NVIDIA_MODEL_IDS[0]},
    )

    assert response.status_code == 409
    current = client.get("/api/config").json()
    assert current["provider"] == "groq"
    assert current["model"] == config.GROQ_MODEL
    assert "nvidia-test-key" not in response.text


def test_get_llm_cache_key_includes_provider(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)
    groq_created = []
    nvidia_created = []

    class FakeChatGroq:
        def __init__(self, **kwargs):
            groq_created.append(kwargs)

    class FakeChatNVIDIA:
        def __init__(self, **kwargs):
            nvidia_created.append(kwargs)

    nvidia_module = types.ModuleType("langchain_nvidia_ai_endpoints")
    nvidia_module.ChatNVIDIA = FakeChatNVIDIA
    monkeypatch.setitem(sys.modules, "langchain_nvidia_ai_endpoints", nvidia_module)
    monkeypatch.setattr(llm, "ChatGroq", FakeChatGroq)

    llm.set_selected_llm("groq", config.GROQ_MODEL)
    groq_llm = llm.get_llm(model_name="shared-model", temperature=0)
    llm.set_selected_llm("nvidia", config.NVIDIA_MODEL)
    nvidia_llm = llm.get_llm(model_name="shared-model", temperature=0)

    llm.set_selected_llm("groq", config.GROQ_MODEL)
    assert llm.get_llm(model_name="shared-model", temperature=0) is groq_llm
    llm.set_selected_llm("nvidia", config.NVIDIA_MODEL)
    assert llm.get_llm(model_name="shared-model", temperature=0) is nvidia_llm

    assert groq_llm is not nvidia_llm
    assert len(groq_created) == 1
    assert len(nvidia_created) == 1


def test_nvidia_construction_uses_base_url_and_key(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://nvidia.example.test/v1")
    captured = {}

    class FakeChatNVIDIA:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    nvidia_module = types.ModuleType("langchain_nvidia_ai_endpoints")
    nvidia_module.ChatNVIDIA = FakeChatNVIDIA
    monkeypatch.setitem(sys.modules, "langchain_nvidia_ai_endpoints", nvidia_module)

    llm.set_selected_llm("nvidia", config.NVIDIA_MODEL)
    llm.get_llm(temperature=0.3)

    assert captured == {
        "model": config.NVIDIA_MODEL,
        "temperature": 0.3,
        "api_key": "nvidia-test-key",
        "base_url": "https://nvidia.example.test/v1",
    }


def test_nvidia_construction_forwards_max_tokens(monkeypatch):
    _set_api_keys(monkeypatch, groq=True, nvidia=True)
    captured = {}

    class FakeChatNVIDIA:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    nvidia_module = types.ModuleType("langchain_nvidia_ai_endpoints")
    nvidia_module.ChatNVIDIA = FakeChatNVIDIA
    monkeypatch.setitem(sys.modules, "langchain_nvidia_ai_endpoints", nvidia_module)

    llm.set_selected_llm("nvidia", config.NVIDIA_MODEL)
    llm.get_llm(temperature=0, max_tokens=256)

    assert captured["max_completion_tokens"] == 256
    _set_api_keys(monkeypatch, groq=True, nvidia=False)
    monkeypatch.setattr(llm, "_selected_provider", "nvidia")
    monkeypatch.setattr(llm, "_selected_model", config.NVIDIA_MODEL)

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        llm.get_llm()


def test_naive_chain_uses_selected_nvidia_without_groq_key(monkeypatch):
    from unittest.mock import MagicMock, patch

    from langchain_core.language_models import FakeListChatModel
    from langchain_core.retrievers import BaseRetriever

    from app.pipelines import naive

    _set_api_keys(monkeypatch, groq=False, nvidia=True)
    monkeypatch.setattr(llm, "_selected_provider", "nvidia")
    monkeypatch.setattr(llm, "_selected_model", config.NVIDIA_MODEL)

    class EmptyRetriever(BaseRetriever):
        def _get_relevant_documents(self, query, **kwargs):
            return []

    vector_store = MagicMock()
    vector_store.index.ntotal = 1
    vector_store.as_retriever.return_value = EmptyRetriever()

    with patch(
        "app.pipelines.naive.get_llm",
        return_value=FakeListChatModel(responses=["answer"]),
    ):
        chain = naive.create_rag_chain(vector_store, None)

    assert chain is not None


def test_chat_missing_key_message_uses_selected_provider(monkeypatch):
    from app import state as app_state

    _set_api_keys(monkeypatch, groq=False, nvidia=False)
    monkeypatch.setattr(llm, "_selected_provider", "nvidia")
    monkeypatch.setattr(llm, "_selected_model", config.NVIDIA_MODEL)
    app_state.brain.reset()
    try:
        response = client.post(
            "/api/chat",
            json={"query": "hello", "search_mode": "pdf", "chat_id": "test-chat"},
        )
    finally:
        app_state.brain.reset()

    assert response.status_code == 503
    assert "NVIDIA_API_KEY" in response.json()["detail"]
    assert "GROQ_API_KEY" not in response.json()["detail"]


def test_scrape_missing_key_message_uses_selected_provider(monkeypatch):
    from unittest.mock import MagicMock

    _set_api_keys(monkeypatch, groq=True, nvidia=False)
    monkeypatch.setattr(llm, "_selected_provider", "nvidia")
    monkeypatch.setattr(llm, "_selected_model", config.NVIDIA_MODEL)
    monkeypatch.setattr(
        "requests.get",
        MagicMock(side_effect=AssertionError("network must not be reached")),
    )

    response = client.post(
        "/api/scrape",
        data={"link": "https://example.com", "chat_id": "test-chat"},
    )

    assert response.status_code == 503
    assert "NVIDIA_API_KEY" in response.json()["detail"]
    assert "GROQ_API_KEY" not in response.json()["detail"]