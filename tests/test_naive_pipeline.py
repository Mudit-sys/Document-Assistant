"""Contract test for the naive pipeline (Variant A)."""

from unittest.mock import MagicMock, patch

from app import state as app_state
from app.pipelines import naive


def test_naive_run_returns_uniform_pipeline_result():
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = {
        "answer": "Grounded answer.",
        "context": [
            MagicMock(
                page_content="A long excerpt from a document about RAG.",
                metadata={"source_file": "paper.pdf", "page": 7},
            )
        ],
    }
    app_state.brain.rag_chain = fake_chain
    try:
        result = naive.run(
            {"query": "What is RAG?", "chat_history": "", "language": "English"}
        )
    finally:
        app_state.brain.reset()

    assert set(result) == {
        "answer",
        "suggestions",
        "citations",
        "trace",
        "latency_ms",
        "usage",
    }
    assert result["answer"] == "Grounded answer."
    assert result["suggestions"] == []
    assert result["citations"][0]["source_file"] == "paper.pdf"
    assert result["citations"][0]["page"] == 7
    assert result["usage"]["llm_calls"] == 1
    fake_chain.invoke.assert_called_once_with(
        {"input": "What is RAG?", "llm_query": "What is RAG?", "chat_history": ""}
    )


def test_naive_run_parses_suggestions_and_prompt_suffix():
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = {
        "answer": "Grounded answer.|||Q1?|||Q2?|||Q3?",
        "context": [],
    }
    app_state.brain.rag_chain = fake_chain
    try:
        result = naive.run(
            {
                "query": "What is RAG?",
                "prompt_suffix": "\n\n(IMPORTANT: append ||| suggestions)",
                "chat_history": "",
                "language": "English",
            }
        )
    finally:
        app_state.brain.reset()

    assert result["answer"] == "Grounded answer."
    assert result["suggestions"] == ["Q1?", "Q2?", "Q3?"]
    fake_chain.invoke.assert_called_once_with(
        {
            "input": "What is RAG?",
            "llm_query": "What is RAG?\n\n(IMPORTANT: append ||| suggestions)",
            "chat_history": "",
        }
    )


def test_retriever_receives_raw_query_while_llm_gets_suffixed(monkeypatch):
    """Regression: retriever must search with raw query, LLM prompt gets suffix."""
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.language_models import FakeListChatModel

    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    class CapturingRetriever(BaseRetriever):
        captured_query: str | None = None

        def _get_relevant_documents(self, query: str, **kwargs):
            self.captured_query = query
            return []

    # Create a mock vector store that returns our capturing retriever
    mock_vector_store = MagicMock()
    capturing_retriever = CapturingRetriever()
    mock_vector_store.as_retriever.return_value = capturing_retriever

    # Mock get_llm to return fake chat model
    fake_llm = FakeListChatModel(responses=["Fake answer"])

    app_state.brain.reset()
    app_state.brain.vector_store = mock_vector_store

    try:
        with patch("app.pipelines.naive.get_llm", return_value=fake_llm):
            # Create chain with our mock vector store
            chain = naive.create_rag_chain(mock_vector_store, None)

            # Invoke with input (raw query) and llm_query (suffixed)
            raw_query = "test question"
            suffixed_query = "test question\n\n(IMPORTANT: append ||| suggestions)"
            response = chain.invoke({
                "input": raw_query,
                "llm_query": suffixed_query,
                "chat_history": "",
            })

            # Verify the retriever received the raw query
            assert capturing_retriever.captured_query == raw_query

            # The response should have the fake answer
            assert "answer" in response
    finally:
        app_state.brain.reset()


def test_naive_captures_full_context_only_when_requested(monkeypatch):
    from langchain_core.documents import Document

    full_text = "full context text " * 60
    document = Document(
        page_content=full_text,
        metadata={"chunk_id": "sha1:full", "source_file": "paper.pdf", "page": 7},
    )
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = {
        "answer": "Grounded answer.",
        "context": [document],
    }
    app_state.brain.rag_chain = fake_chain
    app_state.brain.vector_store = MagicMock()
    monkeypatch.setattr(
        "app.pipelines.naive.create_rag_chain", lambda *args, **kwargs: fake_chain
    )
    try:
        captured = naive.run(
            {
                "query": "What is RAG?",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
                "capture_context": True,
            }
        )
        plain = naive.run(
            {
                "query": "What is RAG?",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
            }
        )
    finally:
        app_state.brain.reset()

    assert "captured_context" not in plain
    assert captured["captured_context"] == [
        {
            "chunk_id": "sha1:full",
            "source_file": "paper.pdf",
            "page": 7,
            "page_content": full_text,
        }
    ]