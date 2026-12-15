"""Contract test for the naive pipeline (Variant A)."""

from unittest.mock import MagicMock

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
        {"input": "What is RAG?", "chat_history": ""}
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
            "input": "What is RAG?\n\n(IMPORTANT: append ||| suggestions)",
            "chat_history": "",
        }
    )