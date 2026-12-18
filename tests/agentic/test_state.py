"""State schema tests."""

from app.pipelines.agentic.state import RAGState


def test_state_accepts_all_fields():
    state: RAGState = {
        "question": "What is RAG?",
        "chat_history": "",
        "language": "English",
        "rewritten_question": "What is RAG?",
        "route": "retrieve",
        "candidates": [],
        "documents": [],
        "generation": "",
        "citations": [],
        "retrieval_attempts": 0,
        "generation_attempts": 0,
        "used_web_fallback": False,
        "allow_web_fallback": True,
        "grounded": False,
        "trace": [],
    }
    assert state["route"] == "retrieve"
    assert state["retrieval_attempts"] == 0