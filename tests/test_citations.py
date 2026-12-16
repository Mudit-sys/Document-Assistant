"""Citation metadata flows through the naive pipeline unchanged."""

from unittest.mock import MagicMock

from app import state as app_state
from app.pipelines import naive


def test_naive_citations_use_chunk_metadata():
    long_text = "A" * 450
    fake_chain = MagicMock()
    fake_chain.invoke.return_value = {
        "answer": "Answer",
        "context": [
            MagicMock(
                page_content=long_text,
                metadata={
                    "chunk_id": "sha1:abc123",
                    "source_file": "paper.pdf",
                    "page": 7,
                },
            )
        ],
    }
    app_state.brain.rag_chain = fake_chain
    try:
        result = naive.run({"query": "q", "chat_history": ""})
    finally:
        app_state.brain.reset()

    citation = result["citations"][0]
    assert citation["chunk_id"] == "sha1:abc123"
    assert citation["source_file"] == "paper.pdf"
    assert citation["page"] == 7
    assert citation["excerpt"] == "A" * 400 + "..."