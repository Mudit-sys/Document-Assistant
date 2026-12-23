"""Cross-encoder reranking tests."""

from langchain_core.documents import Document

from app.retrieval import rerank as rerank_module


def _candidate(chunk_id, text):
    return {
        "document": Document(page_content=text, metadata={"chunk_id": chunk_id}),
        "score": 1.0,
        "channel": "hybrid",
        "rank": 0,
    }


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        return self.scores


def test_rerank_orders_by_score_and_truncates(monkeypatch):
    fake = FakeReranker([0.1, 0.9, 0.5])
    monkeypatch.setattr(rerank_module, "get_reranker", lambda: fake)
    candidates = [
        _candidate("a", "a"),
        _candidate("b", "b"),
        _candidate("c", "c"),
    ]

    results = rerank_module.rerank("query", candidates, top_k=2)

    assert [r["document"].metadata["chunk_id"] for r in results] == ["b", "c"]
    assert [r["channel"] for r in results] == ["reranked", "reranked"]
    assert [r["rank"] for r in results] == [0, 1]
    assert fake.calls[0][0] == ("query", "a")
    assert len(fake.calls[0]) == 3


def test_rerank_empty_candidates_skips_model(monkeypatch):
    fake = FakeReranker([])
    monkeypatch.setattr(rerank_module, "get_reranker", lambda: fake)
    assert rerank_module.rerank("query", []) == []
    assert fake.calls == []