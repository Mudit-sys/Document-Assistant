"""Dense retrieval primitive tests."""

from langchain_core.documents import Document

from app.retrieval.dense import dense_search


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def similarity_search_with_score(self, query, k):
        self.calls.append({"query": query, "k": k})
        return self.results


def test_dense_search_formats_scored_documents():
    store = FakeStore(
        [
            (Document(page_content="a", metadata={"chunk_id": "a", "chat_id": None}), 0.1),
            (Document(page_content="b", metadata={"chunk_id": "b", "chat_id": None}), 0.9),
        ]
    )
    results = dense_search(store, "question", k=2)

    assert store.calls == [{"query": "question", "k": 2}]
    assert [r["channel"] for r in results] == ["dense", "dense"]
    assert [r["rank"] for r in results] == [0, 1]
    assert [r["score"] for r in results] == [0.1, 0.9]
    assert [r["document"].page_content for r in results] == ["a", "b"]