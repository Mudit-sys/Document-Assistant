"""Reciprocal rank fusion tests."""

from langchain_core.documents import Document

from app.retrieval.hybrid import reciprocal_rank_fusion


def _doc(chunk_id, text):
    return Document(page_content=text, metadata={"chunk_id": chunk_id})


def _scored(chunk_id, text, rank, channel):
    return {
        "document": _doc(chunk_id, text),
        "score": float(rank),
        "channel": channel,
        "rank": rank,
    }


def test_rrf_merges_shared_docs_and_orders_by_combined_score():
    dense = [_scored("A", "a", 0, "dense"), _scored("B", "b", 1, "dense")]
    sparse = [_scored("B", "b", 0, "sparse"), _scored("C", "c", 1, "sparse")]

    fused = reciprocal_rank_fusion(dense, sparse)

    assert [item["document"].metadata["chunk_id"] for item in fused] == [
        "B",
        "A",
        "C",
    ]
    assert [item["rank"] for item in fused] == [0, 1, 2]
    assert all(item["channel"] == "hybrid" for item in fused)
    assert fused[0]["score"] > fused[1]["score"] > fused[2]["score"]


def test_rrf_does_not_double_count_duplicates_within_one_list():
    dense = [
        _scored("A", "a", 0, "dense"),
        _scored("A", "a duplicate", 1, "dense"),
    ]
    fused = reciprocal_rank_fusion(dense, [])
    assert len(fused) == 1
    assert fused[0]["document"].page_content == "a"


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_truncates_to_top_n():
    dense = [_scored(str(i), str(i), i, "dense") for i in range(10)]
    fused = reciprocal_rank_fusion(dense, [], top_n=3)
    assert len(fused) == 3