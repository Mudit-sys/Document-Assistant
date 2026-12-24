"""Reciprocal rank fusion tests."""

import pytest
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
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1]["score"] == pytest.approx(1 / 61)
    assert fused[2]["score"] == pytest.approx(1 / 62)
    assert fused[0]["score"] > fused[1]["score"] > fused[2]["score"]


def test_rrf_sparse_weight_changes_ordering():
    dense = [_scored("A", "a", 0, "dense")]
    sparse = [_scored("B", "b", 0, "sparse")]

    default_fused = reciprocal_rank_fusion(dense, sparse)
    weighted_fused = reciprocal_rank_fusion(
        dense,
        sparse,
        dense_weight=1.0,
        sparse_weight=2.0,
    )

    assert [item["document"].metadata["chunk_id"] for item in default_fused] == [
        "A",
        "B",
    ]
    assert [item["document"].metadata["chunk_id"] for item in weighted_fused] == [
        "B",
        "A",
    ]
    assert weighted_fused[0]["score"] == pytest.approx(2 / 61)
    assert weighted_fused[1]["score"] == pytest.approx(1 / 61)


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


def test_rrf_missing_chunk_id_uses_content_key():
    first = {
        "document": Document(page_content="same", metadata={}),
        "score": 1.0,
        "channel": "dense",
        "rank": 0,
    }
    duplicate = {
        "document": Document(page_content="same", metadata={}),
        "score": 0.5,
        "channel": "sparse",
        "rank": 0,
    }
    fused = reciprocal_rank_fusion([first], [duplicate])
    assert len(fused) == 1
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 61)