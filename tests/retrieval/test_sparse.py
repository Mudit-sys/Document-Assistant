"""BM25 sparse retrieval primitive tests."""

from app.retrieval.sparse import bm25_search, build_bm25, tokenize


def _records():
    return [
        {
            "chunk_id": "a",
            "page_content": "retrieval augmented generation",
            "metadata": {"chunk_id": "a", "source_file": "a.pdf", "page": 1, "chat_id": None},
        },
        {
            "chunk_id": "b",
            "page_content": "cooking pasta with tomato sauce",
            "metadata": {"chunk_id": "b", "source_file": "b.pdf", "page": 2, "chat_id": None},
        },
        {
            "chunk_id": "c",
            "page_content": "quantum physics and entanglement",
            "metadata": {"chunk_id": "c", "source_file": "c.pdf", "page": 3, "chat_id": None},
        },
    ]


def test_tokenize_lowercases_words():
    assert tokenize("Retrieval-Augmented, Generation!") == [
        "retrieval",
        "augmented",
        "generation",
    ]


def test_build_bm25_empty_returns_none():
    assert build_bm25([]) is None
    assert bm25_search(None, [], "anything") == []


def test_bm25_ranks_matching_document_first():
    records = _records()
    index = build_bm25(records)
    results = bm25_search(index, records, "retrieval augmented", k=2)

    assert results[0]["document"].metadata["chunk_id"] == "a"
    assert results[0]["channel"] == "sparse"
    assert results[0]["rank"] == 0
    assert results[0]["score"] > results[1]["score"]


def test_bm25_absent_terms_return_empty():
    records = _records()
    index = build_bm25(records)
    assert bm25_search(index, records, "zzzzunknown") == []


def test_bm25_one_record_nonmatching_query_returns_empty():
    records = [_records()[0]]
    index = build_bm25(records)
    assert bm25_search(index, records, "cooking") == []


def test_bm25_all_untokenizable_corpus_returns_none():
    records = [
        {"chunk_id": "x", "page_content": "!!!", "metadata": {}},
        {"chunk_id": "y", "page_content": "", "metadata": {}},
    ]
    assert build_bm25(records) is None
    assert bm25_search(None, records, "anything") == []


def test_bm25_k_limits_and_zero():
    records = _records()
    index = build_bm25(records)
    assert len(bm25_search(index, records, "retrieval", k=1)) == 1
    assert bm25_search(index, records, "retrieval", k=0) == []
    assert len(bm25_search(index, records, "retrieval", k=99)) == 3