"""Citation marker rendering and parsing."""

from langchain_core.documents import Document

from app.citations import parse_citations, render_context


def _docs():
    return [
        Document(
            page_content="First document text.",
            metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
        ),
        Document(
            page_content="Second document text.",
            metadata={"chunk_id": "sha1:b", "source_file": "b.pdf", "page": 2},
        ),
    ]


def test_render_context_marks_documents_and_builds_citations():
    context, citations = render_context(_docs())

    assert "[C1] a.pdf p.1\nFirst document text." in context
    assert "[C2] b.pdf p.2\nSecond document text." in context
    assert [c["marker"] for c in citations] == ["[C1]", "[C2]"]
    assert citations[0]["chunk_id"] == "sha1:a"
    assert citations[0]["excerpt"] == "First document text...."


def test_parse_citations_returns_cited_subset_in_order():
    _, citations = render_context(_docs())
    answer = "The second source says so [C2]."

    parsed = parse_citations(answer, citations)

    assert [c["chunk_id"] for c in parsed] == ["sha1:b"]
    assert "marker" not in parsed[0]


def test_parse_citations_deduplicates_and_ignores_invalid_markers():
    _, citations = render_context(_docs())
    parsed = parse_citations("A [C1] and again [C1], bad [C9].", citations)
    assert [c["chunk_id"] for c in parsed] == ["sha1:a"]


def test_parse_citations_without_markers_returns_empty():
    _, citations = render_context(_docs())
    assert parse_citations("No citations here.", citations) == []