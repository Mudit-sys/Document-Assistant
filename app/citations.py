"""Citation marker rendering and parsing.

Advanced/agentic prompts see context blocks prefixed with [C1], [C2], ...
so the model can cite sources inline. Parsing maps those markers back to the
retrieved documents' metadata.
"""

import re

from langchain_core.documents import Document

MARKER_PATTERN = re.compile(r"\[C(\d+)\]", re.IGNORECASE)


def render_context(documents: list[Document]) -> tuple[str, list[dict]]:
    """Render documents with [C#] markers and build citation records."""
    blocks = []
    citations = []
    for index, document in enumerate(documents, start=1):
        marker = f"[C{index}]"
        source_file = document.metadata.get("source_file", "Unknown Document")
        page = document.metadata.get("page", "?")
        blocks.append(
            f"{marker} {source_file} p.{page}\n{document.page_content}"
        )
        citations.append(
            {
                "chunk_id": document.metadata.get("chunk_id", ""),
                "source_file": source_file,
                "page": page,
                "excerpt": document.page_content[:400] + "...",
                "score": None,
                "marker": marker,
            }
        )
    return "\n\n".join(blocks), citations


def parse_citations(answer: str, citations: list[dict]) -> list[dict]:
    """Return cited records in marker order, without the internal marker key."""
    parsed = []
    seen = set()
    for match in MARKER_PATTERN.finditer(answer or ""):
        index = int(match.group(1)) - 1
        if index < 0 or index >= len(citations) or index in seen:
            continue
        seen.add(index)
        parsed.append(
            {key: value for key, value in citations[index].items() if key != "marker"}
        )
    return parsed