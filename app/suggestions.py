"""Follow-up suggestion helpers.

The `|||` delimiter protocol used by the UI lives here and nowhere else.
All modes flow through these helpers so pipeline code stays clean and
the UI contract stays consistent.
"""

DELIMITER = "|||"


def suggestion_suffix(language: str) -> str:
    """The instruction appended to the LLM prompt for the UI protocol."""
    lang_instruction = (
        f" You MUST translate your entire answer and output perfectly into {language}."
        if language != "English"
        else ""
    )
    return (
        f"\n\n(IMPORTANT:{lang_instruction} At the very end of your answer, regardless "
        f"of language, you MUST append the exact delimiter '{DELIMITER}' followed "
        f"by exactly 3 short, intelligent suggested follow-up questions the user "
        f"can ask next in {language}, separated by '{DELIMITER}'.)"
    )


def augment_query(query: str, language: str) -> str:
    """Append the suggestion instruction used by the existing UI protocol."""
    return query + suggestion_suffix(language)


def split_raw_answer(raw_answer: str) -> tuple[str, list[str]]:
    """Split a raw LLM answer into (clean answer, up to 3 suggestions)."""
    if DELIMITER in raw_answer:
        parts = raw_answer.split(DELIMITER)
        return parts[0].strip(), [p.strip() for p in parts[1:] if p.strip()][:3]
    return raw_answer, []