"""Tests for the centralized follow-up suggestion protocol."""

from app.suggestions import augment_query, split_raw_answer


def test_split_raw_answer_extracts_three_suggestions():
    answer, suggestions = split_raw_answer(
        "Paris is the capital.|||What is its population?|||Best time to visit?|||Tell me more?"
    )
    assert answer == "Paris is the capital."
    assert suggestions == [
        "What is its population?",
        "Best time to visit?",
        "Tell me more?",
    ]


def test_split_raw_answer_without_delimiter():
    answer, suggestions = split_raw_answer("Plain answer with no suggestions.")
    assert answer == "Plain answer with no suggestions."
    assert suggestions == []


def test_split_raw_answer_preserves_whitespace_without_delimiter():
    answer, suggestions = split_raw_answer("  padded answer  ")
    assert answer == "  padded answer  "
    assert suggestions == []


def test_split_raw_answer_caps_at_three():
    answer, suggestions = split_raw_answer("A|||1|||2|||3|||4")
    assert answer == "A"
    assert suggestions == ["1", "2", "3"]


def test_augment_query_contains_protocol_and_language():
    augmented = augment_query("What is RAG?", "English")
    assert "What is RAG?" in augmented
    assert "|||" in augmented
    assert "English" in augmented

    spanish = augment_query("What is RAG?", "Spanish")
    assert "Spanish" in spanish