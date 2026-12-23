"""Test web fallback exception handling."""

import pytest
from unittest.mock import Mock, patch

from app.api.ask import ChatRequest, _web_fallback
from app.pipelines.agentic.nodes import fallback as agentic_fallback
from app.pipelines.agentic.state import RAGState


class TestWebFallbackExceptionHandling:
    """Test that web fallback properly handles ddgs exceptions."""

    def test_agentic_fallback_exception_sets_used_web_fallback_false(self):
        """Test that agentic fallback sets used_web_fallback=False on exception."""
        # Create initial state
        state = RAGState({
            "question": "test query",
            "allow_web_fallback": True,
            "trace": []
        })

        # Mock _web_search to raise exception
        with patch('app.pipelines.agentic.nodes._web_search', side_effect=Exception("DDGS failed")):
            result_state = agentic_fallback(state)

        # Should set used_web_fallback=False and honest answer
        assert result_state["used_web_fallback"] is False
        assert result_state["generation"] == "I don't know based on the provided documents."
        assert result_state["citations"] == []
        assert result_state["suggestions"] == []

        # Check trace contains error info
        assert len(result_state["trace"]) == 1
        trace_entry = result_state["trace"][0]
        assert trace_entry["step"] == "fallback"
        assert "web failed" in trace_entry["decision"]
        assert "error" in trace_entry["detail"]

    def test_agentic_fallback_success_sets_used_web_fallback_true(self):
        """Test that agentic fallback sets used_web_fallback=True on success."""
        # Create initial state
        state = RAGState({
            "question": "test query",
            "allow_web_fallback": True,
            "trace": [],
            "_llm_calls": 0
        })

        mock_web_data = "Web search result 1\nWeb search result 2"

        # Mock web search and LLM chain
        with patch('app.pipelines.agentic.nodes._web_search', return_value=mock_web_data):
            with patch('app.pipelines.agentic.nodes._invoke_text_chain') as mock_invoke:
                mock_invoke.return_value = "Web answer|||web_suggestion1|||web_suggestion2"

                result_state = agentic_fallback(state)

        # Should set used_web_fallback=True and web answer
        assert result_state["used_web_fallback"] is True
        assert result_state["generation"] == "Web answer"
        assert len(result_state["citations"]) == 1
        assert result_state["citations"][0]["source_file"] == "Live Internet (DuckDuckGo Engine)"
        assert result_state["suggestions"] == ["web_suggestion1", "web_suggestion2"]

        # Check trace
        assert len(result_state["trace"]) == 1
        trace_entry = result_state["trace"][0]
        assert trace_entry["step"] == "fallback"
        assert trace_entry["decision"] == "web"

    def test_api_fallback_exception_preserves_answer_and_does_not_use_web(self):
        request = ChatRequest(query="test query")
        with patch(
            "app.web_search.ddgs_search_simplified",
            side_effect=RuntimeError("DDGS failed"),
        ):
            answer, sources, suggestions, used_web = _web_fallback(
                request, "original answer", ["original suggestion"]
            )

        assert answer == "original answer"
        assert sources == []
        assert suggestions == ["original suggestion"]
        assert used_web is False

    def test_api_fallback_success_uses_web_and_returns_web_source(self):
        request = ChatRequest(query="test query")
        mock_response = Mock(content="Web answer")
        mock_chain = Mock()
        mock_chain.invoke.return_value = mock_response
        with (
            patch("app.web_search.ddgs_search_simplified", return_value="Web result"),
            patch("app.llm.get_llm", return_value=mock_chain),
            patch("langchain_core.prompts.PromptTemplate") as mock_prompt,
        ):
            mock_prompt.from_template.return_value.__or__.return_value = mock_chain
            answer, sources, suggestions, used_web = _web_fallback(
                request, "original answer", ["original suggestion"]
            )

        assert "Web answer" in answer
        assert used_web is True
        assert sources == [{
            "page_content": "Web result...",
            "source_file": "Live Internet (DuckDuckGo Engine)",
            "page": "Web Search",
        }]
        assert suggestions == ["original suggestion"]