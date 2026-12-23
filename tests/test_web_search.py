"""Tests for web search functionality."""

import pytest
from unittest.mock import Mock, patch

from app.web_search import ddgs_text_search, ddgs_search_simplified


class TestWebSearch:
    """Test cases for web search functionality."""

    def test_ddgs_text_search_success(self):
        """Test successful web search with ddgs."""
        mock_results = [
            {"body": "Result 1 body text", "title": "Result 1"},
            {"body": "Result 2 body text", "title": "Result 2"},
            {"title": "Result 3", "description": "Result 3 description"},
        ]

        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(return_value=mock_results)

        # Mock DDGS class
        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        # Patch the import inside the function
        with patch('ddgs.DDGS', mock_ddgs_class):
            result = ddgs_text_search("test query", max_results=3)

        # Check that DDGS was called with correct parameters
        mock_ddgs_instance.text.assert_called_once_with(
            "test query", max_results=3, region="wt-wt", safesearch="moderate"
        )

        # Check that results are combined
        assert "Result 1 body text" in result
        assert "Result 2 body text" in result
        assert "Result 3 description" in result  # Should use description when no body

    def test_ddgs_text_search_no_results(self):
        """Test web search with no results."""
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(return_value=[])

        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        with patch('ddgs.DDGS', mock_ddgs_class):
            result = ddgs_text_search("test query")

        assert "No web results found for query" in result

    def test_ddgs_text_search_truncation(self):
        """Test that long results are truncated."""
        # Create a result that's longer than max_length
        long_text = "x" * 4000
        mock_results = [{"body": long_text}]

        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(return_value=mock_results)

        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        with patch('ddgs.DDGS', mock_ddgs_class):
            result = ddgs_text_search("test query")

        # Should be truncated
        assert len(result) < 4000
        assert "... (truncated)" in result

    def test_ddgs_text_search_import_error(self):
        """Test when ddgs library is not available."""
        # Mock ImportError for ddgs import
        with patch('ddgs.DDGS', side_effect=ImportError("No module named 'ddgs'")):
            with pytest.raises(ImportError, match="ddgs package is required"):
                ddgs_text_search("test query")

    def test_ddgs_text_search_exception(self):
        """Test when ddgs search raises an exception."""
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(side_effect=Exception("Search failed"))

        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        with patch('ddgs.DDGS', mock_ddgs_class):
            with pytest.raises(RuntimeError, match="Web search failed"):
                ddgs_text_search("test query")

    def test_ddgs_search_simplified_success(self):
        """Test simplified search wrapper."""
        mock_results = [{"body": "Test result"}]

        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(return_value=mock_results)

        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        with patch('ddgs.DDGS', mock_ddgs_class):
            result = ddgs_search_simplified("test query")

        assert "Test result" in result

    def test_ddgs_search_simplified_exception(self):
        """Test simplified search when exception occurs."""
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text = Mock(side_effect=Exception("Search failed"))

        mock_ddgs_class = Mock()
        mock_ddgs_class.return_value.__enter__ = Mock(return_value=mock_ddgs_instance)
        mock_ddgs_class.return_value.__exit__ = Mock(return_value=None)

        with patch('ddgs.DDGS', mock_ddgs_class):
            with pytest.raises(RuntimeError, match="Web search failed"):
                ddgs_search_simplified("test query")