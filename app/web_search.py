"""Shared web search functionality using ddgs."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def ddgs_text_search(
    query: str,
    max_results: int = 5,
    region: str = "wt-wt",  # "wt-wt" means worldwide
    safesearch: str = "moderate"
) -> str:
    """Perform web search using DuckDuckGo via ddgs library.

    Args:
        query: Search query string
        max_results: Maximum number of results to return (default: 5)
        region: Region code for search (default: "wt-wt" for worldwide)
        safesearch: Safe search level: "on", "moderate", "off" (default: "moderate")

    Returns:
        Combined text from search results

    Raises:
        ImportError: If ddgs library is not available
        Exception: For any search errors
    """
    try:
        from ddgs import DDGS

        logger.info(f"Performing web search for query: {query[:100]}...")

        with DDGS() as ddgs:
            # Execute search
            results = []
            for result in ddgs.text(
                query,
                max_results=max_results,
                region=region,
                safesearch=safesearch
            ):
                if result.get('body'):
                    results.append(result['body'])
                elif result.get('description'):
                    results.append(result['description'])
                elif result.get('title'):
                    results.append(result['title'])

            if not results:
                return f"No web results found for query: {query}"

            # Combine results with some formatting
            combined = "\n\n".join(results)

            # Limit total length to avoid token overflow
            max_length = 3000
            if len(combined) > max_length:
                combined = combined[:max_length] + "... (truncated)"

            return combined

    except ImportError as e:
        logger.error(f"ddgs library not available: {e}")
        raise ImportError("ddgs package is required for web search functionality") from e
    except Exception as e:
        logger.error(f"Web search failed for query '{query}': {e}")
        raise RuntimeError(f"Web search failed: {e}") from e


def ddgs_search_simplified(
    query: str,
    max_results: int = 5
) -> str:
    """Simplified web search with default settings.

    This is the main function to use for web searches in the application.
    """
    return ddgs_text_search(query, max_results=max_results)