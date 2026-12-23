"""Test for rerank bug where relevant chunks are lost due to small top_k."""

import os
import pytest
from unittest.mock import Mock
from langchain_core.documents import Document

from app.retrieval import rerank as rerank_module


def _candidate(chunk_id, text, score=1.0):
    return {
        "document": Document(page_content=text, metadata={"chunk_id": chunk_id}),
        "score": score,
        "channel": "hybrid",
        "rank": 0,
    }


class TestRerankBug:
    """Test cases for the rerank bug where relevant chunks get dropped."""

    def test_rerank_excludes_relevant_at_k4_includes_at_k8(self, monkeypatch):
        """Test that relevant chunk is excluded at K=4 but included at K=8.

        Create scenario where:
        - 4 irrelevant chunks have scores: 0.95, 0.90, 0.85, 0.80
        - Relevant chunk has score: 0.45 (would be 5th)
        - At K=4, relevant chunk is excluded
        - At K=8, relevant chunk is included (as 5th highest)
        """
        candidates = []
        fake_scores = []

        # 4 high scoring irrelevant chunks
        for i in range(4):
            candidates.append(_candidate(f"irrel{i}", f"irrelevant text {i}"))
            fake_scores.append(0.95 - i * 0.05)  # 0.95, 0.90, 0.85, 0.80

        # Relevant chunk with lower score
        candidates.append(_candidate("relevant", "DermFuse compares EfficientNet-B0 and DeiT-Small"))
        fake_scores.append(0.45)  # Relevant but low score

        # 3 more medium irrelevant chunks
        for i in range(3):
            candidates.append(_candidate(f"med{i}", f"medium text {i}"))
            fake_scores.append(0.70 - i * 0.1)  # 0.70, 0.60, 0.50

        fake_reranker = Mock()
        fake_reranker.predict = Mock(return_value=fake_scores)
        monkeypatch.setattr(rerank_module, "get_reranker", lambda: fake_reranker)

        # Test with K=4
        results_k4 = rerank_module.rerank(
            "Which two image backbone models does DermFuse compare?",
            candidates, top_k=4
        )
        chunk_ids_k4 = [r["document"].metadata["chunk_id"] for r in results_k4]

        # Test with K=8
        results_k8 = rerank_module.rerank(
            "Which two image backbone models does DermFuse compare?",
            candidates, top_k=8
        )
        chunk_ids_k8 = [r["document"].metadata["chunk_id"] for r in results_k8]

        # With K=4: relevant chunk should NOT be in results (scores: 0.95, 0.90, 0.85, 0.80)
        assert "relevant" not in chunk_ids_k4, f"Expected relevant chunk excluded at K=4, but got: {chunk_ids_k4}"

        # With K=8: relevant chunk SHOULD be in results (would be 5th highest at 0.45)
        assert "relevant" in chunk_ids_k8, f"Expected relevant chunk included at K=8, but got: {chunk_ids_k8}"

        # Ensure we have exactly K results
        assert len(results_k4) == 4
        assert len(results_k8) == 8

    def test_multiple_relevant_chunks_preserved_with_k8(self, monkeypatch):
        """Test that multiple relevant chunks are preserved with K=8 but not with K=4."""
        candidates = []
        fake_scores = []

        # 4 very high scoring irrelevant chunks
        for i in range(4):
            candidates.append(_candidate(f"high{i}", f"very irrelevant {i}"))
            fake_scores.append(0.99 - i * 0.01)  # 0.99, 0.98, 0.97, 0.96

        # 4 relevant chunks with medium-low scores
        relevant_ids = ["rel1", "rel2", "rel3", "rel4"]
        relevant_texts = [
            "EfficientNet-B0 is used",
            "DeiT-Small is compared",
            "Both models are evaluated",
            "Comparison shows results"
        ]
        relevant_scores = [0.60, 0.55, 0.50, 0.45]

        for i in range(4):
            candidates.append(_candidate(relevant_ids[i], relevant_texts[i]))
            fake_scores.append(relevant_scores[i])

        # 4 more medium irrelevant chunks with LOWER scores than relevant chunks
        for i in range(4):
            candidates.append(_candidate(f"med{i}", f"medium irrelevant {i}"))
            fake_scores.append(0.30 - i * 0.05)  # 0.30, 0.25, 0.20, 0.15 - LOWER than relevant

        fake_reranker = Mock()
        fake_reranker.predict = Mock(return_value=fake_scores)
        monkeypatch.setattr(rerank_module, "get_reranker", lambda: fake_reranker)

        # Test with K=4
        results_k4 = rerank_module.rerank("Query", candidates, top_k=4)
        chunk_ids_k4 = [r["document"].metadata["chunk_id"] for r in results_k4]

        # Test with K=8
        results_k8 = rerank_module.rerank("Query", candidates, top_k=8)
        chunk_ids_k8 = [r["document"].metadata["chunk_id"] for r in results_k8]

        # Count relevant chunks in each result
        relevant_k4 = sum(1 for cid in chunk_ids_k4 if cid in relevant_ids)
        relevant_k8 = sum(1 for cid in chunk_ids_k8 if cid in relevant_ids)

        print(f"With K=4: {relevant_k4} relevant chunks out of {len(relevant_ids)}")
        print(f"With K=8: {relevant_k8} relevant chunks out of {len(relevant_ids)}")

        # With K=4: likely 0 or very few relevant chunks (scores 0.45-0.60 vs 0.96+)
        # With K=8: should have at least 2 relevant chunks (they're positions 5-8)
        assert relevant_k4 < relevant_k8, f"K=8 should preserve more relevant chunks than K=4, got {relevant_k4} vs {relevant_k8}"
        assert relevant_k8 >= 2, f"Expected at least 2 relevant chunks with K=8, got {relevant_k8}"

    def test_config_default_is_8_considering_env(self):
        """Verify configuration default is 8, accounting for environment overrides."""
        import importlib
        import app.config

        # Save original env value
        original_value = os.environ.get("RERANK_FINAL_K")

        try:
            # Test 1: Without env var, should be 8
            if "RERANK_FINAL_K" in os.environ:
                del os.environ["RERANK_FINAL_K"]
            importlib.reload(app.config)
            assert app.config.RERANK_FINAL_K == 8, f"Default should be 8, got {app.config.RERANK_FINAL_K}"

            # Test 2: With env var set to 10, should be 10
            os.environ["RERANK_FINAL_K"] = "10"
            importlib.reload(app.config)
            assert app.config.RERANK_FINAL_K == 10, f"With RERANK_FINAL_K=10 env var, should be 10, got {app.config.RERANK_FINAL_K}"

            # Test 3: With invalid env var, should fall back to 8
            os.environ["RERANK_FINAL_K"] = "invalid"
            try:
                importlib.reload(app.config)
                # If it doesn't raise, the value should be 8 (default)
                assert app.config.RERANK_FINAL_K == 8, f"With invalid env var, should default to 8, got {app.config.RERANK_FINAL_K}"
            except ValueError:
                # config.py uses int() which raises ValueError for invalid input
                # This is also acceptable behavior
                pass

        finally:
            # Restore original env
            if original_value is not None:
                os.environ["RERANK_FINAL_K"] = original_value
            else:
                if "RERANK_FINAL_K" in os.environ:
                    del os.environ["RERANK_FINAL_K"]
            importlib.reload(app.config)