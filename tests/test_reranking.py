"""Validate cross-encoder ranking, candidate recall, and citation integrity."""

import math
import unittest
from unittest.mock import Mock

from circuitscholar.compare_reranking import summarize_depth
from circuitscholar.reranker import (
    DEFAULT_RERANKER, RERANK_LIMIT, RerankedRetriever, TinyBERTReranker, rerank_candidates,
)


def hit(chunk_id, book_id, pdf_page):
    return {
        "chunk_id": chunk_id, "book_id": book_id, "pdf_page": pdf_page,
        "textbook_title": f"Book {book_id}", "source_filename": f"{book_id}.pdf",
        "section_heading": "Example", "quality_flags": ["equation_review"],
        "source_blocks": [{"block_id": "b0", "bbox": [1, 2, 3, 4]}],
        "text": f"Evidence {chunk_id}", "score": 0.031,
    }


class RerankerTests(unittest.TestCase):
    def test_scores_reorder_without_mutating_citations(self):
        a, b, c = hit("a", "dc", 18), hit("b", "sd", 18), hit("c", "dc", 20)
        score = Mock(return_value=[-2.0, 1.0, 1.0])
        results = rerank_candidates(" circuit ", [a, b, c], score, top_k=2)
        score.assert_called_once_with("circuit", [a["text"], b["text"], c["text"]])
        self.assertEqual(results, [{**b, "rrf_score": 0.031, "score": 1.0},
                                   {**c, "rrf_score": 0.031, "score": 1.0}])
        self.assertEqual(b["score"], 0.031)

    def test_empty_and_invalid_scores(self):
        scorer = Mock()
        self.assertEqual(rerank_candidates("query", [], scorer), [])
        scorer.assert_not_called()
        for scores in ([], [math.inf], [math.nan], [1.0, 2.0]):
            with self.assertRaisesRegex(ValueError, "finite cross-encoder score"):
                rerank_candidates("query", [hit("a", "dc", 18)], lambda *_: scores)
        with self.assertRaises(ValueError):
            rerank_candidates(" ", [], scorer)

    def test_search_reranks_fixed_input_budget(self):
        hybrid = Mock()
        hybrid.search.return_value = [hit(str(i), "dc", i + 1) for i in range(RERANK_LIMIT)]
        reranker = RerankedRetriever(hybrid, lambda _, texts: list(range(len(texts))))
        self.assertEqual([r["pdf_page"] for r in reranker.search("query", 3)], [15, 14, 13])
        hybrid.search.assert_called_once_with("query", RERANK_LIMIT)
        with self.assertRaises(ValueError):
            reranker.search("query", RERANK_LIMIT + 1)

    def test_candidate_recall_is_separate_from_top_five(self):
        common = {"unique_candidates": 30, "hybrid_ms": 1, "reranker_ms": 2, "reranked_ms": 3}
        rows = [
            {**common, "vector_candidate_rank": 18, "bm25_candidate_rank": None,
             "rrf_candidate_rank": None, "hybrid_first_rank": None, "reranked_first_rank": None},
            {**common, "vector_candidate_rank": None, "bm25_candidate_rank": 10,
             "rrf_candidate_rank": 11, "hybrid_first_rank": None, "reranked_first_rank": 2},
        ]
        summary = summarize_depth(rows)
        self.assertEqual(summary["union_recall"], 1.0)
        self.assertEqual(summary["rrf_top_15_recall"], 0.5)
        self.assertEqual(summary["hybrid"]["top_5_hit_rate"], 0)
        self.assertEqual(summary["reranked"]["top_5_hit_rate"], 0.5)
        self.assertEqual(summary["reranked"]["mrr_at_5"], 0.25)

    @unittest.skipUnless((DEFAULT_RERANKER / "model.safetensors").is_file(),
                         "Download the local TinyBERT snapshot for the CPU integration test")
    def test_local_model_scores_long_passages_in_batches(self):
        scorer = TinyBERTReranker(DEFAULT_RERANKER, threads=2, batch_size=1)
        scores = scorer.score("What is resistance?", ["The resistor limits current. " * 120,
                                                       "A train stops at the station."])
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(map(math.isfinite, scores)))
        self.assertTrue(all(p.device.type == "cpu" for p in scorer.model.parameters()))
        with self.assertRaisesRegex(ValueError, "Query is too long"):
            scorer.score("electrical " * 520, ["A resistor."])
