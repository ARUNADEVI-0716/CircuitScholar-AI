"""Exercise the application boundary, cache, result envelopes and retrieval modes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from circuitscholar import application
from circuitscholar.application import HYBRID, RERANKED, AnswerApplication, ResourceError, Resources
from circuitscholar.pdf_extraction import BOOKS
from circuitscholar.vector_store import DEFAULT_CHUNKS, load_chunks


def hit(n, text="Current entering a node equals the current leaving that node."):
    book = BOOKS[0]
    return {"chunk_id": f"chunk-{n}", "text": text, "book_id": book.book_id, "score": 1.0,
            "textbook_title": book.textbook_title, "source_filename": book.source_filename,
            "section_heading": "A tested definition", "pdf_page": n + 5, "quality_flags": [],
            "source_blocks": [{"block_id": "b0", "bbox": [1, 2, 3, 4]}]}


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.hits = [hit(n) for n in range(16)]
        self.hybrid = Mock()
        self.hybrid.search.side_effect = lambda _, k: self.hits[:k]
        self.embedder = Mock()
        self.embedder.evidence_similarity.side_effect = lambda _, texts: [0.85] * len(texts)
        self.app = AnswerApplication(Resources(), self.hybrid, self.hits, self.embedder)

    def test_hybrid_envelope_reports_exact_sources_and_latency(self):
        result = self.app.answer("What happens to current entering a node?")
        self.hybrid.search.assert_called_once_with("What happens to current entering a node?", 12)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["mode"], HYBRID)
        self.assertEqual(result["retrieved_count"], 12)
        self.assertGreaterEqual(result["latency_ms"], result["retrieval_ms"])
        evidence, = result["evidence"]
        source, = result["citations"]
        self.assertEqual(source, evidence["citation"])
        self.assertEqual(evidence["text"], self.hits[0]["text"][source["start"]:source["end"]])
        self.assertEqual(self.app.statistics["indexed_pages"], 16)

    def test_challenge_scores_fifteen_and_sends_only_five(self):
        score = Mock(return_value=list(range(15)))
        with patch.object(application, "TinyBERTReranker", return_value=SimpleNamespace(score=score)) as factory, \
                patch.object(application, "structured_answer",
                             return_value={"status": "insufficient_evidence", "evidence": []}) as engine:
            self.app.retriever(RERANKED)
            result = self.app.answer("How does current travel?", RERANKED)
            self.app.retriever(RERANKED)
            factory.assert_called_once()
        self.hybrid.search.assert_called_once_with("How does current travel?", 15)
        self.assertEqual(len(score.call_args.args[1]), 15)
        self.assertEqual([row["chunk_id"] for row in engine.call_args.args[1]],
                         [f"chunk-{i}" for i in range(14, 9, -1)])
        self.assertFalse(engine.call_args.kwargs["allow_adjacent_definitions"])
        self.assertEqual(result["retrieved_count"], 5)

    def test_numerical_steps_and_unsupported_response(self):
        chunks, _ = load_chunks(DEFAULT_CHUNKS)
        app = AnswerApplication(Resources(), self.hybrid, chunks, self.embedder)
        result = app.answer("What current flows in a 3 kΩ resistor at 6 V?")
        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["calculation"]["exact_value"], "1/500")
        self.assertEqual(len(result["steps"]), 5)
        self.assertIn(r"\boxed", result["steps"][-1]["latex"])
        self.assertEqual(result["citations"][0]["pdf_page"], 79)
        result = app.answer("What is the measured current on my circuit right now?")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["citations"], [])

    def test_input_and_optional_resource_errors(self):
        for question, mode in ((" ", HYBRID), ("x" * 1601, HYBRID), ("test", "unknown")):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.app.answer(question, mode)
        with patch.object(application, "TinyBERTReranker", side_effect=OSError("missing")):
            with self.assertRaisesRegex(ResourceError, "select Hybrid"):
                self.app.retriever(RERANKED)
        self.assertIs(self.app.retriever(HYBRID)[0], self.hybrid)

    def test_resource_cache_reuses_initialized_bundle_and_retries_errors(self):
        application._cached_application.cache_clear()
        self.addCleanup(application._cached_application.cache_clear)
        stack = (self.hybrid, SimpleNamespace(chunks=self.hits), self.embedder)
        with patch.object(application, "load_retrieval_stack", side_effect=[OSError("missing"), stack]) as load:
            with self.assertRaises(ResourceError):
                application.get_application()
            self.assertIs(application.get_application(), application.get_application())
            self.assertEqual(load.call_count, 2)
