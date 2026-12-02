"""Check lexical ranking, fusion, and physical-page citation preservation."""

import unittest
from unittest.mock import Mock

from circuitscholar.bm25 import BM25Index, tokenize
from circuitscholar.evaluate import first_relevant_rank
from circuitscholar.hybrid import HybridRetriever, reciprocal_rank_fusion
from circuitscholar.pdf_extraction import BOOKS


def chunk(chunk_id, text, page, book=BOOKS[0]):
    return {
        "chunk_id": chunk_id, "text": text, "pdf_page": page, "book_id": book.book_id,
        "textbook_title": book.textbook_title, "source_filename": book.source_filename,
        "section_heading": "Example", "quality_flags": ["equation_review"],
        "source_blocks": [{"block_id": "b0", "bbox": [1, 2, 3, 4]}],
    }


class KeywordTests(unittest.TestCase):
    def test_electronics_tokens_and_canonical_text(self):
        self.assertEqual(tokenize("3.3kΩ ± 2µA; η"), ["3.3", "kω", "2", "μa", "η"])
        evidence = chunk("a", "Use 3.3kΩ in the circuit.", 18)
        index = BM25Index([evidence, chunk("b", "Use 5 µA.", 44, BOOKS[1])])
        hit, = index.search("3.3 kΩ")
        self.assertGreater(hit.pop("score"), 0)
        self.assertEqual(hit, evidence)

    def test_ranking_and_deterministic_ties(self):
        index = BM25Index([chunk("z", "network circuit", 2), chunk("a", "network circuit", 3),
                           chunk("b", "network network", 4)])
        hits = index.search("network", 2)
        self.assertEqual([h["chunk_id"] for h in hits], ["b", "a"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])
        self.assertEqual(index.search("unseen"), [])
        self.assertEqual(index.search("!!!"), [])
        with self.assertRaises(ValueError):
            index.search(" ")
        with self.assertRaises(ValueError):
            index.search("network", 0)


class FusionTests(unittest.TestCase):
    def test_rrf_uses_ranks_and_deduplicates_chunks(self):
        a, b, c = (dict(chunk_id=key, score=score)
                   for key, score in (("a", 700), ("b", 0.2), ("c", 900)))
        hits = reciprocal_rank_fusion([[a, b, a], [c, b]], 3, rank_constant=60)
        self.assertEqual([h["chunk_id"] for h in hits], ["b", "a", "c"])
        self.assertAlmostEqual(hits[0]["score"], 2 / 62)
        self.assertAlmostEqual(hits[1]["score"], 1 / 61)
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], rank_constant=0)

    def test_physical_page_and_book_identity_survive_fusion(self):
        dc = chunk("dc", "charge unit", 18)
        semiconductor = chunk("sd", "charge carrier", 18, BOOKS[1])
        vector = Mock(return_value=[semiconductor, dc])
        keyword = Mock(return_value=[dc])
        results = HybridRetriever(vector, keyword, depth=12).search("charge", 5)
        vector.assert_called_once_with("charge", 12)
        keyword.assert_called_once_with("charge", 12)
        self.assertEqual([{k: v for k, v in h.items() if k != "score"} for h in results],
                         [dc, semiconductor])
        expected = {"book_id": BOOKS[1].book_id, "supporting_pdf_pages": [18]}
        self.assertEqual(first_relevant_rank(expected, results), 2)
