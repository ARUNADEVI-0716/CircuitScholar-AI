"""CPU vector store integration and benchmark metric tests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from circuitscholar.build_index import build
from circuitscholar.embeddings import DEFAULT_MODEL, DIMENSIONS, INGESTION_TOKENIZER, validate_embeddings
from circuitscholar.evaluate import first_relevant_rank, load_benchmark, metrics
from circuitscholar.pdf_extraction import BOOKS
from circuitscholar.search import retrieve
from circuitscholar.vector_store import (
    DEFAULT_CHUNKS, DEFAULT_INDEX, INDEX_NAME, VECTOR_NAME, load_chunks, load_index, save_index,
)


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.dataset, self.index = root / "chunks.jsonl", root / "index"
        book = BOOKS[0]
        self.chunks = [
            dict(chunk_id=f"example-{i}", book_id=book.book_id, textbook_title=book.textbook_title,
                 source_filename=book.source_filename, pdf_page=i + 10, text=f"example {i}",
                 section_heading="Test heading", quality_flags=["equation_review"], token_count=4)
            for i in range(3)
        ]
        with self.dataset.open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk) + "\n")
        self.chunks, self.fingerprint = load_chunks(self.dataset)
        self.vectors = np.eye(DIMENSIONS, dtype=np.float32)[:3].copy()
        self.query = np.zeros((1, DIMENSIONS), dtype=np.float32)
        self.query[0, :3] = [0.3, 0.8, 0.1]
        self.query /= np.linalg.norm(self.query)
        save_index(self.index, self.chunks, self.fingerprint, self.vectors, {})

    def test_embedding_validation(self):
        validate_embeddings(self.vectors, 3)
        for invalid in (self.vectors[:, :-1], self.vectors[:2], self.vectors * 2,
                        self.vectors * 0, np.full_like(self.vectors, np.inf),
                        self.vectors.astype(np.float64)):
            with self.assertRaises(ValueError):
                validate_embeddings(invalid, 3)

    def test_persistence_ranking_and_citation_metadata(self):
        store = load_index(self.index, self.dataset)
        self.assertEqual(store.index.ntotal, len(self.chunks))
        self.assertEqual(store.index.d, DIMENSIONS)
        hits = store.search(self.query, 8)
        self.assertEqual([h["chunk_id"] for h in hits], ["example-1", "example-0", "example-2"])
        self.assertEqual([h["score"] for h in hits], sorted((h["score"] for h in hits), reverse=True))
        self.assertEqual({k: v for k, v in hits[0].items() if k != "score"}, self.chunks[1])
        self.assertEqual(hits, load_index(self.index, self.dataset).search(self.query, 8))

    def test_invalid_query_and_top_k(self):
        store = load_index(self.index, self.dataset)
        encode = Mock(return_value=self.query)
        for query, top_k in ((" ", 5), ("good question", 0), ("good question", -1),
                             ("good question", True), ("good question", 1.5)):
            with self.assertRaises(ValueError):
                retrieve(store, encode, query, top_k)
        encode.assert_not_called()

    def test_stale_dataset_detection(self):
        with self.dataset.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "Stale vector index"):
            load_index(self.index, self.dataset)

    def test_rebuild_missing_faiss_from_cached_embeddings(self):
        (self.index / INDEX_NAME).unlink()
        manifest, status = build(self.dataset, self.index, DEFAULT_MODEL, INGESTION_TOKENIZER,
                                 16, 4, False, False)
        self.assertEqual(status, "reused_embeddings")
        self.assertEqual(manifest["dataset_sha256"], self.fingerprint)
        np.testing.assert_array_equal(load_index(self.index, self.dataset).index.reconstruct_n(),
                                      self.vectors)


class CorpusVectorTests(unittest.TestCase):
    def test_full_index_embedding_shape_and_mapping(self):
        store = load_index(DEFAULT_INDEX, DEFAULT_CHUNKS)
        vectors = np.load(DEFAULT_INDEX / VECTOR_NAME, allow_pickle=False)
        validate_embeddings(vectors, 1337)
        self.assertEqual(store.index.ntotal, 1337)
        self.assertEqual(vectors.shape, (1337, 384))
        self.assertEqual(store.manifest["chunk_ids"], [chunk["chunk_id"] for chunk in store.chunks])
        np.testing.assert_array_equal(store.index.reconstruct_n(), vectors)


class BenchmarkTests(unittest.TestCase):
    def test_metrics_and_page_matching(self):
        question = {"book_id": "fiore-dc", "supporting_pdf_pages": [41, 42]}
        hits = [{"book_id": "fiore-semiconductor", "pdf_page": 41},
                {"book_id": "fiore-dc", "pdf_page": 40},
                {"book_id": "fiore-dc", "pdf_page": 42}]
        self.assertEqual(first_relevant_rank(question, hits), 3)
        self.assertIsNone(first_relevant_rank(question, hits[:2]))
        self.assertIsNone(first_relevant_rank(question, [hits[0]] * 5 + hits[2:]))
        result = metrics([1, 3, 5, None], [1, 2, 3, 6])
        self.assertEqual([result[f"top_{k}_hit_rate"] for k in (1, 3, 5)], [0.25, 0.5, 0.75])
        self.assertAlmostEqual(result["mrr_at_5"], (1 + 1 / 3 + 1 / 5) / 4)
        self.assertEqual(result["median_query_latency_ms"], 2.5)
        self.assertEqual(result["mean_query_latency_ms"], 3)

    def test_frozen_benchmark(self):
        source = Path("evaluation/questions.jsonl")
        freeze = Path("evaluation/questions.sha256")
        questions, _ = load_benchmark(source, freeze)
        self.assertEqual(len(questions), 15)
        with TemporaryDirectory() as folder:
            changed = Path(folder) / "modified.jsonl"
            changed.write_text(source.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen SHA-256"):
                load_benchmark(changed, freeze)
