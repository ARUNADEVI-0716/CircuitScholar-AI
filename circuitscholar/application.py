"""Cached, thread-safe interface for the local CircuitScholar application."""

import logging
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import ClassVar

from .answer import load_retrieval_stack
from .embeddings import DEFAULT_MODEL
from .math_presentation import format_solution
from .reranker import DEFAULT_RERANKER, RerankedRetriever, TinyBERTReranker
from .search import validate_query
from .structured_answers import EVIDENCE_DEPTH, structured_answer
from .vector_store import DEFAULT_CHUNKS, DEFAULT_INDEX

HYBRID = "hybrid"
RERANKED = "reranked"
CHALLENGE_TOP_K = 5
MAX_QUESTION_CHARS = 1600
LOGGER = logging.getLogger(__name__)


class ResourceError(RuntimeError):
    """The configured local knowledge base or model could not be used."""


@dataclass(frozen=True)
class Resources:
    chunks: Path = DEFAULT_CHUNKS
    index: Path = DEFAULT_INDEX
    model_dir: Path = DEFAULT_MODEL
    reranker_dir: Path = DEFAULT_RERANKER
    threads: int = 4
    # The stack loader starts with hybrid and reuses it when reranking is requested.
    rerank: ClassVar[bool] = False


class AnswerApplication:
    def __init__(self, config: Resources, hybrid, chunks, embedder):
        self.config = config
        self.hybrid = hybrid
        self.embedder = embedder
        self.corpus = {chunk["chunk_id"]: chunk for chunk in chunks}
        self._pages = {(chunk["book_id"], chunk["pdf_page"]) for chunk in chunks}
        self._book_counts = Counter(chunk["book_id"] for chunk in chunks)
        self._reranked = None
        self._lock = RLock()

    @property
    def statistics(self) -> dict:
        return {"textbooks": len(self._book_counts), "indexed_pages": len(self._pages),
                "chunks": len(self.corpus), "chunks_by_book": dict(self._book_counts)}

    def retriever(self, mode):
        if mode == HYBRID:
            return self.hybrid, EVIDENCE_DEPTH
        if mode != RERANKED:
            raise ValueError("Select hybrid or reranked retrieval.")
        with self._lock:
            if self._reranked is None:
                try:
                    model = TinyBERTReranker(self.config.reranker_dir, self.config.threads)
                    self._reranked = RerankedRetriever(self.hybrid, model.score)
                except (OSError, RuntimeError, ImportError, ValueError, KeyError) as exc:
                    LOGGER.warning("Could not initialize the reranker: %s", exc)
                    raise ResourceError("Reranking is unavailable. Install the local TinyBERT "
                                        "snapshot or select Hybrid.") from exc
            return self._reranked, CHALLENGE_TOP_K

    def answer_with_hits(self, question: str, mode: str = HYBRID) -> tuple[dict, list[dict]]:
        validate_query(question)
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Keep the question within {MAX_QUESTION_CHARS:,} characters.")
        start = perf_counter()
        with self._lock:
            retriever, limit = self.retriever(mode)
            retrieval_start = perf_counter()
            hits = retriever.search(question, limit)
            retrieved_at = perf_counter()
            result = structured_answer(question, hits, self.corpus, self.embedder.evidence_similarity,
                                       allow_adjacent_definitions=(mode == HYBRID))
        calculation = result.get("calculation")
        steps = format_solution(calculation) if calculation else []
        return {
            **result, "steps": steps, "citations": [item["citation"] for item in result["evidence"]],
            "mode": mode, "retrieved_count": len(hits),
            "retrieval_ms": (retrieved_at - retrieval_start) * 1000,
            "latency_ms": (perf_counter() - start) * 1000,
        }, hits

    def answer(self, question: str, mode: str = HYBRID) -> dict:
        return self.answer_with_hits(question, mode)[0]


_cache_lock = RLock()


@lru_cache(maxsize=1)
def _cached_application(config: Resources) -> AnswerApplication:
    try:
        hybrid, store, embedder = load_retrieval_stack(config)
        return AnswerApplication(config, hybrid, store.chunks, embedder)
    except (OSError, RuntimeError, ImportError, ValueError, KeyError) as exc:
        LOGGER.warning("Could not initialize the local knowledge base: %s", exc)
        raise ResourceError("The local knowledge base could not start. Verify the processed chunks, "
                            "FAISS index, and BGE snapshot, then retry. See Windows setup in the README.") from exc


def get_application(config: Resources = Resources()) -> AnswerApplication:
    """Reuse one resource bundle per process and serialize initial cache fills."""
    with _cache_lock:
        return _cached_application(config)
