"""Search the textbooks with vector, BM25, hybrid, or reranked hybrid retrieval."""

import argparse
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .embeddings import DEFAULT_MODEL, BGEEmbedder
from .vector_store import DEFAULT_CHUNKS, DEFAULT_INDEX, VectorStore, load_index, validate_top_k


def validate_query(query: str) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must contain text")


def retrieve(store: VectorStore, embed_query: Callable[[str], np.ndarray], query: str,
             top_k: int = 5) -> list[dict]:
    validate_query(query)
    validate_top_k(top_k)
    return store.search(embed_query(query.strip()), top_k)


def search_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threads", type=int, default=4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    search_arguments(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", choices=("vector", "bm25", "hybrid", "reranked"), default="hybrid")
    parser.add_argument("--reranker-dir", type=Path)
    args = parser.parse_args()
    try:
        validate_query(args.query)
        validate_top_k(args.top_k)
        if args.method == "bm25":
            from .bm25 import BM25Index
            from .vector_store import load_chunks

            chunks, _ = load_chunks(args.chunks)
            hits = BM25Index(chunks).search(args.query, args.top_k)
        else:
            store = load_index(args.index, args.chunks)
            embedder = BGEEmbedder(args.model_dir, args.threads)
            if args.method in {"hybrid", "reranked"}:
                from .bm25 import BM25Index
                from .hybrid import HybridRetriever

                def vector(query, top_k):
                    return retrieve(store, embedder.query, query, top_k)

                hybrid = HybridRetriever(vector, BM25Index(store.chunks).search)
                if args.method == "reranked":
                    from .reranker import DEFAULT_RERANKER, RerankedRetriever, TinyBERTReranker

                    scorer = TinyBERTReranker(args.reranker_dir or DEFAULT_RERANKER, args.threads)
                    hits = RerankedRetriever(hybrid, scorer.score).search(args.query, args.top_k)
                else:
                    hits = hybrid.search(args.query, args.top_k)
            else:
                hits = retrieve(store, embedder.query, args.query, args.top_k)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Search failed: {exc}\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    for rank, hit in enumerate(hits, 1):
        print(f"{rank}. {hit['textbook_title']} | PDF page {hit['pdf_page']} | {hit['score']:.4f}")
        if hit["section_heading"]:
            print(f"   {hit['section_heading']}")
        print("  ", textwrap.shorten(hit["text"], width=360, placeholder=" ..."))


if __name__ == "__main__":
    main()
