"""Answer questions with local retrieval and citation-validated excerpts."""

import argparse
import json
import sys
from pathlib import Path

from .bm25 import BM25Index
from .generation import DEFAULT_GENERATOR, LocalGenerator
from .grounding import PASSAGES, answer_question
from .hybrid import HybridRetriever
from .search import retrieve, search_arguments, validate_query
from .vector_store import load_index


def answer_arguments(parser):
    search_arguments(parser)
    parser.add_argument("--generator-dir", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--reranker-dir", type=Path)


def load_retriever(args):
    from .embeddings import BGEEmbedder

    store = load_index(args.index, args.chunks)
    embedder = BGEEmbedder(args.model_dir, args.threads)

    def vector(query, top_k):
        return retrieve(store, embedder.query, query, top_k)

    hybrid = HybridRetriever(vector, BM25Index(store.chunks).search)
    if args.rerank:
        from .reranker import DEFAULT_RERANKER, RerankedRetriever, TinyBERTReranker

        scorer = TinyBERTReranker(args.reranker_dir or DEFAULT_RERANKER, args.threads)
        return RerankedRetriever(hybrid, scorer.score), store
    return hybrid, store


def render_answer(answer: dict) -> str:
    citation = answer["citation"]
    if citation is None:
        return answer["text"]
    label = "Textbook excerpt"
    if answer["status"] == "formula_evidence":
        label = "Formula evidence. Any numerical values in the excerpt belong to the textbook."
    lines = [label, "", answer["text"], "",
             f"[{citation['textbook_title']}, PDF page {citation['pdf_page']}]"]
    if answer["status"] == "formula_evidence":
        lines.append("A checked numerical result for the requested inputs is unavailable.")
    if "equation_review" in citation["quality_flags"]:
        lines.append("Verify the equation layout against the cited PDF before calculating.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    answer_arguments(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        validate_query(args.query)
        retriever, _ = load_retriever(args)
        generator = LocalGenerator(args.generator_dir, args.threads)
        answer = answer_question(args.query, retriever.search(args.query, PASSAGES), generator.choose)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Answer failed: {exc}\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(answer, ensure_ascii=False, indent=2) if args.json else render_answer(answer))


if __name__ == "__main__":
    main()
