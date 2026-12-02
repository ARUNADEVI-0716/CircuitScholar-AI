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
    retriever, store, _ = load_retrieval_stack(args)
    return retriever, store


def load_retrieval_stack(args):
    from .embeddings import BGEEmbedder

    store = load_index(args.index, args.chunks)
    embedder = BGEEmbedder(args.model_dir, args.threads)

    def vector(query, top_k):
        return retrieve(store, embedder.query, query, top_k)

    hybrid = HybridRetriever(vector, BM25Index(store.chunks).search)
    if args.rerank:
        from .reranker import DEFAULT_RERANKER, RerankedRetriever, TinyBERTReranker

        scorer = TinyBERTReranker(args.reranker_dir or DEFAULT_RERANKER, args.threads)
        return RerankedRetriever(hybrid, scorer.score), store, embedder
    return hybrid, store, embedder


def render_answer(answer: dict, *, steps: bool = False) -> str:
    if "evidence" in answer:
        return render_structured(answer, steps=steps)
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


def render_structured(answer: dict, *, steps: bool = False) -> str:
    if not answer["evidence"]:
        return answer["text"]
    lines = []
    calculation = answer.get("calculation")
    if calculation and steps:
        from .math_presentation import format_solution

        for section in format_solution(calculation):
            lines.extend([section["label"], section["text"], ""])
    elif calculation:
        lines.extend([answer["text"], f"Verified formula: {calculation['formula']}",
                      "Converted inputs: " + ", ".join(
                          f"{item['variable']} = {item['si_value']} {item['si_unit']}"
                          for item in calculation["inputs"]),
                      f"Substitution: {calculation['substitution']}", ""])
    for item in answer["evidence"]:
        citation = item["citation"]
        lines.extend([item["text"], f"[{citation['textbook_title']}, PDF page {citation['pdf_page']}]"])
        if not calculation and "equation_review" in citation["quality_flags"]:
            lines.append("Inspect uncertain equation layout in the cited PDF before calculating.")
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    answer_arguments(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--engine", choices=("structured", "qwen", "verified"), default="structured")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--steps", action="store_true", help="Show the five numerical solution sections")
    args = parser.parse_args()
    try:
        validate_query(args.query)
        retriever, store, embedder = load_retrieval_stack(args)
        generator = LocalGenerator(args.generator_dir, args.threads) if args.engine != "structured" else None
        if args.engine == "qwen":
            answer = answer_question(args.query, retriever.search(args.query, PASSAGES), generator.choose)
        else:
            from .structured_answers import EVIDENCE_DEPTH, structured_answer

            hits = retriever.search(args.query, EVIDENCE_DEPTH)
            corpus = {chunk["chunk_id"]: chunk for chunk in store.chunks}
            answer = structured_answer(args.query, hits, corpus, embedder.evidence_similarity,
                                       generator.choose if generator else None)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Answer failed: {exc}\n")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(answer, ensure_ascii=False, indent=2) if args.json
          else render_answer(answer, steps=args.steps))


if __name__ == "__main__":
    main()
