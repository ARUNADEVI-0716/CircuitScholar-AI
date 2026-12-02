"""Score the frozen supporting-page benchmark with vector-only retrieval."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .embeddings import BGEEmbedder
from .pdf_extraction import BOOKS
from .search import retrieve, search_arguments
from .vector_store import load_index

TYPES = {"direct", "paraphrased", "terminology_component", "numerical", "comparison_explanation"}


def load_benchmark(path: Path, freeze: Path) -> tuple[list[dict], str]:
    text = path.read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if freeze.read_text(encoding="ascii").strip() != fingerprint:
        raise ValueError("Benchmark differs from the frozen SHA-256")
    questions = [json.loads(line) for line in text.splitlines() if line.strip()]
    books = {book.book_id: book.textbook_title for book in BOOKS}
    ids = [q["question_id"] for q in questions]
    if len(ids) != 15 or len(set(ids)) != 15:
        raise ValueError("Expected 15 unique benchmark question IDs")
    for question in questions:
        pages = question.get("supporting_pdf_pages")
        if (question.get("question_type") not in TYPES
                or question.get("book_id") not in books
                or books[question["book_id"]] != question.get("textbook_title")
                or not isinstance(pages, list) or not pages
                or any(type(p) is not int or p < 1 for p in pages)
                or any(not isinstance(question.get(k), str) or not question[k].strip()
                       for k in ("question", "expected_concept_or_formula", "verification_notes"))):
            raise ValueError(f"Invalid benchmark question {question['question_id']}")
    return questions, fingerprint


def first_relevant_rank(question: dict, hits: list[dict], limit: int | None = 5) -> int | None:
    return next((rank for rank, hit in enumerate(hits[:limit], 1)
                 if hit["book_id"] == question["book_id"]
                 and hit["pdf_page"] in question["supporting_pdf_pages"]), None)


def metrics(ranks: list[int | None], latencies_ms: list[float]) -> dict:
    n = len(ranks)
    if not n or len(latencies_ms) != n:
        raise ValueError("Metrics require equal nonempty rank and latency arrays")
    hits = {k: sum(r is not None and r <= k for r in ranks) for k in (1, 3, 5)}
    return {
        **{f"top_{k}_hits": count for k, count in hits.items()},
        **{f"top_{k}_hit_rate": count / n for k, count in hits.items()},
        "mrr_at_5": sum(1 / r for r in ranks if r is not None and 1 <= r <= 5) / n,
        "mean_query_latency_ms": mean(latencies_ms), "median_query_latency_ms": median(latencies_ms),
    }


def evaluate(questions: list[dict], store, embed_query) -> tuple[list[dict], dict]:
    return evaluate_retriever(questions, lambda query, k: retrieve(store, embed_query, query, k))


def evaluate_retriever(questions: list[dict], search) -> tuple[list[dict], dict]:
    # Warm the CPU model and FAISS before collecting per-question timings.
    search("What is electrical resistance?", 5)
    rows = []
    first_ranks = []
    latencies = []
    for q in questions:
        start = perf_counter()
        hits = search(q["question"], 5)
        elapsed = (perf_counter() - start) * 1000
        first = first_relevant_rank(q, hits)
        first_ranks.append(first)
        latencies.append(elapsed)
        rows.append({
            "question_id": q["question_id"], "question_type": q["question_type"],
            "expected_book_id": q["book_id"], "expected_pages": q["supporting_pdf_pages"],
            "top_5_hit": first is not None, "first_relevant_rank": first,
            "latency_ms": round(elapsed, 3),
            "retrieved": [{"rank": rank, "chunk_id": h["chunk_id"], "book_id": h["book_id"],
                           "pdf_page": h["pdf_page"], "score": h["score"]}
                          for rank, h in enumerate(hits, 1)],
        })
    return rows, metrics(first_ranks, latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    search_arguments(parser)
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--freeze", type=Path, default=Path("evaluation/questions.sha256"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    args = parser.parse_args()
    try:
        questions, fingerprint = load_benchmark(args.benchmark, args.freeze)
        store = load_index(args.index, args.chunks)
        present = {(c["book_id"], c["pdf_page"]) for c in store.chunks}
        for q in questions:
            if any((q["book_id"], page) not in present for page in q["supporting_pdf_pages"]):
                raise ValueError(f"Supporting page has no chunks for {q['question_id']}")
        embedder = BGEEmbedder(args.model_dir, args.threads)
        rows, result = evaluate(questions, store, embedder.query)
        summary = {
            "question_count": len(questions), "benchmark_sha256": fingerprint,
            "dataset_sha256": store.manifest["dataset_sha256"], "embedding": store.manifest["embedding"],
            "question_types": dict(Counter(q["question_type"] for q in questions)),
            "books": dict(Counter(q["book_id"] for q in questions)),
            "cpu_threads": args.threads, "timing": "Warm query encoding and FAISS top-five retrieval",
            **result,
        }
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "baseline_results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "expected_pages": json.dumps(row["expected_pages"]),
                                 "retrieved": json.dumps(row["retrieved"])})
        (args.output / "baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                          encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
