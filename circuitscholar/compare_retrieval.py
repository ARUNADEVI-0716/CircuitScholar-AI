"""Compare vector-only, BM25-only, and RRF using the frozen benchmark."""

import argparse
import csv
import json
from pathlib import Path

from .bm25 import B, K1, BM25Index
from .embeddings import BGEEmbedder
from .evaluate import evaluate_retriever, load_benchmark
from .hybrid import CANDIDATE_DEPTH, RRF_K, HybridRetriever
from .search import retrieve, search_arguments
from .vector_store import load_index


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
        present = {(chunk["book_id"], chunk["pdf_page"]) for chunk in store.chunks}
        if any((q["book_id"], page) not in present
               for q in questions for page in q["supporting_pdf_pages"]):
            raise ValueError("A frozen supporting page has no indexed chunks")
        embedder = BGEEmbedder(args.model_dir, args.threads)
        keyword = BM25Index(store.chunks)

        def vector(query, top_k):
            return retrieve(store, embedder.query, query, top_k)

        hybrid = HybridRetriever(vector, keyword.search)
        methods = {"vector": vector, "bm25": keyword.search, "hybrid": hybrid.search}
        summary = {
            "question_count": len(questions), "benchmark_sha256": fingerprint,
            "dataset_sha256": store.manifest["dataset_sha256"],
            "settings": {"cpu_threads": args.threads, "bm25_k1": K1, "bm25_b": B,
                         "candidate_depth_per_method": CANDIDATE_DEPTH, "rrf_k": RRF_K},
            "timing": "Warm end-to-end retrieval per method, excluding initialization",
            "methods": {},
        }
        all_rows = []
        for method, search in methods.items():
            rows, summary["methods"][method] = evaluate_retriever(questions, search)
            all_rows.extend({"method": method, **row} for row in rows)

        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "retrieval_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            for row in all_rows:
                writer.writerow({**row, "expected_pages": json.dumps(row["expected_pages"]),
                                 "retrieved": json.dumps(row["retrieved"])})
        (args.output / "retrieval_comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Retrieval comparison failed: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
