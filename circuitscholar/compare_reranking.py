"""Compare hybrid ranking and TinyBERT reranking at fixed candidate depths."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .bm25 import BM25Index
from .embeddings import BGEEmbedder
from .evaluate import first_relevant_rank, load_benchmark, metrics
from .hybrid import CANDIDATE_DEPTH, RRF_K, HybridRetriever, reciprocal_rank_fusion
from .reranker import (
    BATCH_SIZE, DEFAULT_RERANKER, MAX_LENGTH, MODEL_FILES, MODEL_ID, RERANK_LIMIT, REVISION,
    TinyBERTReranker, download_reranker, rerank_candidates,
)
from .search import retrieve, search_arguments
from .vector_store import file_sha256, load_index

DEPTHS = (CANDIDATE_DEPTH, 2 * CANDIDATE_DEPTH, 4 * CANDIDATE_DEPTH)


def comparison_rows(questions, hybrid, score) -> list[dict]:
    warm_query = "What is electrical resistance?"
    rerank_candidates(warm_query, hybrid.search(warm_query, RERANK_LIMIT), score)
    rows = []
    for q in questions:
        query = q["question"]
        start = perf_counter()
        rankings = hybrid.rankings(query, RERANK_LIMIT)
        candidates = reciprocal_rank_fusion(rankings, RERANK_LIMIT, hybrid.rank_constant)
        retrieved = perf_counter()
        reranked = rerank_candidates(query, candidates, score)
        end = perf_counter()

        def citations(hits):
            return [{key: hit[key] for key in ("chunk_id", "book_id", "pdf_page", "score")}
                    for hit in hits]

        vector_rank, bm25_rank = [first_relevant_rank(q, hits, None) for hits in rankings]
        rows.append({
            "depth": hybrid.depth, "question_id": q["question_id"], "book_id": q["book_id"],
            "expected_pages": q["supporting_pdf_pages"],
            "vector_candidate_rank": vector_rank, "bm25_candidate_rank": bm25_rank,
            "unique_candidates": len({hit["chunk_id"] for hits in rankings for hit in hits}),
            "rrf_candidate_rank": first_relevant_rank(q, candidates, None),
            "hybrid_first_rank": first_relevant_rank(q, candidates),
            "reranked_first_rank": first_relevant_rank(q, reranked),
            "hybrid_ms": (retrieved - start) * 1000,
            "reranker_ms": (end - retrieved) * 1000,
            "reranked_ms": (end - start) * 1000,
            "hybrid_top_5": citations(candidates[:5]), "reranked_top_5": citations(reranked),
        })
    return rows


def summarize_depth(rows: list[dict]) -> dict:
    count = len(rows)
    union_hits = sum(r["vector_candidate_rank"] is not None or r["bm25_candidate_rank"] is not None
                     for r in rows)
    rrf_hits = sum(r["rrf_candidate_rank"] is not None for r in rows)
    return {
        "union_hits": union_hits, "union_recall": union_hits / count,
        "rrf_top_15_hits": rrf_hits, "rrf_top_15_recall": rrf_hits / count,
        "mean_unique_candidates": mean(r["unique_candidates"] for r in rows),
        "mean_reranker_ms": mean(r["reranker_ms"] for r in rows),
        "median_reranker_ms": median(r["reranker_ms"] for r in rows),
        **{name: metrics([r[f"{name}_first_rank"] for r in rows], [r[f"{name}_ms"] for r in rows])
           for name in ("hybrid", "reranked")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    search_arguments(parser)
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--freeze", type=Path, default=Path("evaluation/questions.sha256"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--reranker-dir", type=Path, default=DEFAULT_RERANKER)
    parser.add_argument("--download-reranker", action="store_true")
    args = parser.parse_args()
    try:
        download = download_reranker(args.reranker_dir) if args.download_reranker else None
        questions, fingerprint = load_benchmark(args.benchmark, args.freeze)
        store = load_index(args.index, args.chunks)
        present = {(c["book_id"], c["pdf_page"]) for c in store.chunks}
        if any((q["book_id"], page) not in present
               for q in questions for page in q["supporting_pdf_pages"]):
            raise ValueError("A frozen supporting page has no indexed chunks")
        embedder = BGEEmbedder(args.model_dir, args.threads)
        keyword = BM25Index(store.chunks)

        def vector(query, k):
            return retrieve(store, embedder.query, query, k)

        start = perf_counter()
        reranker = TinyBERTReranker(args.reranker_dir, args.threads)
        load_seconds = perf_counter() - start
        summary = {
            "question_count": len(questions), "benchmark_sha256": fingerprint,
            "dataset_sha256": store.manifest["dataset_sha256"],
            "settings": {"cpu_threads": args.threads, "depths": DEPTHS, "rrf_k": RRF_K,
                         "rerank_limit": RERANK_LIMIT, "max_pair_tokens": MAX_LENGTH,
                         "batch_size": BATCH_SIZE},
            "model": {"id": MODEL_ID, "revision": REVISION,
                      "bytes": sum((args.reranker_dir / file).stat().st_size for file in MODEL_FILES),
                      "weights_bytes": (args.reranker_dir / "model.safetensors").stat().st_size,
                      "weights_sha256": file_sha256(args.reranker_dir / "model.safetensors"),
                      "parameters": sum(p.numel() for p in reranker.model.parameters()),
                      "local_load_seconds": load_seconds, "download_seconds": download,
                      "tokenizer_lowercases": reranker.tokenizer.do_lower_case},
            "timing": "Warm paired measurements. Reranked latency includes hybrid and scoring.",
            "depths": {},
        }
        rows = []
        for depth in DEPTHS:
            batch = comparison_rows(questions, HybridRetriever(vector, keyword.search, depth),
                                    reranker.score)
            summary["depths"][str(depth)] = summarize_depth(batch)
            rows.extend(batch)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "reranking_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                                 for key, value in row.items()})
        rendered = json.dumps(summary, indent=2)
        (args.output / "reranking_summary.json").write_text(rendered + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Reranking comparison failed: {exc}\n")
    print(rendered)


if __name__ == "__main__":
    main()
