"""Run the frozen answer benchmark and record timing and citation provenance."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import pymupdf

from .answer import answer_arguments, load_retriever
from .evaluate import load_benchmark
from .generation import (
    MAX_PROMPT_TOKENS, MODEL_FILES, MODEL_ID, REVISION, LocalGenerator, download_generator,
)
from .grounding import PASSAGES, Excerpt, answer_question, validate_excerpt
from .process_memory import memory_bytes
from .vector_store import file_sha256


def verify_answer(answer: dict, hits: list[dict], page_counts: dict[str, int]) -> bool:
    citation = answer["citation"]
    if citation is None:
        return answer["status"] == "insufficient_evidence"
    try:
        original = validate_excerpt(
            Excerpt(citation["chunk_id"], citation["start"], citation["end"], answer["text"]),
            {hit["chunk_id"]: hit for hit in hits},
        )
        return citation == original and citation["pdf_page"] <= page_counts[citation["source_filename"]]
    except (KeyError, TypeError, ValueError):
        return False


def read_unsupported(path: Path) -> tuple[list[dict], str]:
    text = path.read_text(encoding="utf-8")
    questions = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(questions) != 4 or len({q["question_id"] for q in questions}) != 4 or any(
        q["question_type"] != "unsupported" for q in questions
    ):
        raise ValueError("Expected four distinct unsupported prompts")
    return questions, hashlib.sha256(text.encode("utf-8")).hexdigest()


def distribution(values):
    return {"mean": mean(values), "median": median(values), "max": max(values)}


def run(args):
    download = download_generator(args.generator_dir) if args.download_generator else None
    supported, fingerprint = load_benchmark(args.benchmark, args.freeze)
    unsupported, unsupported_hash = read_unsupported(args.unsupported)
    questions = supported + unsupported
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Supported and unsupported question IDs overlap")

    memory = {"before_models": memory_bytes()}
    start = perf_counter()
    retriever, store = load_retriever(args)
    retrieval_load_seconds = perf_counter() - start
    memory["retrieval_loaded"] = memory_bytes()
    start = perf_counter()
    generator = LocalGenerator(args.generator_dir, args.threads)
    generator_load_seconds = perf_counter() - start
    memory["generator_loaded"] = memory_bytes()

    page_counts = {}
    for filename in sorted({chunk["source_filename"] for chunk in store.chunks}):
        with pymupdf.open(args.source / filename) as pdf:
            page_counts[filename] = pdf.page_count

    warm = "How is electrical resistance defined?"
    answer_question(warm, retriever.search(warm, PASSAGES), generator.choose)
    rows = []
    for q in questions:
        start = perf_counter()
        hits = retriever.search(q["question"], PASSAGES)
        retrieved = perf_counter()
        answer = answer_question(q["question"], hits, generator.choose)
        elapsed = perf_counter()
        citation = answer["citation"]
        target = q["question_type"] != "unsupported"
        frozen_match = (citation["book_id"] == q["book_id"]
                        and citation["pdf_page"] in q["supporting_pdf_pages"]) if target and citation else None
        rows.append({
            "question_id": q["question_id"], "question_type": q["question_type"],
            "answer": answer, "citation_provenance_valid": verify_answer(answer, hits, page_counts),
            "cites_frozen_page": frozen_match,
            "retrieved": [{key: hit[key] for key in ("chunk_id", "book_id", "pdf_page")}
                          for hit in hits],
            "retrieval_ms": (retrieved - start) * 1000,
            "generation_ms": (elapsed - retrieved) * 1000,
            "end_to_end_ms": (elapsed - start) * 1000,
        })
        print(f"{q['question_id']}: {answer['status']}", flush=True)

    memory["after_benchmark"] = memory_bytes()
    cited = [row for row in rows if row["answer"]["citation"]]
    cited_supported = [row for row in cited if row["question_type"] != "unsupported"]
    summary = {
        "supported_questions": len(supported), "unsupported_questions": len(unsupported),
        "benchmark_sha256": fingerprint, "unsupported_sha256": unsupported_hash,
        "dataset_sha256": store.manifest["dataset_sha256"],
        "model": {
            "id": MODEL_ID, "revision": REVISION, "dtype": "float32", "device": "cpu",
            "stored_bytes": sum((args.generator_dir / name).stat().st_size for name in MODEL_FILES),
            "weights_bytes": (args.generator_dir / "model.safetensors").stat().st_size,
            "weights_sha256": file_sha256(args.generator_dir / "model.safetensors"),
            "load_seconds": generator_load_seconds, "download_seconds": download,
        },
        "retrieval": {"method": "reranked_hybrid" if args.rerank else "hybrid",
                      "load_seconds": retrieval_load_seconds, "top_k": PASSAGES},
        "cpu_threads": args.threads, "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "memory_bytes": memory,
        "latency_ms": {key: distribution([row[key] for row in rows])
                       for key in ("retrieval_ms", "generation_ms", "end_to_end_ms")},
        "supported_statuses": dict(Counter(row["answer"]["status"] for row in rows[:len(supported)])),
        "citations_emitted": len(cited),
        "valid_citation_provenance": sum(row["citation_provenance_valid"] for row in cited),
        "cited_supported_answers": len(cited_supported),
        "frozen_page_matches": sum(row["cites_frozen_page"] is True for row in cited_supported),
        "unsupported_abstentions": sum(row["answer"]["status"] == "insufficient_evidence"
                                       for row in rows[len(supported):]),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "answer_results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "answer_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    answer_arguments(parser)
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--freeze", type=Path, default=Path("evaluation/questions.sha256"))
    parser.add_argument("--unsupported", type=Path, default=Path("evaluation/unsupported_questions.jsonl"))
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--download-generator", action="store_true")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Answer evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
