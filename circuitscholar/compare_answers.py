"""Measure and compare the existing and structured answer engines."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import pymupdf

from .answer import answer_arguments, load_retrieval_stack
from .evaluate import load_benchmark
from .evaluate_answers import distribution, read_unsupported, verify_answer
from .generation import LocalGenerator
from .grounding import LABELS, PASSAGES, SELECTION, answer_question, select_windows
from .numerical import FORMULAS, formula_citation
from .reranker import RERANK_LIMIT
from .process_memory import memory_bytes
from .structured_answers import EVIDENCE_DEPTH, structured_answer

# Independent arithmetic check keys. They are never passed to either answer engine.
FROZEN_NUMERICAL = {
    "Q05": {"value": "70", "unit": "%"},
    "Q06": {"value": "8", "unit": "V"},
    "Q13": {"value": "43/20000", "unit": "A"},
}


def load_independent(path: Path) -> tuple[list[dict], str]:
    data = path.read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(data.encode("utf-8")).hexdigest()
    if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != fingerprint:
        raise ValueError("Independent answer benchmark differs from its freeze")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows or len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError("Independent question IDs must be unique and nonempty")
    return rows, fingerprint


def verify_structured(answer, hits, corpus, page_counts) -> list[bool]:
    results = []
    for item in answer["evidence"]:
        source = hits
        if item.get("kind") == "verified_formula_source":
            calculation = answer.get("calculation")
            try:
                verified = formula_citation(calculation, corpus)
            except (KeyError, ValueError, TypeError):
                results.append(False)
                continue
            if verified != item:
                results.append(False)
                continue
            source = [corpus[item["citation"]["chunk_id"]]]
        elif item.get("kind") == "retrieved_page_definition":
            citation = item["citation"]
            if not any((hit["book_id"], hit["pdf_page"]) ==
                       (citation["book_id"], citation["pdf_page"]) for hit in hits):
                results.append(False)
                continue
            source = [corpus[citation["chunk_id"]]]
        results.append(verify_answer({"status": "answered", **item}, source, page_counts))
    return results


def run(args):
    challenge = getattr(args, "challenge_top_five", False)
    if challenge and (args.engine != "structured" or args.rerank):
        raise ValueError("Use --challenge-top-five with the structured engine and without --rerank.")
    frozen, frozen_hash = load_benchmark(args.benchmark, args.freeze)
    unsupported, unsupported_hash = read_unsupported(args.unsupported)
    independent, independent_hash = load_independent(args.independent)
    datasets = {"frozen": frozen + unsupported, "independent": independent}
    if args.dataset != "all":
        datasets = {args.dataset: datasets[args.dataset]}
    measurements = {"before_models": memory_bytes()}
    start = perf_counter()
    retriever, store, embedder = load_retrieval_stack(args)
    application = None
    if challenge:
        from .application import AnswerApplication, RERANKED, Resources
        from .reranker import DEFAULT_RERANKER

        config = Resources(chunks=args.chunks, index=args.index, model_dir=args.model_dir,
                           reranker_dir=args.reranker_dir or DEFAULT_RERANKER, threads=args.threads)
        application = AnswerApplication(config, retriever, store.chunks, embedder)
        _, limit = application.retriever(RERANKED)
    retrieval_load = perf_counter() - start
    measurements["retrieval_loaded"] = memory_bytes()
    corpus = {chunk["chunk_id"]: chunk for chunk in store.chunks}
    start = perf_counter()
    generator = LocalGenerator(args.generator_dir, args.threads) if args.engine != "structured" else None
    generator_load = perf_counter() - start if generator else None
    measurements["engine_loaded"] = memory_bytes()

    page_counts = {}
    for filename in sorted({chunk["source_filename"] for chunk in store.chunks}):
        with pymupdf.open(args.source / filename) as pdf:
            page_counts[filename] = pdf.page_count
    for formula_id in FORMULAS:
        formula_citation({"formula_id": formula_id}, corpus)
    if not challenge:
        limit = PASSAGES if args.engine == "qwen" else EVIDENCE_DEPTH

    def answer(query, hits, trace):
        if args.engine != "qwen":
            return structured_answer(query, hits, corpus, embedder.evidence_similarity,
                                     generator.choose if generator else None)

        def choose(system, data, labels):
            choice = generator.choose(system, data, labels)
            trace["selected_label" if system == SELECTION else "verification"] = choice
            return choice

        return answer_question(query, hits, choose)

    warm = "How is electrical resistance defined?"
    if application:
        application.answer(warm, RERANKED)
    else:
        answer(warm, retriever.search(warm, limit), {})
    rows = []
    for dataset, questions in datasets.items():
        for q in questions:
            query = q["question"]
            trace = {}
            if application:
                response, hits = application.answer_with_hits(query, RERANKED)
                retrieval_ms, total_ms = response["retrieval_ms"], response["latency_ms"]
            else:
                start = perf_counter()
                hits = retriever.search(query, limit)
                retrieved = perf_counter()
                response = answer(query, hits, trace)
                end = perf_counter()
                retrieval_ms, total_ms = (retrieved - start) * 1000, (end - start) * 1000
            if args.engine == "qwen":
                options = dict(zip(LABELS, select_windows(query, hits)))
                trace["option_chunks"] = {key: item.chunk_id for key, item in options.items()}
                selected = options.get(trace.get("selected_label"))
                if selected:
                    trace["selected_chunk_id"] = selected.chunk_id
                    trace["selected_start"] = selected.start
                    trace["selected_end"] = selected.end
                citations = [response["citation"]] if response["citation"] else []
                checks = [verify_answer(response, hits, page_counts)] if citations else []
            else:
                citations = [item["citation"] for item in response["evidence"]]
                checks = verify_structured(response, hits, corpus, page_counts)
            expected = q.get("numeric_expected", FROZEN_NUMERICAL.get(q["question_id"]))
            calculation = response.get("calculation")
            numerical_correct = (
                calculation is not None and calculation["exact_value"] == expected["value"]
                and calculation["unit"] == expected["unit"]
            ) if expected else None

            def expected_page(citation):
                return (citation["book_id"] == q.get("book_id")
                        and citation["pdf_page"] in q.get("supporting_pdf_pages", []))

            rows.append({"dataset": dataset, "id": q["question_id"], "type": q["question_type"],
                         "response": response, "citation_checks": checks,
                         "expected_page_cited": any(map(expected_page, citations)),
                         "expected_page_retrieved": any(map(expected_page, hits)),
                         "numeric_correct": numerical_correct,
                         "retrieval_ms": retrieval_ms, "answer_ms": total_ms - retrieval_ms,
                         "end_to_end_ms": total_ms, "trace": trace})
            print(f"{dataset} {q['question_id']}: {response['status']}", flush=True)

    measurements["after_run"] = memory_bytes()
    summary = {
        "engine": args.engine, "frozen_sha256": frozen_hash, "unsupported_sha256": unsupported_hash,
        "independent_sha256": independent_hash, "dataset_sha256": store.manifest["dataset_sha256"],
        "retrieval_top_k": limit, "reranker_enabled": args.rerank or challenge,
        "cpu_threads": args.threads, "retrieval_load_seconds": retrieval_load,
        "generator_load_seconds": generator_load, "memory_bytes": measurements,
        "subsets": {},
    }
    for dataset in datasets:
        selected = [row for row in rows if row["dataset"] == dataset]
        unsupported_rows = [row for row in selected if row["type"] == "unsupported"]
        supported_rows = [row for row in selected if row["type"] != "unsupported"]
        checks = [valid for row in selected for valid in row["citation_checks"]]
        numerical = [row["numeric_correct"] for row in selected if row["numeric_correct"] is not None]
        summary["subsets"][dataset] = {
            "supported_count": len(supported_rows), "unsupported_count": len(unsupported_rows),
            "supported_statuses": dict(Counter(row["response"]["status"] for row in supported_rows)),
            "unsupported_abstentions": sum(row["response"]["status"] == "insufficient_evidence"
                                           for row in unsupported_rows),
            "valid_citations": sum(checks), "citations": len(checks),
            "expected_page_cited": sum(row["expected_page_cited"] for row in supported_rows),
            "numeric_correct": sum(numerical), "numeric_count": len(numerical),
            "timing_ms": {key: distribution([row[key] for row in selected])
                          for key in ("retrieval_ms", "answer_ms", "end_to_end_ms")},
        }
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"answer_quality_{args.engine}_{args.dataset}"
    if challenge:
        summary["reranked_candidates"] = RERANK_LIMIT
        stem += "_challenge_top_five"
    with (args.output / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    rendered = json.dumps(summary, indent=2)
    (args.output / f"{stem}.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge-top-five", action="store_true",
                        help="Use the app's rerank-15, answer-from-five configuration")
    answer_arguments(parser)
    parser.add_argument("--engine", choices=("structured", "qwen", "verified"), default="structured")
    parser.add_argument("--dataset", choices=("all", "frozen", "independent"), default="all")
    parser.add_argument("--benchmark", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--freeze", type=Path, default=Path("evaluation/questions.sha256"))
    parser.add_argument("--unsupported", type=Path, default=Path("evaluation/unsupported_questions.jsonl"))
    parser.add_argument("--independent", type=Path, default=Path("evaluation/independent_answer_questions.jsonl"))
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Answer quality measurement failed: {exc}\n")


if __name__ == "__main__":
    main()
