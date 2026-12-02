"""Regenerate local page records, chunk records and ingestion quality reports."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import pymupdf

from .chunking import MODEL_LIMIT, TOKENIZER_SHA256, ChunkSettings, load_tokenizer, page_chunks
from .pdf_extraction import BOOKS, extract_page


def read_supplements(path: Path | None) -> dict:
    supplements = defaultdict(list)
    if path is None:
        return supplements
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"Supplement line {number} must be a JSON object")
        bbox = item.get("bbox")
        if (item.get("book_id") not in {book.book_id for book in BOOKS}
                or type(item.get("pdf_page")) is not int or item["pdf_page"] < 1
                or any(not isinstance(item.get(key), str) or not item[key].strip()
                       for key in ("text", "verified_by"))
                or not isinstance(bbox, list) or len(bbox) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in bbox)):
            raise ValueError(f"Invalid verified supplement at line {number}")
        supplements[item["book_id"], item["pdf_page"]].append(item)
    return supplements


def page_records(source: Path, supplements):
    for book in BOOKS:
        with pymupdf.open(source / book.source_filename) as document:
            if not document.is_pdf or document.needs_pass or not document.page_count:
                raise ValueError(f"Expected a readable, nonempty PDF: {book.source_filename}")
            invalid = [page for book_id, page in supplements
                       if book_id == book.book_id and page > document.page_count]
            if invalid:
                raise ValueError(f"Supplement pages outside {book.source_filename}: {invalid}")
            heading = None
            for pdf_page in document:
                record, heading = extract_page(
                    pdf_page, book, heading, supplements.get((book.book_id, pdf_page.number + 1), [])
                )
                yield record


def token_stats(lengths: list[int]) -> dict:
    if not lengths:
        return dict.fromkeys(("min", "max", "mean", "median"))
    return {"min": min(lengths), "max": max(lengths),
            "mean": round(mean(lengths), 2), "median": median(lengths)}


def write_jsonl(handle, record: dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(source: Path, processed: Path, artifacts: Path, tokenizer_path: Path,
        settings: ChunkSettings, supplement_path: Path | None = None) -> dict:
    start = perf_counter()
    tokenizer = load_tokenizer(tokenizer_path)
    supplements = read_supplements(supplement_path)
    processed.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    lengths = defaultdict(list)
    flags = defaultdict(Counter)
    chunk_ids = set()
    validation = dict.fromkeys(("duplicate_chunk_ids", "missing_metadata",
                                "oversized_chunks", "empty_chunks"), 0)
    source_hashes = {}
    for book in BOOKS:
        with (source / book.source_filename).open("rb") as handle:
            source_hashes[book.book_id] = hashlib.file_digest(handle, "sha256").hexdigest()
    with TemporaryDirectory(dir=processed) as data_dir, TemporaryDirectory(dir=artifacts) as report_dir:
        data_tmp, report_tmp = Path(data_dir), Path(report_dir)
        with ((data_tmp / "pages.jsonl").open("w", encoding="utf-8", newline="\n") as pages,
              (data_tmp / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as chunks,
              (report_tmp / "quality_issues.csv").open("w", encoding="utf-8", newline="") as issues):
            writer = csv.writer(issues)
            writer.writerow(["book_id", "source_filename", "pdf_page", "flag"])
            for page in page_records(source, supplements):
                book_id = page["book_id"]
                stats = counts[book_id]
                stats["pages"] += 1
                write_jsonl(pages, page)
                page_flags = page["quality_flags"]
                for flag in page_flags:
                    writer.writerow([book_id, page["source_filename"], page["pdf_page"], flag])
                flags[book_id].update(page_flags)
                stats["sparse_pages"] += "sparse_native_text" in page_flags
                stats["problematic_pages"] += bool(set(page_flags) - {"overlapping_duplicate_removed"})
                found = False
                for chunk in page_chunks(page, tokenizer, settings):
                    found = True
                    write_jsonl(chunks, chunk)
                    lengths[book_id].append(chunk["token_count"])
                    validation["duplicate_chunk_ids"] += chunk["chunk_id"] in chunk_ids
                    chunk_ids.add(chunk["chunk_id"])
                    validation["oversized_chunks"] += chunk["token_count"] > MODEL_LIMIT
                    validation["empty_chunks"] += not chunk["text"].strip()
                    validation["missing_metadata"] += not all((
                        chunk["book_id"], chunk["textbook_title"], chunk["source_filename"],
                        chunk["pdf_page"], chunk["source_blocks"], chunk["extraction_method"],
                    ))
                stats["pages_with_chunks"] += found
        summary = {
            "books": {
                book.book_id: {**counts[book.book_id], "chunks": len(lengths[book.book_id]),
                               "source_sha256": source_hashes[book.book_id],
                               "tokens": token_stats(lengths[book.book_id]),
                               "quality_flags": dict(sorted(flags[book.book_id].items()))}
                for book in BOOKS
            },
            "total": {**sum(counts.values(), Counter()),
                      "chunks": sum(map(len, lengths.values())),
                      "tokens": token_stats([n for group in lengths.values() for n in group])},
            "validation": validation,
            "settings": {"target_tokens": settings.target, "overlap_tokens": settings.overlap,
                         "model_limit": MODEL_LIMIT, "tokenizer_sha256": TOKENIZER_SHA256,
                         "pymupdf_version": pymupdf.VersionBind},
            "elapsed_seconds": round(perf_counter() - start, 3),
        }
        (report_tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                  encoding="utf-8")
        if any(validation.values()):
            raise ValueError(f"Dataset validation failed: {validation}")
        for name in ("pages.jsonl", "chunks.jsonl"):
            (data_tmp / name).replace(processed / name)
        for name in ("summary.json", "quality_issues.csv"):
            (report_tmp / name).replace(artifacts / name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/ingestion"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/ingestion/bge-tokenizer.json"))
    parser.add_argument("--supplements", type=Path)
    parser.add_argument("--target", type=int, default=375)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()
    try:
        result = run(args.source, args.processed, args.artifacts, args.tokenizer,
                     ChunkSettings(args.target, args.overlap), args.supplements)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
