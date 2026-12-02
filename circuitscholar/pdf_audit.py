"""Measure native PDF extraction and save local evidence for visual review."""

import argparse
import json
from pathlib import Path
from statistics import median

import pymupdf


def parse_sample(value: str) -> tuple[str, int]:
    filename, separator, number = value.rpartition(":")
    if not separator or not filename or not number.isdecimal() or int(number) < 1:
        raise argparse.ArgumentTypeError("Expected FILENAME:1-based-page")
    return filename.casefold(), int(number)


def audit_book(path: Path, samples: set[int], output: Path) -> dict:
    counts = {}
    reviews = []
    with pymupdf.open(path) as document:
        if not document.is_pdf or document.needs_pass or not document.page_count:
            raise ValueError(f"Expected a readable, nonempty PDF: {path}")
        if samples and max(samples) > document.page_count:
            raise ValueError(f"Sample page exceeds {document.page_count} pages: {path}")
        for number, page in enumerate(document, start=1):
            extraction = page.get_text("text", sort=True)
            counts[number] = len(extraction.strip())
            if number in samples:
                prefix = f"{path.stem}-p{number}"
                (output / f"{prefix}.txt").write_text(extraction, encoding="utf-8")
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(
                    output / f"{prefix}.png"
                )
                reviews.append({"pdf_page": number, "characters": counts[number]})
    return {
        "file": path.name,
        "pages": len(counts),
        "nonempty_pages": sum(count > 0 for count in counts.values()),
        "empty_pages": [number for number, count in counts.items() if count == 0],
        "sparse_pages": [number for number, count in counts.items() if 0 < count < 100],
        "median_characters": median(counts.values()),
        "samples": reviews,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--sample", action="append", type=parse_sample, default=[])
    parser.add_argument("--output", type=Path, default=Path("artifacts/pdf-audit"))
    args = parser.parse_args()
    names = {path.name.casefold() for path in args.pdfs}
    if len(names) != len(args.pdfs):
        parser.error("Input PDF filenames must be distinct")
    if any(name not in names for name, _ in args.sample):
        parser.error("Each sample must refer to a supplied PDF filename")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        report = {
            "pymupdf_version": pymupdf.VersionBind,
            "sparse_threshold_characters": 100,
            "books": [
                audit_book(
                    path,
                    {page for name, page in args.sample if name == path.name.casefold()},
                    args.output,
                )
                for path in args.pdfs
            ],
        }
        result = json.dumps(report, indent=2)
        (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"PDF audit failed: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
