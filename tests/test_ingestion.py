"""Unit and corpus validation for Milestone 2."""

import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from circuitscholar.chunking import MODEL_LIMIT, ChunkSettings, count_tokens, load_tokenizer, page_chunks
from circuitscholar.ingest import read_supplements, run
from circuitscholar.pdf_extraction import BOOKS, clean_space, extract_page

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
ARTIFACTS = ROOT / "artifacts/ingestion"
TOKENIZER = ARTIFACTS / "bge-tokenizer.json"


def records(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


class ExtractionTests(unittest.TestCase):
    def test_symbols_and_units(self):
        text = "η   =  3.3 kΩ\n×  2.0 µA  ± 0.1 µA; ΔV − V ≥ 0.7 V"
        self.assertEqual(clean_space(text), "η = 3.3 kΩ × 2.0 µA ± 0.1 µA; ΔV − V ≥ 0.7 V")

    def test_sparse_and_blank_pages(self):
        with pymupdf.open() as document:
            sparse = document.new_page()
            sparse.insert_text((72, 72), "1 kHz")
            page, _ = extract_page(sparse, BOOKS[0], None, [])
            self.assertIn("sparse_native_text", page["quality_flags"])
            self.assertEqual(page["cleaned_text"], "1 kHz")
            chunks = list(page_chunks(page, load_tokenizer(TOKENIZER), ChunkSettings()))
            self.assertEqual([chunk["text"] for chunk in chunks], ["1 kHz"])
            blank, _ = extract_page(document.new_page(), BOOKS[0], None, [])
            self.assertEqual(blank["pdf_page"], 2)
            self.assertIn("no_chunkable_text", blank["quality_flags"])
            self.assertIn("empty_native_text", blank["quality_flags"])

    def test_verified_supplement_keeps_pdf_provenance(self):
        with TemporaryDirectory() as path, pymupdf.open() as document:
            file = Path(path) / "supplement.jsonl"
            item = dict(book_id=BOOKS[1].book_id, pdf_page=1, bbox=[40, 50, 140, 150],
                        verified_by="Synthetic test", text="Thermal resistance | 1.52 °C/W")
            file.write_text(json.dumps(item), encoding="utf-8")
            page, _ = extract_page(document.new_page(), BOOKS[1], None,
                                   read_supplements(file)[BOOKS[1].book_id, 1])
            chunk, = page_chunks(page, load_tokenizer(TOKENIZER), ChunkSettings())
            self.assertEqual(chunk["extraction_method"], "verified_transcription")
            self.assertEqual(chunk["pdf_page"], 1)
            self.assertEqual(chunk["source_blocks"][0]["bbox"], item["bbox"])
            self.assertEqual(page["blocks"][0]["verified_by"], item["verified_by"])
            self.assertNotIn(item["text"], page["original_text"])
            item["bbox"] = [40, 50, 2000, 150]
            with self.assertRaises(ValueError):
                extract_page(document[0], BOOKS[1], None, [item])

    def test_hard_limit_and_overlap_on_long_prose(self):
        tokenizer = load_tokenizer(TOKENIZER)
        book = BOOKS[0]
        block = dict(block_id="b0", bbox=[1, 1, 100, 100], text=("signal " * 1200).strip(),
                     kind="text", method="pymupdf_coordinates", quality_flags=[],
                     section_heading=None)
        page = dict(book_id=book.book_id, textbook_title=book.textbook_title,
                    source_filename=book.source_filename, pdf_page=1, quality_flags=[],
                    blocks=[block])
        chunks = list(page_chunks(page, tokenizer, ChunkSettings(375, 60)))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(2 < chunk["token_count"] <= MODEL_LIMIT for chunk in chunks))
        self.assertTrue(all(chunk["source_blocks"][0]["block_id"] == "b0" for chunk in chunks))
        overlap = chunks[1]["text"].split("\n\n")[0]
        self.assertEqual(count_tokens(tokenizer, overlap, special=False), 60)
        self.assertTrue(chunks[0]["text"].endswith(overlap))


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = records(PROCESSED / "pages.jsonl")
        cls.chunks = records(PROCESSED / "chunks.jsonl")
        cls.by_page = {(p["book_id"], p["pdf_page"]): p for p in cls.pages}
        cls.tokenizer = load_tokenizer(TOKENIZER)

    def test_physical_pages_and_textbook_metadata(self):
        expected_counts = (374, 485)
        for book, count in zip(BOOKS, expected_counts):
            pages = [p for p in self.pages if p["book_id"] == book.book_id]
            self.assertEqual([page["pdf_page"] for page in pages], list(range(1, count + 1)))
            self.assertTrue(all(p["source_filename"] == book.source_filename
                                and p["textbook_title"] == book.textbook_title for p in pages))

    def test_chunk_ids_nonempty_and_exact_token_limit(self):
        self.assertEqual(len({c["chunk_id"] for c in self.chunks}), len(self.chunks))
        for chunk in self.chunks:
            with self.subTest(chunk_id=chunk["chunk_id"]):
                self.assertTrue(chunk["text"].strip())
                encoded = self.tokenizer.encode(chunk["text"])
                self.assertEqual(encoded.tokens[0], "[CLS]")
                self.assertEqual(encoded.tokens[-1], "[SEP]")
                self.assertEqual(len(encoded.ids), chunk["token_count"])
                self.assertLessEqual(chunk["token_count"], MODEL_LIMIT)

    def test_page_boundary_and_block_references(self):
        covered = set()
        for chunk in self.chunks:
            key = chunk["book_id"], chunk["pdf_page"]
            covered.add(key)
            page = self.by_page[key]
            self.assertEqual(chunk["textbook_title"], page["textbook_title"])
            self.assertEqual(chunk["source_filename"], page["source_filename"])
            self.assertTrue(chunk["source_blocks"])
            blocks = {block["block_id"]: block for block in page["blocks"]}
            references = []
            for reference in chunk["source_blocks"]:
                block = blocks[reference["block_id"]]
                self.assertEqual(reference["bbox"], block["bbox"])
                references.append(block["text"])
            for segment in chunk["text"].split("\n\n"):
                self.assertTrue(any(segment in text for text in references))
        self.assertEqual(covered, {key for key, page in self.by_page.items() if page["cleaned_text"]})

    def test_citations_map_back_to_original_pdfs(self):
        for book, page_numbers in zip(BOOKS, ((10, 18, 41), (15, 44, 218))):
            with pymupdf.open(SOURCE / book.source_filename) as document:
                for number in page_numbers:
                    record = self.by_page[book.book_id, number]
                    self.assertEqual(record["original_text"], document[number - 1].get_text(sort=True))
                    self.assertEqual(record["page_bbox"], list(document[number - 1].rect))
        native = self.by_page[BOOKS[0].book_id, 18]["native_tables"][0]
        self.assertEqual(len(native["rows"]), 11)
        self.assertTrue(all(len(row) == 3 for row in native["rows"]))
        self.assertIn("°C", str(native["rows"]))
        self.assertIn("image_table_untranscribed", self.by_page[BOOKS[1].book_id, 218]["quality_flags"])
        for book, number in ((BOOKS[0], 41), (BOOKS[1], 44)):
            self.assertIn("equation_review", self.by_page[book.book_id, number]["quality_flags"])

    def test_full_corpus_reproducibility(self):
        def digest(path):
            with path.open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()

        with TemporaryDirectory() as folder:
            path = Path(folder)
            run(SOURCE, path / "data", path / "artifacts", TOKENIZER, ChunkSettings())
            for name in ("pages.jsonl", "chunks.jsonl"):
                self.assertEqual(digest(PROCESSED / name), digest(path / "data" / name))
            self.assertEqual(digest(ARTIFACTS / "quality_issues.csv"),
                             digest(path / "artifacts/quality_issues.csv"))


if __name__ == "__main__":
    unittest.main()
