"""Protect direct evidence selection and case-sensitive glossary citations."""

import unittest

from circuitscholar.compare_answers import verify_structured
from circuitscholar.pdf_extraction import BOOKS
from circuitscholar.structured_answers import structured_answer


def chunk(key, body, page=20):
    book = BOOKS[0]
    return {"chunk_id": key, "text": body, "book_id": book.book_id,
            "textbook_title": book.textbook_title, "source_filename": book.source_filename,
            "pdf_page": page, "section_heading": "Reference", "quality_flags": [], "source_blocks": []}


def answer(query, hits, corpus=None):
    return structured_answer(query, hits, corpus or {c["chunk_id"]: c for c in hits},
                             lambda _, options: [0.8] * len(options))


class FocusedSelectionTests(unittest.TestCase):
    def test_direct_question_excludes_review_prompts_and_supplements(self):
        hits = [
            chunk("prompt", "What is the relationship between period and frequency?"),
            chunk("answer", "Frequency is the reciprocal of the period.", 21),
            chunk("other", "The relationship between amplitude and energy depends on frequency.", 22),
        ]
        result = answer("What is the relationship between period and frequency?", hits)
        self.assertEqual([e["citation"]["chunk_id"] for e in result["evidence"]], ["answer"])

    def test_multiword_table_row_binds_unit_to_correct_quantity(self):
        hits = [chunk("table", "Quantity | Unit | Note\nMagnetic Flux | weber (Wb) | NA\n"
                              "Flux Density | tesla (T) | NA")]
        result = answer("What SI unit and symbol are used for magnetic flux?", hits)
        self.assertEqual(result["text"], "Magnetic Flux | weber (Wb) | NA")

    def test_same_page_glossary_preserves_case_and_validates_each_offset(self):
        primary = chunk("retrieved", "The voltage notation distinguishes AC and DC.")
        glossary = chunk("adjacent", "V\nVoltage, DC\nv\nVoltage, AC\nI\nCurrent, DC")
        corpus = {c["chunk_id"]: c for c in (primary, glossary)}
        result = answer("What do uppercase V and lowercase v denote?", [primary], corpus)
        self.assertEqual([e["text"] for e in result["evidence"]], ["V\nVoltage, DC", "v\nVoltage, AC"])
        self.assertEqual(verify_structured(result, [primary], corpus,
                                         {primary["source_filename"]: 374}), [True, True])
        outside = {**glossary, "pdf_page": 21}
        self.assertEqual(answer("What do uppercase V and lowercase v denote?", [primary],
                                {"retrieved": primary, "adjacent": outside})["status"],
                         "insufficient_evidence")
