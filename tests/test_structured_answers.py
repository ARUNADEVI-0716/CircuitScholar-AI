"""Test safe numerical binding and exact multi-source extraction."""

import unittest
from unittest.mock import Mock

from circuitscholar.compare_answers import verify_structured
from circuitscholar.numerical import FORMULAS, formula_citation, parse_quantities, solve
from circuitscholar.pdf_extraction import BOOKS
from circuitscholar.structured_answers import candidate_spans, structured_answer
from circuitscholar.vector_store import DEFAULT_CHUNKS, load_chunks


def calculate(query):
    return solve(query, parse_quantities(query))


def hit(key, text, page, book=BOOKS[0]):
    return {
        "chunk_id": key, "text": text, "book_id": book.book_id, "textbook_title": book.textbook_title,
        "source_filename": book.source_filename, "section_heading": "Evidence", "pdf_page": page,
        "quality_flags": [], "source_blocks": [{"block_id": "b0", "bbox": [1, 2, 3, 4]}],
    }


class NumericalTests(unittest.TestCase):
    def test_exact_conversions_preserve_metric_prefix_case(self):
        q = parse_quantities("2.2 MΩ, 3 mΩ, 2.5 microamps, 4.2e-3 A and 12 volts.")
        self.assertEqual([(str(x.value), x.unit) for x in q], [
            ("2200000", "Ω"), ("3/1000", "Ω"), ("1/400000", "A"), ("21/5000", "A"), ("12", "V"),
        ])

    def test_formula_selection_and_exact_substitution(self):
        cases = (
            ("Find the current through a 2 kΩ resistor supplied by 9 V.", "ohm", "9/2000", "A"),
            ("What power does 80 mA at 5 V consume?", "power", "2/5", "W"),
            ("A motor delivers 45 W output and draws 60 W input. What is its efficiency?",
             "efficiency", "75", "%"),
            ("A 9 V supply feeds 1 kΩ and 2 kΩ resistors in series. What voltage is across the 2 kΩ resistor?",
             "divider", "6", "V"),
            ("A 12 V battery drives three identical forward-biased diodes in series with 3 kΩ total resistance. "
             "Use 0.6 V per diode. Find the current.", "diode_loop", "17/5000", "A"),
            ("Find the equivalent resistance of 8 Ω and 12 Ω resistors in parallel.",
             "parallel", "24/5", "Ω"),
            ("Find the total resistance of 20 Ω and 0.3 kΩ resistors in series.", "series", "320", "Ω"),
            ("Find energy in a capacitor of 10 µF with 5 V across it.", "capacitor_energy", "1/8000", "J"),
            ("A power-rating calculation needs a voltage first. What voltage is across a 2 kΩ "
             "resistor carrying 3 mA?", "ohm", "6", "V"),
        )
        for query, formula, exact, unit in cases:
            with self.subTest(query=query):
                result = calculate(query)
                self.assertEqual((result["formula_id"], result["exact_value"], result["unit"]),
                                 (formula, exact, unit))
                self.assertTrue(result["inputs"])
                self.assertTrue(result["substitution"])

    def test_ambiguous_values_and_outside_measurements_abstain(self):
        for query in (
            "Find efficiency with 20 W and 10 W.",
            "Find current at 15 V and 0 Ω.",
            "Find the equivalent resistance of 4 Ω in series and 8 Ω in parallel.",
            "What is the measured current in my circuit right now?",
            "A circuit has two diodes at 0.4 V and 6 V. Find current.",
            "Find current through a reverse-biased diode at 8 V and 15 kΩ.",
            "What current flows with 1 / 2 V across 2 Ω?",
            "Find the current at 3 V across 2 Ω and calculate the power.",
            "Calculate __import__('os').system('bad') for a 3 V value.",
        ):
            with self.subTest(query=query):
                self.assertIsNone(calculate(query))

    def test_catalog_citations_match_original_chunks(self):
        chunks, _ = load_chunks(DEFAULT_CHUNKS)
        corpus = {chunk["chunk_id"]: chunk for chunk in chunks}
        for formula_id in FORMULAS:
            source = formula_citation({"formula_id": formula_id}, corpus)
            loc = source["citation"]
            chunk = corpus[loc["chunk_id"]]
            self.assertEqual(source["text"], chunk["text"][loc["start"]:loc["end"]])
            self.assertEqual(loc["pdf_page"], chunk["pdf_page"])


class EvidenceTests(unittest.TestCase):
    def test_combines_relevant_sources_with_distinct_citations(self):
        a = hit("a", "A thermistor senses temperature through a change in resistance.", 18)
        b = hit("b", "A photodiode responds to incoming light by producing current.", 51, BOOKS[1])
        sources = [a, b]
        corpus = {x["chunk_id"]: x for x in sources}
        result = structured_answer("Compare thermistor temperature sensing and photodiode light sensing.",
                                   sources, corpus, lambda _q, options: [0.8] * len(options))
        self.assertEqual([row["citation"]["chunk_id"] for row in result["evidence"]], ["a", "b"])
        self.assertEqual(verify_structured(result, sources, corpus, {
            a["source_filename"]: 374, b["source_filename"]: 485,
        }), [True, True])

    def test_formula_extraction_keeps_adjacent_denominator_and_exact_symbols(self):
        source = hit("a", "Voltage division gives the following ratio.\n\nVₓ = E × Rₓ\n\nR_total\n\n"
                          "The denominator is the total series resistance.", 18)
        windows = candidate_spans("What voltage division formula uses total resistance?", [source])
        self.assertTrue(any("Vₓ = E × Rₓ\n\nR_total" in option.excerpt.text for option in windows))
        for option in windows:
            s = option.excerpt
            self.assertEqual(source["text"][s.start:s.end], s.text)

    def test_exact_symbol_qualification_and_optional_bundle_verifier(self):
        source = hit("a", "The notation uses R for DC resistance and r for AC equivalent resistance.", 18)
        choose = Mock(return_value="N")
        query = "In resistance notation, what do uppercase R and lowercase r denote?"
        sim = lambda _q, options: [0.9] * len(options)
        response = structured_answer(query, [source], {"a": source}, sim, choose)
        self.assertEqual(response["reason"], "bundle_verification_abstained")
        choose.assert_called_once()
        upper_only = {**source, "text": "The notation uses R for DC resistance. R is uppercase."}
        self.assertEqual(structured_answer(query, [upper_only], {"a": upper_only}, sim)["status"],
                         "insufficient_evidence")

    def test_calculation_citations_do_not_execute_or_depend_on_model(self):
        scorer = Mock()
        query = "Find the current through a 2 kΩ resistor with 9 V across it."
        result = structured_answer(query, [], {}, scorer)
        self.assertEqual(result["reason"], "formula_provenance_unavailable")
        scorer.assert_not_called()
