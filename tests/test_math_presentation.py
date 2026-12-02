"""Check mathematical presentation without modifying calculations or source evidence."""

import unittest

from circuitscholar.answer import render_answer
from circuitscholar.compare_answers import FROZEN_NUMERICAL, load_independent
from circuitscholar.evaluate import load_benchmark
from circuitscholar.math_presentation import format_solution
from circuitscholar.numerical import FORMULAS, parse_quantities, solve
from circuitscholar.structured_answers import structured_answer
from circuitscholar.vector_store import DEFAULT_CHUNKS, load_chunks
from pathlib import Path


class MathPresentationTests(unittest.TestCase):
    def test_fractions_subscripts_and_units(self):
        query = "Find current in a resistor with 1 V across 3 Ω."
        result = solve(query, parse_quantities(query))
        rows = format_solution(result)
        self.assertEqual([row["label"] for row in rows],
                         ["Given values", "Formula", "Substitution", "Calculation", "Final answer"])
        self.assertEqual(rows[1]["latex"], r"I = \frac{V}{R}")
        self.assertEqual(rows[2]["latex"], r"I = \frac{1\,\mathrm{V}}{3\,\Omega}")
        self.assertEqual(rows[3]["latex"], r"I = \frac{1}{3}\,\mathrm{A}")
        self.assertEqual(rows[4]["latex"], r"\boxed{I \approx 0.3333333333\,\mathrm{A}}")

    def test_power_variants_and_variable_case(self):
        for query, rhs in [
            ("Find power at 5 V and 2 A.", r"I V"),
            ("Find power for 2 A through 3 Ω.", r"I^2 R"),
            ("Find power across 4 Ω at 6 V.", r"\frac{V^2}{R}"),
        ]:
            with self.subTest(query=query):
                calc = solve(query, parse_quantities(query))
                self.assertEqual(format_solution(calc)[1]["latex"], "P = " + rhs)

    def test_seven_benchmark_results_remain_exact_and_cited(self):
        frozen, _ = load_benchmark(Path("evaluation/questions.jsonl"),
                                   Path("evaluation/questions.sha256"))
        independent, _ = load_independent(Path("evaluation/independent_answer_questions.jsonl"))
        numericals = [q for q in frozen + independent if q["question_type"] == "numerical"]
        self.assertEqual(len(numericals), 7)
        chunks, _ = load_chunks(DEFAULT_CHUNKS)
        corpus = {chunk["chunk_id"]: chunk for chunk in chunks}
        tested_formulas = set()
        for q in numericals:
            with self.subTest(question=q["question_id"]):
                answer = structured_answer(q["question"], [], corpus, None)
                calc = answer["calculation"]
                expected = q.get("numeric_expected", FROZEN_NUMERICAL.get(q["question_id"]))
                self.assertEqual((calc["exact_value"], calc["unit"]),
                                 (expected["value"], expected["unit"]))
                evidence, = answer["evidence"]
                source = evidence["citation"]
                self.assertEqual(source["book_id"], q["book_id"])
                self.assertIn(source["pdf_page"], q["supporting_pdf_pages"])
                self.assertEqual(evidence["text"], corpus[source["chunk_id"]]["text"][
                    source["start"]:source["end"]])
                legacy = render_answer(answer)
                formatted = render_answer(answer, steps=True)
                self.assertTrue(legacy.startswith(answer["text"] + "\nVerified formula:"))
                self.assertIn(evidence["text"], formatted)
                self.assertIn(f"PDF page {source['pdf_page']}]", formatted)
                self.assertNotIn(r"\frac", formatted)
                sections = format_solution(calc)
                self.assertEqual(len(sections), 5)
                tested_formulas.add(calc["formula_id"])
                if calc["formula_id"] == "efficiency":
                    self.assertIn(r"\eta = \frac{P_{\mathrm{out}}}{P_{\mathrm{in}}}", sections[1]["latex"])
                    self.assertIn(r"70\,\%", sections[4]["latex"])
                if calc["formula_id"] == "diode_loop":
                    self.assertIn(r"2\times", sections[2]["latex"])
                if calc["formula_id"] == "capacitor_energy":
                    self.assertIn("220 µF", sections[0]["text"])
        self.assertEqual(tested_formulas | {"ohm"}, set(FORMULAS))
