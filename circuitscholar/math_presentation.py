"""Render the existing calculator record as text and Streamlit-ready LaTeX."""

import re

from sympy import Rational, latex

VARIABLES = {
    "η": r"\eta", "Pₒᵤₜ": r"P_{\mathrm{out}}", "Pᵢₙ": r"P_{\mathrm{in}}",
    "R_total": r"R_{\mathrm{total}}", "Rₓ": r"R_x", "V_Rₓ": r"V_{R_x}",
    "V_D (each)": r"V_D", "ΣR": r"\sum R",
}
UNITS = {"Ω": r"\Omega", "%": r"\%", **{u: rf"\mathrm{{{u}}}" for u in "VAWFJ"}}


def variable(name: str) -> str:
    if re.fullmatch(r"R\d+", name):
        return f"R_{{{name[1:]}}}"
    return VARIABLES.get(name, name)


def number(value: str) -> str:
    if "/" in value:
        return latex(Rational(value))
    mantissa, marker, exponent = value.lower().partition("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}" if marker else mantissa


def quantity(value: str, unit: str) -> str:
    return rf"{number(value)}\,{UNITS[unit]}"


def fraction(top: str, bottom: str) -> str:
    return rf"\frac{{{top}}}{{{bottom}}}"


def expression(calculation: dict, given: dict[str, str]) -> tuple[str, str]:
    formula, target = calculation["formula_id"], calculation["variable"]
    def product(a, b):
        return rf"{given[a]}\times {given[b]}"

    if formula == "ohm":
        if target == "V":
            return r"I R", product("I", "R")
        denominator = "R" if target == "I" else "I"
        return fraction("V", denominator), fraction(given["V"], given[denominator])
    if formula == "power":
        if "R" not in given:
            return r"I V", product("I", "V")
        if "I" in given:
            return r"I^2 R", rf"\left({given['I']}\right)^2\times {given['R']}"
        return fraction("V^2", "R"), fraction(rf"\left({given['V']}\right)^2", given["R"])
    if formula == "efficiency":
        return (fraction(variable("Pₒᵤₜ"), variable("Pᵢₙ")) + r"\times 100\%",
                fraction(given["Pₒᵤₜ"], given["Pᵢₙ"]) + r"\times 100\%")
    if formula == "divider":
        resistors = [value for name, value in given.items() if re.fullmatch(r"R\d+", name)]
        return (fraction("E R_x", variable("R_total")),
                fraction(product("E", "Rₓ"), " + ".join(resistors)))
    if formula == "diode_loop":
        # The legacy calculator records the bounded diode count in its own substitution string.
        count = re.search(r"− ([1-6]) ×", calculation["substitution"])
        if count is None:
            raise ValueError("Missing diode count in calculator substitution")
        return (fraction(r"E - \sum V_D", variable("ΣR")),
                fraction(rf"{given['E']} - {count[1]}\times {given['V_D (each)']}", given["ΣR"]))
    if formula == "series":
        return r"R_1+R_2+\cdots", " + ".join(given.values())
    if formula == "parallel":
        return (fraction("1", r"\frac{1}{R_1}+\frac{1}{R_2}+\cdots"),
                fraction("1", " + ".join(fraction("1", value) for value in given.values())))
    if formula == "capacitor_energy":
        return r"\frac{1}{2}CV^2", rf"\frac{{1}}{{2}}\times {given['C']}\times \left({given['V']}\right)^2"
    raise ValueError(f"Unsupported presentation formula {formula}")


def format_solution(calculation: dict) -> list[dict[str, str]]:
    """Return ordered sections with plain text and delimiter-free LaTeX for st.latex."""
    inputs = calculation["inputs"]
    target, unit = calculation["variable"], calculation["unit"]
    given = {row["variable"]: quantity(row["si_value"], row["si_unit"]) for row in inputs}
    formula, substituted = expression(calculation, given)
    exact, display = calculation["exact_value"], calculation["value"]
    approximate = display.startswith("≈ ")
    visible = display.removeprefix("≈ ")
    result = quantity(visible, unit)
    operator = r"\approx" if approximate else "="
    lhs = variable(target)
    return [
        {"label": "Given values",
         "text": "\n".join(f"{row['variable']} = {row['original']} (SI: {row['si_value']} {row['si_unit']})"
                           for row in inputs),
         "latex": r"\begin{aligned}" + r"\\".join(
             rf"{variable(name)} &= {value}" for name, value in given.items()) + r"\end{aligned}"},
        {"label": "Formula", "text": calculation["formula"], "latex": f"{lhs} = {formula}"},
        {"label": "Substitution", "text": calculation["substitution"], "latex": f"{lhs} = {substituted}"},
        {"label": "Calculation", "text": f"{target} = {exact} {unit}",
         "latex": f"{lhs} = {quantity(exact, unit)}"},
        {"label": "Final answer", "text": f"{target} {'≈' if approximate else '='} {visible} {unit}",
         "latex": rf"\boxed{{{lhs} {operator} {result}}}"},
    ]
