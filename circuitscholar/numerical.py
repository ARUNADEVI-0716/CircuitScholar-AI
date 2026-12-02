"""Deterministic calculations using page-verified circuit formulas and exact SI values."""

import re
from dataclasses import dataclass

from sympy import Rational

from .grounding import Excerpt, validate_excerpt

PREFIXES = {"": 0, "p": -12, "n": -9, "µ": -6, "μ": -6, "u": -6, "m": -3,
            "k": 3, "M": 6, "G": 9}
SYMBOLS = frozenset(("V", "A", "Ω", "W", "F", "J"))
WORDS = {
    "volt": "V", "volts": "V", "amp": "A", "amps": "A", "ampere": "A", "amperes": "A",
    "ohm": "Ω", "ohms": "Ω", "watt": "W", "watts": "W", "farad": "F", "farads": "F",
    "joule": "J", "joules": "J",
}
WORD_PREFIXES = {"pico": "p", "nano": "n", "micro": "µ", "milli": "m", "kilo": "k",
                 "mega": "M", "giga": "G"}
NUMBER = r"[+\-−]?(?:[0-9]{1,12}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})(?:[eE][+\-]?[0-9]{1,2})?"
UNIT = (r"(?:[pnuµμmkMG]?(?:V|A|Ω|Ω|W|F|J)|(?i:(?:pico|nano|micro|milli|kilo|mega|giga)?"
        r"(?:volts?|amps?|amperes?|ohms?|watts?|farads?|joules?)))")
VALUE = re.compile(rf"(?<![\w.,/+\-−])(?P<value>{NUMBER})\s*(?P<unit>{UNIT})(?!\w)")
REQUEST = re.compile(r"\b(?:what|find|calculate|determine|compute|how\s+much)\b", re.I)
FRACTION = re.compile(r"\d\s*/\s*\d")
DIODE_COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
               "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
# Requests that depend on a real-world lookup or observation cannot be derived from a book.
EXTERNAL = re.compile(
    r"\b(?:price|prices|cost|stock|inventory|availability|weather|score|result|grade|status|schedule)\b"
    r".{0,90}\b(?:today|tomorrow|right now|this week|this month|currently|my|our|live)\b"
    r"|\b(?:today|tomorrow|right now|currently|my|our|live)\b.{0,90}"
    r"\b(?:price|prices|stock|inventory|availability|weather|score|grade|status|schedule)\b"
    r"|\b(?:my|our|on my|on our)\b.{0,90}\b(?:measured|actual|serial number|right now|uses?|configured)\b"
    r"|\b(?:measured|actual|serial number|right now)\b.{0,90}\b(?:my|our)\b",
    re.I,
)


@dataclass(frozen=True)
class Quantity:
    value: Rational
    unit: str
    start: int
    end: int
    original: str


def parse_quantities(text: str) -> list[Quantity]:
    result = []
    for match in VALUE.finditer(text):
        raw = match["unit"].replace("Ω", "Ω")
        prefix = ""
        if raw[-1] in SYMBOLS and raw[:-1] in PREFIXES:
            prefix, unit = raw[:-1], raw[-1]
        else:
            word = raw.lower()
            for name, marker in WORD_PREFIXES.items():
                if word.startswith(name):
                    prefix, word = marker, word[len(name):]
                    break
            unit = WORDS[word]
        # Rational receives only a bounded, regex-validated decimal literal.
        value = Rational(match["value"].replace("−", "-")) * Rational(10) ** PREFIXES[prefix]
        result.append(Quantity(value, unit, match.start(), match.end(), match[0]))
    return result


@dataclass(frozen=True)
class Formula:
    chunk_id: str
    anchor: str
    notation: str


# Formulas transcribed from the rendered physical pages. Expressions below use fixed
# arithmetic on exact values rather than executing extracted PDF or user expressions.
FORMULAS = {
    "ohm": Formula("fiore-dc-p0079-001-e43100aa9e3a26c7", "V = I×R", "V = I × R"),
    "power": Formula("fiore-dc-p0079-001-e43100aa9e3a26c7", "P = I×V",
                     "P = I × V = I² × R = V² / R"),
    "efficiency": Formula("fiore-dc-p0041-001-25a8ad225ea440e8", "Efficiency is the ratio",
                          "η = (Pₒᵤₜ / Pᵢₙ) × 100%"),
    "divider": Formula("fiore-dc-p0083-001-a725948f53de94a4", "VRx = E ∙ RX /RTOTAL",
                       "V_Rₓ = E × Rₓ / R_total"),
    "diode_loop": Formula("fiore-semiconductor-p0044-001-b647310d78585bd1", "According to KVL",
                          "I = (E − ΣV_D) / ΣR"),
    "series": Formula("fiore-dc-p0077-002-d48b0166c9a3b3a5", "resistors in series add",
                      "R_total = R₁ + R₂ + ⋯"),
    "parallel": Formula("fiore-dc-p0112-002-bbf41613e4af8dda", "equivalent resistance:",
                        "R_total = 1 / (1/R₁ + 1/R₂ + ⋯)"),
    "capacitor_energy": Formula("fiore-dc-p0262-001-6d991c02b32b09ca", "energy stored",
                                "W = ½ × C × V²"),
}


def format_value(value: Rational) -> str:
    decimal = f"{float(value):.10g}"
    return decimal if Rational(decimal) == value else f"≈ {decimal}"


def computation(formula: str, variable: str, value: Rational, unit: str,
                bindings: dict[str, Quantity], substitution: str) -> dict:
    return {"formula_id": formula, "formula": FORMULAS[formula].notation, "variable": variable,
            "exact_value": str(value), "value": format_value(value), "unit": unit,
            "inputs": [{"variable": k, "original": q.original, "si_value": str(q.value),
                        "si_unit": q.unit} for k, q in bindings.items()],
            "substitution": substitution}


def role_near(question: str, quantities: list[Quantity], index: int) -> str | None:
    item = quantities[index]
    # Keep role matching local to the quantity, preferring an adjacent name or a governing verb.
    left = question[max(0, item.start - 32):item.start]
    right = question[item.end:item.end + 28]
    for direction, pattern in (
        ("in", r"\b(?:input(?:\s+power)?|draws|takes|consumes|receives|absorbs)\s*(?:of|is|=)?\s*$"),
        ("out", r"\b(?:output(?:\s+power)?|delivers|produces|supplies)\s*(?:of|is|=)?\s*$"),
    ):
        if re.search(pattern, left, re.I):
            return direction
    for direction, pattern in (("in", r"input|drawn"), ("out", r"(?:useful\s+)?output|delivered")):
        if re.match(rf"\s*(?:of\s+)?(?:{pattern})\b", right, re.I):
            return direction
    return None


def solve(question: str, quantities: list[Quantity]) -> dict | None:
    """Recognize only cataloged circuit layouts with unambiguous, supplied quantities."""
    if not 2 <= len(quantities) <= 12 or EXTERNAL.search(question):
        return None
    text = question.lower()
    requests = list(REQUEST.finditer(question))
    if len(requests) != 1:
        return None
    target_text = text[requests[0].end():]
    if (re.search(r"\b(?:ignore|pretend|assume\s+away|reverse-biased|rms|ac supply|reactance)\b", text)
            or FRACTION.search(text)):
        return None
    by_unit = {unit: [q for q in quantities if q.unit == unit] for unit in SYMBOLS}
    v, i, r, p, c = (by_unit[unit] for unit in ("V", "A", "Ω", "W", "F"))
    # Positive passive component values are required by the supported layouts.
    if any(q.value <= 0 for q in r + c) or any(abs(q.value) > 10**30 for q in quantities):
        return None

    if "efficiency" in target_text and len(quantities) == len(p) == 2:
        roles = {role_near(question, p, index): q for index, q in enumerate(p)}
        if set(roles) == {"in", "out"} and 0 <= roles["out"].value <= roles["in"].value and roles["in"].value:
            a, b = roles["out"], roles["in"]
            return computation("efficiency", "η", a.value * 100 / b.value, "%",
                               {"Pₒᵤₜ": a, "Pᵢₙ": b}, f"({a.value} W / {b.value} W) × 100%")
        return None

    if len(quantities) == len(r) and re.search(r"\b(?:equivalent|total|combined)\s+resistance\b", target_text):
        series, parallel = bool(re.search(r"\bseries\b", text)), bool(re.search(r"\bparallel\b", text))
        if series == parallel:
            return None
        bindings = {f"R{n}": q for n, q in enumerate(r, 1)}
        if series:
            return computation("series", "R_total", sum(q.value for q in r), "Ω", bindings,
                               " + ".join(f"{q.value} Ω" for q in r))
        reciprocal = " + ".join(f"1/({q.value} Ω)" for q in r)
        return computation("parallel", "R_total", 1 / sum(1 / q.value for q in r), "Ω",
                           bindings, f"1 / ({reciprocal})")

    if "diode" in text:
        count = re.search(r"\b(" + "|".join(DIODE_COUNT) +
                          r")\s+(?:identical\s+)?(?:forward.biased\s+)?(?:silicon\s+)?diodes?\b", text)
        if not (count and "series" in text and "forward" in text and "current" in target_text
                and len(v) == 2 and len(r) == 1 and len(quantities) == 3
                and re.search(r"\b(?:total|equivalent)\s+resistance\b", text)
                and re.search(r"\b(?:each|per)\s+diode\b", text)):
            return None
        # Identify a voltage by its nearby source/drop wording instead of numeric size.
        source = [q for q in v if re.search(r"\b(?:source|supply|battery)\b",
                                           question[max(0, q.start-13):q.end+9], re.I)]
        if len(source) != 1:
            return None
        supply = source[0]
        drop = next(q for q in v if q is not supply)
        n = DIODE_COUNT[count[1]]
        if not 0 < n * drop.value < supply.value:
            return None
        return computation("diode_loop", "I", (supply.value - n * drop.value) / r[0].value, "A",
                           {"E": supply, "V_D (each)": drop, "ΣR": r[0]},
                           f"({supply.value} V − {n} × {drop.value} V) / {r[0].value} Ω")

    if "series" in text and "parallel" not in text and "voltage" in target_text and len(v) == 1:
        target = re.search(r"\bacross\s+(?:the\s+)?(?P<value>" + NUMBER + r"\s*" + UNIT + r")\s+resistor\b",
                           question, re.I)
        if target and len(r) >= 3 and len(quantities) == len(r) + 1:
            requested = next((q for q in r if q.start == target.start("value")), None)
            network = [q for q in r if q is not requested]
            if requested and any(q.value == requested.value for q in network):
                bindings = {"E": v[0], "Rₓ": requested,
                            **{f"R{n}": q for n, q in enumerate(network, 1)}}
                resistance = sum(q.value for q in network)
                return computation("divider", "V_Rₓ", v[0].value * requested.value / resistance,
                                   "V", bindings,
                                   f"{v[0].value} V × {requested.value} Ω / {resistance} Ω")
        return None

    if len(quantities) != 2:
        return None
    if "capacit" in text or "capacitor" in text:
        if "energy" in target_text and len(c) == len(v) == 1:
            return computation("capacitor_energy", "W", c[0].value * v[0].value**2 / 2, "J",
                               {"C": c[0], "V": v[0]}, f"½ × {c[0].value} F × ({v[0].value} V)²")
        return None
    if re.search(r"\b(?:series|parallel|inductor|transistor)\b", text):
        return None
    if "power" in target_text:
        if v and i:
            return computation("power", "P", v[0].value * i[0].value, "W", {"V": v[0], "I": i[0]},
                               f"{v[0].value} V × {i[0].value} A")
        if i and r:
            return computation("power", "P", i[0].value**2 * r[0].value, "W", {"I": i[0], "R": r[0]},
                               f"({i[0].value} A)² × {r[0].value} Ω")
        if v and r:
            return computation("power", "P", v[0].value**2 / r[0].value, "W", {"V": v[0], "R": r[0]},
                               f"({v[0].value} V)² / {r[0].value} Ω")
        return None
    if r and v and "current" in target_text:
        return computation("ohm", "I", v[0].value / r[0].value, "A", {"V": v[0], "R": r[0]},
                           f"{v[0].value} V / {r[0].value} Ω")
    if r and i and "voltage" in target_text:
        return computation("ohm", "V", i[0].value * r[0].value, "V", {"I": i[0], "R": r[0]},
                           f"{i[0].value} A × {r[0].value} Ω")
    if v and i and "resistance" in target_text and i[0].value:
        return computation("ohm", "R", v[0].value / i[0].value, "Ω", {"V": v[0], "I": i[0]},
                           f"{v[0].value} V / {i[0].value} A")
    return None


def formula_citation(result: dict, chunks: dict[str, dict]) -> dict:
    formula = FORMULAS[result["formula_id"]]
    chunk = chunks[formula.chunk_id]
    text = chunk["text"]
    offset = text.index(formula.anchor)
    start = text.rfind("\n\n", 0, offset)
    start = start + 2 if start >= 0 else 0
    end = text.find("\n\n", offset + len(formula.anchor))
    end = len(text) if end < 0 else end
    excerpt = Excerpt(chunk["chunk_id"], start, end, text[start:end])
    return {"text": excerpt.text, "citation": validate_excerpt(excerpt, chunks),
            "kind": "verified_formula_source"}
