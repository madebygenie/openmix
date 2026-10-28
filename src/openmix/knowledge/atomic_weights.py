"""
Molar mass from a molecular formula.

Every molecular weight OpenMix uses for stoichiometry (mixture pH, dose
basis) is computed here from a written formula, so each one traces to a
single cited table instead of a number copied from a supplier sheet.

Atomic weights are the CIAAW abridged standard atomic weights (2024 table,
based on Prohaska et al., "Standard atomic weights of the elements 2021",
Pure Appl. Chem. 94, 573-600, 2022; https://www.ciaaw.org/abridged-atomic-weights.htm).
Only the elements that appear in formulation chemistry are listed; an
unknown symbol raises rather than guessing.
"""

from __future__ import annotations

import re

ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.0080,
    "Li": 6.94,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.982,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "K": 39.098,
    "Ca": 40.078,
    "Cr": 51.996,
    "Mn": 54.938,
    "Fe": 55.845,
    "Co": 58.933,
    "Cu": 63.546,
    "Zn": 65.38,
    "Se": 78.971,
    "Mo": 95.95,
    "I": 126.90,
}

_TOKEN = re.compile(r"([A-Z][a-z]?)|(\d+)|([()])")
_HYDRATE_SEPARATORS = ("·", "*", ".")


def element_counts(formula: str) -> dict[str, int]:
    """Count atoms in a formula such as ``Mg3(C6H5O7)2`` or ``ZnSO4·7H2O``.

    Supports nested parentheses and a hydrate suffix joined by ``·``, ``*``
    or ``.`` (``CaC12H22O14·H2O``). Raises ``ValueError`` on anything it
    cannot parse or on an element missing from ``ATOMIC_WEIGHTS``.
    """
    text = formula.strip()
    if not text:
        raise ValueError("empty formula")

    for sep in _HYDRATE_SEPARATORS:
        text = text.replace(sep, "|")
    totals: dict[str, int] = {}
    for part in text.split("|"):
        multiplier, body = _split_leading_count(part.strip())
        for element, count in _parse_group(body, formula).items():
            totals[element] = totals.get(element, 0) + multiplier * count
    return totals


def molar_mass(formula: str) -> float:
    """Molar mass in g/mol from CIAAW standard atomic weights."""
    return sum(ATOMIC_WEIGHTS[el] * n for el, n in element_counts(formula).items())


def mass_fraction(formula: str, element: str) -> float:
    """Mass fraction of ``element`` in ``formula`` (0-1)."""
    counts = element_counts(formula)
    if element not in counts:
        raise ValueError(f"{element} does not occur in {formula}")
    return ATOMIC_WEIGHTS[element] * counts[element] / molar_mass(formula)


def _split_leading_count(part: str) -> tuple[int, str]:
    """``7H2O`` -> (7, ``H2O``); a hydrate's water count prefixes the group."""
    match = re.match(r"(\d+)(.*)", part)
    if match and match.group(2):
        return int(match.group(1)), match.group(2)
    return 1, part


def _parse_group(body: str, original: str) -> dict[str, int]:
    if not body:
        raise ValueError(f"cannot parse formula: {original!r}")

    tokens = _TOKEN.findall(body)
    if "".join(a or b or c for a, b, c in tokens) != body:
        raise ValueError(f"cannot parse formula: {original!r}")

    stack: list[dict[str, int]] = [{}]
    i = 0
    while i < len(tokens):
        element, number, paren = tokens[i]
        i += 1
        if paren == "(":
            stack.append({})
            continue
        count = 1
        if i < len(tokens) and tokens[i][1]:
            count = int(tokens[i][1])
            i += 1
        if paren == ")":
            if len(stack) == 1:
                raise ValueError(f"unbalanced parentheses: {original!r}")
            group = stack.pop()
            for el, n in group.items():
                stack[-1][el] = stack[-1].get(el, 0) + n * count
        elif element:
            if element not in ATOMIC_WEIGHTS:
                raise ValueError(f"unknown element {element!r} in {original!r}")
            stack[-1][element] = stack[-1].get(element, 0) + count
        else:
            raise ValueError(f"cannot parse formula: {original!r}")

    if len(stack) != 1:
        raise ValueError(f"unbalanced parentheses: {original!r}")
    return stack[0]
