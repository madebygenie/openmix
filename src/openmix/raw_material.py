"""
What a raw material's name says about what it delivers.

An ingredient list names raw materials as they are sold, and some carry water
the list does not show. Citric acid monohydrate is 8.6% water by mass;
"Sodium Hydroxide (50% in Water)" is half water. Read as the pure, anhydrous
substance, both overstate what they deliver and understate the water phase.

    from openmix.raw_material import read_form

    form = read_form("Sodium Citrate Dihydrate")
    form.substance                       # "Sodium Citrate"
    form.split(4.0, "C6H5Na3O7")         # 3.51% sodium citrate, 0.49% water

WHAT IS READ

Only what the name states:

  * A hydrate word (hemihydrate to dodecahydrate, sesquihydrate): the water of
    crystallisation, computed from the substance's anhydrous formula with the
    CIAAW atomic weights. "Hydrate" with no count is not read.
  * "Anhydrous": nothing to remove.
  * A strength ("70%", "50% w/w"): the mass fraction of the raw material that
    is the substance as named, hydrate water included. The rest is water only
    when the name says so ("aqueous", "aq.", "in water"). "Solution" alone
    says it is dissolved and not in what, and a bare "70%" says neither; both
    leave the rest unstated.
  * A carrier other than plain water ("20% in Alcohol", "20% Alcohol
    Solution", "1% in Rose Water"), as ``carrier``.

A form that states something this module cannot turn into a dose sets
``problem`` and leaves ``strength`` and ``waters`` empty: a hydrate with no
count, a solution with no strength, a strength given as a limit, a range or by
volume, a carrier other than plain water, any "%" that is not one plain number.

A name that states none of these is read as the pure, anhydrous substance.
Nothing is inferred from how a raw material is usually sold: "Glycolic Acid"
at 10% is read as 10% glycolic acid, though most glycolic acid is sold as a
70% solution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from openmix.knowledge.atomic_weights import molar_mass

_HYDRATE_WATERS: dict[str, float] = {
    "HEMI": 0.5, "MONO": 1, "SESQUI": 1.5, "DI": 2, "TRI": 3, "TETRA": 4,
    "PENTA": 5, "HEXA": 6, "HEPTA": 7, "OCTA": 8, "NONA": 9, "DECA": 10,
    "UNDECA": 11, "DODECA": 12,
}
_HYDRATE = re.compile(rf"\b({'|'.join(_HYDRATE_WATERS)})?HYDRATE\b", re.IGNORECASE)
_ANHYDROUS = re.compile(r"\bANHYDROUS\b", re.IGNORECASE)

# One number and its percent sign: "50%", ".5%", "0,5%", "50 wt%". The
# lookbehind keeps "1.2.5%" from being read as 2.5% or 5%.
_NUMBER = r"(?<![\d.,])(?:\d+(?:[.,]\d+)?|\.\d+)"
_PERCENT = rf"{_NUMBER}\s*(?:WT\.?\s*)?%"
_STRENGTH = re.compile(rf"({_NUMBER})\s*(?:WT\.?\s*)?%", re.IGNORECASE)
_MASS_BASIS = re.compile(r"\bW/W\b|\bBY WEIGHT\b", re.IGNORECASE)
_VOLUME_BASIS = re.compile(r"\b(?:W|V|WT|VOL)/V(?:OL)?\b|\bBY VOLUME\b", re.IGNORECASE)
# ">30%", "30-50%", "50%+", "min. 88%", "88% min": a strength, but not one number.
_LIMIT_WORD = (
    r"\b(?:MIN|MAX|MINIMUM|MAXIMUM|AT LEAST|AT MOST|UP TO|OVER|UNDER|ABOVE|BELOW|"
    r"(?:MORE|LESS) THAN|NLT|NMT|ABOUT|APPROX|APPROXIMATELY|CA|CIRCA|NOMINAL|NOMINALLY)\b\.?"
)
_LIMIT_SIGN = r"(?:[<>\u2264\u2265~\u2248\u00b1]\s*=?|\+/-)"
_INEXACT_STRENGTH = re.compile(
    rf"{_NUMBER}\s*%?\s*(?:-|\u2013|\u00b1|\+/-|\bTO\b)\s*{_PERCENT}"
    rf"|(?:{_LIMIT_SIGN}|{_LIMIT_WORD})\s*{_PERCENT}"
    rf"|{_PERCENT}\s*(?:{_LIMIT_WORD}|\+)", re.IGNORECASE)
# A sign written against the strength that none of the above explains.
_SIGN = r"[^\w\s()\[\],;:/.&-]"
_UNREAD_SIGN = re.compile(rf"({_SIGN})\s*{_PERCENT}|{_PERCENT}({_SIGN})", re.IGNORECASE)
# "in 40% Water": the strength of the carrier, not of the substance.
_CARRIER_STRENGTH = re.compile(rf"\bIN\s+{_PERCENT}", re.IGNORECASE)
# Any "%" left once the readable strengths are out.
_STRAY_PERCENT = re.compile(r"[^\s()\[\]]*\s*%[^\s()\[\]]*")

_SOLUTION = r"\b(?:SOLUTION|SOLN)\b\.?"
_DISSOLVED = re.compile(_SOLUTION, re.IGNORECASE)
_AQUEOUS = re.compile(r"\bAQUEOUS\b|\bAQ\b\.?", re.IGNORECASE)
# "in Water", "in Soybean Oil": the carrier a strength is dissolved in.
_CARRIER = re.compile(r"\bIN\s+([^(),;%]+?)\s*(?=[(),;]|$)", re.IGNORECASE)
# "20% Alcohol Solution": a carrier named between the strength and "solution".
# With nothing before the strength, those words are the substance instead
# ("10% Citric Acid Solution").
_SOLUTION_KIND = re.compile(rf"\w.*?{_PERCENT}\s+([^(),;%]+?)\s+{_SOLUTION}", re.IGNORECASE)
_WATER_WORDS = frozenset({"WATER", "AQUA", "EAU", "H2O"})
# "50% Stock Solution": a word that names no carrier.
_SOLUTION_GRADES = frozenset({"STOCK", "STANDARD", "FOOD", "TECHNICAL", "COSMETIC", "GRADE", "USP", "NF", "EP", "BP", "JP"})
# Words that say how plain water was treated or graded, and leave it plain.
_WATER_GRADES = frozenset({
    "PURIFIED", "DISTILLED", "STERILE", "FILTERED", "DEIONIZED", "DEIONISED", "DEMINERALIZED",
    "DEMINERALISED", "DE", "IONIZED", "IONISED", "DI", "RO", "REVERSE", "OSMOSIS", "USP", "NF",
    "EP", "BP", "JP", "GRADE",
})

# Pharmacopoeia and food-grade marks beside a form ("Citric Acid Monohydrate USP").
_GRADE = re.compile(r"\b(?:USP|NF|EP|BP|JP|FCC)\b", re.IGNORECASE)
# Parentheses or a trailing comma left empty once the form is taken out.
_EMPTY_BRACKETS = re.compile(r"[(\[]\s*[^\w()\[\]]*\s*[)\]]")

_WATER_MOLAR_MASS = molar_mass("H2O")


@dataclass(frozen=True)
class RawMaterialSplit:
    """A dose of a raw material, in percent w/w of the whole formula."""

    substance_pct: float
    carrier_water_pct: float = 0.0
    hydrate_water_pct: float = 0.0
    # The rest of a stated strength when the name does not say it is water.
    unstated_pct: float = 0.0

    @property
    def water_pct(self) -> float:
        return self.carrier_water_pct + self.hydrate_water_pct


@dataclass(frozen=True)
class RawMaterialForm:
    """A raw material's name, read for the form it is sold in.

    ``substance`` is the name with the form taken out. ``stated`` is True when
    the name states any form at all; ``problem`` is set when it states one that
    cannot be read, and then ``strength`` and ``waters`` are left empty.
    ``aqueous`` is True when the name says the rest is water, ``solution`` when
    it says "solution" and no carrier, and ``carrier`` is the solvent it gives
    when that is not plain water.
    """

    name: str
    substance: str
    waters: float = 0.0
    strength: float | None = None
    aqueous: bool = False
    solution: bool = False
    carrier: str = ""
    stated: bool = False
    problem: str = ""

    def split(self, percentage: float, anhydrous_formula: str) -> RawMaterialSplit:
        """What ``percentage`` of this raw material delivers, given the
        substance's anhydrous formula."""
        if self.problem:
            raise ValueError(f"{self.name}: {self.problem}")
        named = percentage * (self.strength if self.strength is not None else 1.0)
        rest = percentage - named
        anhydrous = molar_mass(anhydrous_formula)
        share = anhydrous / (anhydrous + self.waters * _WATER_MOLAR_MASS)
        return RawMaterialSplit(
            substance_pct=named * share,
            carrier_water_pct=rest if self.aqueous else 0.0,
            hydrate_water_pct=named * (1.0 - share),
            unstated_pct=0.0 if self.aqueous else rest,
        )


def _is_plain_water(carrier: str) -> bool:
    """True for water under any name that adds only its grade: "Aqua/Water",
    "Purified Water USP", but not "Rose Water" or "Water and Glycerin"."""
    words = set(re.findall(r"\w+", carrier.upper()))
    return bool(words & _WATER_WORDS) and words <= _WATER_WORDS | _WATER_GRADES


def _read_strength(text: str) -> tuple[str, float | None, bool, list[str]]:
    """Take the strength out of ``text``: what is left, the mass fraction,
    whether any strength was stated, and what could not be read."""
    problems: list[str] = []
    if _CARRIER_STRENGTH.search(text):
        problems.append("strength stated is the carrier's share")
    if _VOLUME_BASIS.search(text):
        problems.append("strength stated by volume")
    text = _VOLUME_BASIS.sub(" ", _MASS_BASIS.sub(" ", text))

    inexact = bool(_INEXACT_STRENGTH.search(text))
    if inexact:
        problems.append("strength stated as a limit or a range")
    text = _INEXACT_STRENGTH.sub(" ", text)

    sign = _UNREAD_SIGN.search(text)
    if sign:
        problems.append(f"strength written with {sign.group(1) or sign.group(2)!r}")
        text = text.replace(sign.group(1) or sign.group(2), " ")

    values = [float(number.replace(",", ".")) for number in _STRENGTH.findall(text)]
    text = _STRENGTH.sub(" ", text)
    if "%" in text:
        problems.append("strength is not one plain number")
        text = _STRAY_PERCENT.sub(" ", text)
    elif len(values) > 1:
        problems.append("more than one strength stated")
    elif values and not 0 < values[0] <= 100:
        problems.append(f"strength {values[0]:g}% is not a mass fraction")

    strength = values[0] / 100.0 if values and not problems else None
    return text, strength, bool(values or problems), problems


def read_form(name: str) -> RawMaterialForm:
    """Read the hydrate, strength and carrier a raw material's name states."""
    problems: list[str] = []

    hydrates = _HYDRATE.findall(name)
    waters = 0.0
    if len(hydrates) > 1:
        problems.append("more than one hydrate stated")
    elif hydrates:
        if hydrates[0]:
            waters = _HYDRATE_WATERS[hydrates[0].upper()]
        else:
            problems.append("hydrate stated without its water count")
    text = _HYDRATE.sub(" ", name)

    anhydrous = bool(_ANHYDROUS.search(text))
    if anhydrous and hydrates:
        problems.append("both anhydrous and a hydrate stated")
    text = _ANHYDROUS.sub(" ", text)

    says_aqueous = bool(_AQUEOUS.search(text))
    solution = bool(_DISSOLVED.search(text))
    text = _AQUEOUS.sub(" ", text)
    kind = _SOLUTION_KIND.search(_MASS_BASIS.sub(lambda m: " " * len(m.group()), text))
    solvent = ""
    if kind and not _CARRIER.search(text):
        if not set(re.findall(r"\w+", kind.group(1).upper())) <= _SOLUTION_GRADES:
            solvent = kind.group(1).strip()
        text = text[:kind.start(1)] + " " + text[kind.end(1):]
    text = _DISSOLVED.sub(" ", text)

    text, strength, has_strength, strength_problems = _read_strength(text)
    problems += strength_problems

    # "in X" counts only beside a strength, or when X is water: "Vitamin E in
    # Sunflower Oil" with no strength says nothing about the dose, while
    # "Sodium Hydroxide in Water" says it is a solution of unknown strength.
    named = _CARRIER.search(text)
    carrier = solvent or (named.group(1).strip() if named else "")
    in_water = _is_plain_water(carrier)
    if carrier and not in_water and not (has_strength or solution or says_aqueous):
        carrier, named = "", None
    if named:
        text = text[:named.start()] + " " + text[named.end():]

    # A carrier the name gives outranks "aqueous" and "solution".
    aqueous = in_water or (says_aqueous and not carrier)
    if carrier and not in_water:
        problems.append(f"carrier given as {carrier}, not plain water")
    elif (aqueous or solution) and not has_strength:
        problems.append("solution stated without its strength")

    text = _EMPTY_BRACKETS.sub(" ", _GRADE.sub(" ", text))
    substance = " ".join(text.split()).strip(" ,;-")
    stated = bool(hydrates or anhydrous or has_strength or solution or aqueous)
    if stated and not substance:
        problems.append("no substance named")

    return RawMaterialForm(
        name=name,
        substance=substance if stated else name,
        waters=0.0 if problems else waters,
        strength=None if problems else strength,
        aqueous=aqueous,
        solution=solution and not aqueous and not carrier,
        carrier="" if in_water else carrier,
        stated=stated,
        problem="; ".join(problems),
    )
