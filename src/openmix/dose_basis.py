"""
Dose-basis conversion: from the compound dosed to the element or vitamin
activity it delivers.

    from openmix.dose_basis import convert_dose

    convert_dose("Zinc Gluconate Anhydrous", 50)    # 7.17 mg zinc
    convert_dose("Retinyl Palmitate", 1000)         # 546 mcg RAE
    convert_dose("Zinc Gluconate", 50)              # ambiguous: names both hydrates

Labels declare elemental minerals and vitamin activity (mcg RAE, mg
alpha-tocopherol, mcg DFE), never the weight of the salt or ester. Every
factor is computed from a molecular formula and the CIAAW atomic weights, or
taken from a cited convention (IOM, NIH ODS, FDA, EU). See
knowledge/data/dose_basis.yaml for each source.

Three outcomes, and no fourth:

  known      one conversion applies; ``factor`` and ``converted`` are set.
  ambiguous  the name covers forms with different factors (hydrates,
             natural vs synthetic tocopherol, several bases); every candidate
             is returned and none is chosen.
  unknown    the form is not in the table, or no established conversion
             exists for it (``note`` says which). Never a guess.

The output is in the same mass unit as the input. Conversions describe
composition and labeling conventions, not absorption or bioavailability.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml

from openmix.knowledge.atomic_weights import mass_fraction, molar_mass

DOSE_DATA_PATH = Path(__file__).parent / "knowledge" / "data" / "dose_basis.yaml"

DoseStatus = Literal["known", "ambiguous", "unknown"]


@dataclass(frozen=True)
class DoseConversion:
    """The result of converting a dose of one form to a declared basis."""

    form: str
    status: DoseStatus
    basis: str | None = None
    factor: float | None = None
    amount: float | None = None
    converted: float | None = None
    formula: str | None = None
    method: str | None = None
    condition: str = ""
    source: str = ""
    references: tuple[str, ...] = ()
    note: str = ""
    candidates: tuple[DoseConversion, ...] = ()

    def __str__(self) -> str:
        if self.status == "known":
            line = f"{self.form} -> {self.basis}: factor {self.factor:.4f}"
            if self.amount is not None and self.converted is not None:
                line += f"; {self.amount:g} -> {self.converted:.4g} (same unit as input)"
            lines = [line, f"  Method: {self.method}"]
            if self.formula:
                lines.append(f"  Formula: {self.formula}")
            if self.condition:
                lines.append(f"  Condition: {self.condition}")
            lines.append(f"  Source: {self.source}")
        elif self.status == "ambiguous":
            lines = [f"{self.form}: ambiguous. Name the form; candidates:"]
            for c in self.candidates:
                line = f"  {c.form} -> {c.basis}: factor {c.factor:.4f}"
                if c.converted is not None:
                    line += f" ({c.converted:.4g})"
                lines.append(line)
            if self.note:
                lines.append(f"  {self.note}")
        else:
            lines = [f"{self.form}: unknown. {self.note}".rstrip()]
        lines.extend(f"  {ref}" for ref in self.references)
        return "\n".join(lines)


@dataclass(frozen=True)
class _Entry:
    form: str
    basis: str
    factor: float
    formula: str | None
    method: str
    condition: str
    source: str
    references: tuple[str, ...]


@dataclass(frozen=True)
class _Table:
    entries: dict[str, tuple[_Entry, ...]]
    ambiguous: dict[str, tuple[tuple[str, ...], str, tuple[str, ...]]]
    no_standard: dict[str, tuple[str, str, str, tuple[str, ...]]]


def convert_dose(form: str, amount: float | None = None, *, basis: str | None = None) -> DoseConversion:
    """Convert ``amount`` of ``form`` to its declared basis.

    Args:
        form: the compound as dosed, e.g. "Zinc Gluconate Anhydrous",
            "dl-alpha-Tocopheryl Acetate". Case-insensitive.
        amount: optional dose, in any mass unit; ``converted`` is in the same unit.
        basis: optional basis to select when a form delivers more than one
            (calcium ascorbate gives both calcium and vitamin C).
    """
    if amount is not None and amount < 0:
        raise ValueError("amount must be non-negative")
    table = _load_table()
    key = _key(form)

    if key in table.ambiguous:
        forms, note, refs = table.ambiguous[key]
        candidates = tuple(
            _known(entry, amount)
            for name in forms
            for entry in table.entries[_key(name)]
            if basis is None or _key(entry.basis) == _key(basis)
        )
        return DoseConversion(form=form, status="ambiguous", amount=amount,
                              note=note, references=refs, candidates=candidates)

    entries = table.entries.get(key, ())
    if basis is not None:
        entries = tuple(e for e in entries if _key(e.basis) == _key(basis))
    if len(entries) == 1:
        return _known(entries[0], amount)
    if len(entries) > 1:
        return DoseConversion(
            form=form, status="ambiguous", amount=amount,
            note="This form delivers more than one basis; pass basis=.",
            candidates=tuple(_known(e, amount) for e in entries),
        )

    if key in table.no_standard:
        name, std_basis, reason, refs = table.no_standard[key]
        return DoseConversion(form=name, status="unknown", basis=std_basis, amount=amount,
                              note=f"No standard conversion: {reason}", references=refs)
    if key in table.entries and basis is not None:
        return DoseConversion(form=form, status="unknown", amount=amount,
                              note=f"No conversion of this form to {basis}.")
    return DoseConversion(form=form, status="unknown", amount=amount,
                          note=_suggestion(key, table))


def known_forms() -> list[str]:
    """Canonical names of every form with a conversion."""
    names = {e.form for entries in _load_table().entries.values() for e in entries}
    return sorted(names)


def _known(entry: _Entry, amount: float | None) -> DoseConversion:
    return DoseConversion(
        form=entry.form,
        status="known",
        basis=entry.basis,
        factor=entry.factor,
        amount=amount,
        converted=None if amount is None else amount * entry.factor,
        formula=entry.formula,
        method=entry.method,
        condition=entry.condition,
        source=entry.source,
        references=entry.references,
    )


def _suggestion(key: str, table: _Table) -> str:
    """Point at listed forms whose name contains the query, without choosing."""
    close = sorted({
        e.form for name, entries in table.entries.items() if key in name for e in entries
    })
    if close:
        return f"Not in the table. Listed forms containing this name: {', '.join(close)}."
    return "Not in the table."


def _key(name: str) -> str:
    return " ".join(name.upper().split())


def _factor(raw: dict) -> tuple[float, str]:
    convention = float(raw.get("convention_factor", 1.0))
    if "element" in raw:
        return mass_fraction(raw["formula"], raw["element"]) * convention, "elemental mass fraction"
    if "active_formula" in raw:
        share = (
            int(raw.get("active_per_form", 1))
            * molar_mass(raw["active_formula"])
            / molar_mass(raw["formula"])
        )
        method = "molar share of the active"
        if "convention_factor" in raw:
            method += f" x activity convention {convention:g}"
        return share * convention, method
    if "convention_factor" in raw:
        return convention, "activity convention"
    raise ValueError(f"{raw['form']}: no element, active_formula or convention_factor")


def _cited(text: str, references: dict[str, str]) -> tuple[str, ...]:
    """Full citations for every reference key that appears in ``text``."""
    return tuple(
        f"[{key}] {citation}"
        for key, citation in references.items()
        if re.search(rf"(?<![\w-]){re.escape(key)}(?![\w-])", text)
    )


@lru_cache(maxsize=1)
def _load_table() -> _Table:
    with open(DOSE_DATA_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    references: dict[str, str] = raw.get("references", {})

    entries: dict[str, list[_Entry]] = {}
    for item in raw["conversions"]:
        factor, method = _factor(item)
        source = str(item["source"])
        entry = _Entry(
            form=item["form"],
            basis=item["basis"],
            factor=factor,
            formula=item.get("formula"),
            method=method,
            condition=str(item.get("condition", "")),
            source=source,
            references=_cited(source, references),
        )
        for key in {_key(name) for name in (item["form"], *item.get("aliases", []))}:
            entries.setdefault(key, []).append(entry)

    ambiguous = {
        _key(a["name"]): (
            tuple(a["forms"]),
            str(a.get("note", "")),
            _cited(str(a.get("note", "")), references),
        )
        for a in raw.get("ambiguous", [])
    }
    no_standard: dict[str, tuple[str, str, str, tuple[str, ...]]] = {}
    for n in raw.get("no_standard", []):
        refs = _cited(n["reason"], references)
        for name in (n["name"], *n.get("aliases", [])):
            no_standard[_key(name)] = (n["name"], n["basis"], n["reason"], refs)

    return _Table({k: tuple(v) for k, v in entries.items()}, ambiguous, no_standard)
