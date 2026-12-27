"""Mechanism rules: a reactive group in one ingredient and an excipient class in another."""

import pytest

from openmix import Formula
from openmix.observe import FormulationObservation, _observe_pharma_mechanisms
from openmix.resolver.resolve import ResolvedIngredient

pytest.importorskip("rdkit")


def mechanisms_flagged(smiles: str, excipient: str) -> list[str]:
    formula = Formula(ingredients=[("Test Compound", 10.0), (excipient, 1.0)])
    result = FormulationObservation(resolved_ingredients={
        "Test Compound": ResolvedIngredient(inci_name="Test Compound", smiles=smiles),
    })
    _observe_pharma_mechanisms(formula, result)
    return [o.source for o in result.observations]


def test_ester_with_alkaline_excipient_is_flagged():
    assert mechanisms_flagged("CC(=O)OCC", "Magnesium Stearate") == [
        "mechanism-based prediction: ester + alkaline"
    ]


def test_sulfonamide_with_alkaline_excipient_is_not_flagged():
    """The package had such a rule until December 2026. It cited no source."""
    assert mechanisms_flagged("CS(=O)(=O)NC", "Magnesium Stearate") == []
