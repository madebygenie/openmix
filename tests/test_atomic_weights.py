"""Tests for molar mass from CIAAW standard atomic weights."""

import pytest

from openmix.knowledge.atomic_weights import element_counts, mass_fraction, molar_mass


@pytest.mark.parametrize(
    "formula, expected",
    [
        # Reference molar masses computed by hand from the CIAAW 2024 abridged
        # table; agreement to 0.01 g/mol is the table's own rounding.
        ("H2O", 18.015),
        ("NaCl", 58.44),
        ("C6H8O7", 192.12),          # citric acid
        ("NaOH", 39.997),
        ("ZnSO4·7H2O", 287.54),      # zinc sulfate heptahydrate
        ("Mg3(C6H5O7)2", 451.11),    # trimagnesium dicitrate
        ("Ca3(C6H5O7)2·4H2O", 570.49),
        ("C63H88CoN14O14P", 1355.39),  # cyanocobalamin
    ],
)
def test_molar_mass(formula, expected):
    assert molar_mass(formula) == pytest.approx(expected, abs=0.01)


def test_hydrate_separators_are_equivalent():
    assert molar_mass("ZnSO4·7H2O") == molar_mass("ZnSO4*7H2O") == molar_mass("ZnSO4.7H2O")


def test_nested_parentheses():
    assert element_counts("Ca(C6H7O6)2·2H2O") == {"Ca": 1, "C": 12, "H": 18, "O": 14}


def test_mass_fraction_zinc_in_zinc_oxide():
    # 65.38 / (65.38 + 15.999)
    assert mass_fraction("ZnO", "Zn") == pytest.approx(0.8034, abs=1e-4)


@pytest.mark.parametrize("bad", ["", "Xx2", "C6H8O7)", "(C6H8O7", "c6h8o7", "C6 H8"])
def test_unparseable_formula_raises(bad):
    with pytest.raises(ValueError):
        molar_mass(bad)


def test_mass_fraction_missing_element_raises():
    with pytest.raises(ValueError):
        mass_fraction("NaCl", "Zn")
