"""Tests for dose-basis conversion."""

import pytest
import yaml

from openmix.dose_basis import DOSE_DATA_PATH, convert_dose, known_forms


# Published elemental percentages, NIH ODS fact sheets (calcium, updated
# 22 Jun 2026; iron, updated 4 Sep 2025). ODS rounds to whole percent, so the
# computed factor must land within half a percentage point.
@pytest.mark.parametrize("form, published", [
    ("Calcium Carbonate", 0.40),
    ("Calcium Citrate Tetrahydrate", 0.21),
    ("Ferrous Fumarate", 0.33),
    ("Ferrous Sulfate Heptahydrate", 0.20),
    ("Ferrous Gluconate Dihydrate", 0.12),
])
def test_elemental_factors_match_ods(form, published):
    assert convert_dose(form).factor == pytest.approx(published, abs=0.005)


# Stoichiometric factors computed by hand from CIAAW 2024 atomic weights.
@pytest.mark.parametrize("form, expected", [
    ("Zinc Gluconate Anhydrous", 65.38 / 455.674),           # C12H22O14Zn
    ("Zinc Sulfate Heptahydrate", 65.38 / 287.541),
    ("Magnesium Oxide", 24.305 / 40.304),
    ("Trimagnesium Dicitrate Anhydrous", 3 * 24.305 / 451.113),
    ("Retinyl Palmitate", 286.459 / 524.874),                 # C20H30O / C36H60O2
    ("Ascorbyl Palmitate", 176.124 / 414.538),                # C6H8O6 / C22H38O7
])
def test_stoichiometric_factors(form, expected):
    assert convert_dose(form).factor == pytest.approx(expected, rel=1e-4)


def test_converted_amount_is_amount_times_factor():
    result = convert_dose("Zinc Gluconate Anhydrous", 50)
    assert result.status == "known"
    assert result.basis == "zinc"
    assert result.converted == pytest.approx(50 * result.factor)
    assert result.converted == pytest.approx(7.17, abs=0.01)


# --- Vitamin activity conventions -------------------------------------------


def test_synthetic_tocopherol_counts_half():
    """IOM 2000: only the 2R stereoisomers count, half of all-rac."""
    natural = convert_dose("d-alpha-Tocopheryl Acetate").factor
    synthetic = convert_dose("dl-alpha-Tocopheryl Acetate").factor
    assert synthetic == pytest.approx(natural / 2)
    assert convert_dose("RRR-alpha-Tocopherol").factor == pytest.approx(1.0)


def test_ods_synthetic_iu_equivalence():
    """ODS: 1 IU of synthetic vitamin E = 0.45 mg alpha-tocopherol, where the
    IU is defined as 1 mg of all-rac-alpha-tocopheryl acetate. The molar share
    with the 2R rule gives 0.456; ODS rounds to two places."""
    assert convert_dose("all-rac-alpha-Tocopheryl Acetate").factor == pytest.approx(0.45, abs=0.01)


def test_beta_carotene_from_supplement():
    result = convert_dose("Beta-Carotene", 2.0)
    assert result.converted == pytest.approx(1.0)
    assert "supplement" in result.condition


def test_folic_acid_dfe():
    result = convert_dose("Folic Acid", 400)
    assert result.converted == pytest.approx(680)
    assert result.basis == "folate (DFE)"
    assert "food" in result.condition


def test_aliases_and_case_insensitive():
    assert convert_dose("dl-alpha-tocopherol").factor == convert_dose("ALL-RAC-ALPHA-TOCOPHEROL").factor
    assert convert_dose("  copper   gluconate ").form == "Cupric Gluconate"


# --- Never guess ---------------------------------------------------------------


def test_hydrate_ambiguity_returns_every_candidate():
    result = convert_dose("Zinc Gluconate", 50)
    assert result.status == "ambiguous"
    assert result.factor is None and result.converted is None
    assert {c.form for c in result.candidates} == {
        "Zinc Gluconate Anhydrous", "Zinc Gluconate Trihydrate",
    }
    assert all(c.converted is not None for c in result.candidates)


@pytest.mark.parametrize("name", [
    "Magnesium Citrate", "Zinc Sulfate", "Ferrous Sulfate", "Tocopheryl Acetate", "Tocopherol",
    "Calcium Citrate", "Ferrous Gluconate",
])
def test_ambiguous_names(name):
    assert convert_dose(name).status == "ambiguous"


def test_multiple_bases_need_a_basis():
    result = convert_dose("Calcium Ascorbate Dihydrate", 1000)
    assert result.status == "ambiguous"
    assert {c.basis for c in result.candidates} == {"calcium", "vitamin C (ascorbic acid)"}
    calcium = convert_dose("Calcium Ascorbate Dihydrate", 1000, basis="calcium")
    assert calcium.status == "known"
    assert calcium.converted == pytest.approx(1000 * 40.078 / 426.34, rel=1e-3)


def test_unknown_form():
    result = convert_dose("Unobtainium Citrate", 10)
    assert result.status == "unknown"
    assert result.factor is None and result.converted is None


def test_unknown_suggests_listed_forms_without_choosing():
    result = convert_dose("Calcium Ascorbate")
    assert result.status == "unknown"
    assert "Calcium Ascorbate Dihydrate" in result.note


@pytest.mark.parametrize("name", [
    "L-Methylfolate", "Sodium Ascorbyl Phosphate", "Mixed Tocopherols",
    "Cyanocobalamin", "Methylcobalamin",
])
def test_no_standard_conversion_says_why(name):
    result = convert_dose(name, 100)
    assert result.status == "unknown"
    assert result.note.startswith("No standard conversion")


def test_wrong_basis_is_unknown():
    assert convert_dose("Zinc Oxide", basis="iron").status == "unknown"


def test_negative_amount_rejected():
    with pytest.raises(ValueError):
        convert_dose("Zinc Oxide", -1)


# --- Data integrity ------------------------------------------------------------


def _raw():
    with open(DOSE_DATA_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_every_conversion_is_cited():
    for item in _raw()["conversions"]:
        assert item.get("source"), item["form"]


def test_ambiguous_candidates_exist():
    forms = set(known_forms())
    for item in _raw()["ambiguous"]:
        for name in item["forms"]:
            assert name in forms, name


def test_no_standard_names_have_no_conversion():
    forms = {f.upper() for f in known_forms()}
    for item in _raw()["no_standard"]:
        assert item["name"].upper() not in forms


def test_every_factor_is_a_fraction_or_cited_convention():
    for item in _raw()["conversions"]:
        factor = convert_dose(item["form"], basis=item["basis"]).factor
        assert factor is not None and factor > 0
        if "convention_factor" not in item or item["convention_factor"] <= 1:
            assert factor <= 1.0, item["form"]


def test_every_source_resolves_to_a_full_reference():
    for item in _raw()["conversions"]:
        assert convert_dose(item["form"], basis=item["basis"]).references, item["form"]


def test_full_reference_is_printed():
    out = str(convert_dose("dl-alpha-Tocopheryl Acetate"))
    assert "[IOM00] Institute of Medicine" in out
    assert "[FCC-ZN] Food Chemicals Codex" in str(convert_dose("Zinc Gluconate"))
    assert "[ODS-F]" in str(convert_dose("L-Methylfolate"))


def test_cobalamins_do_not_answer_with_cobalt():
    """Cobalt content is not vitamin B12 activity; a cobalt figure invites
    reading it as one."""
    for name in ("Cyanocobalamin", "Methylcobalamin"):
        assert convert_dose(name).status == "unknown"
        assert convert_dose(name, basis="cobalt").status == "unknown"
