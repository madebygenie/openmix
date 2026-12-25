"""Tests for reading a raw material's form from its name.

Molar masses in the reference checks are the CRC Handbook values (Lide, D. R.
(ed.), CRC Handbook of Chemistry and Physics, 86th ed., 2005, "Physical
Constants of Inorganic Compounds" and "Physical Constants of Organic
Compounds"), independent of the CIAAW computation the module uses. Tolerance
1e-3 relative: the handbook rounds molar masses to 0.01 g/mol.
"""

import pytest

from openmix.raw_material import _HYDRATE_WATERS, RawMaterialForm, read_form


# ---------------------------------------------------------------------------
# What the name states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name, substance, waters", [
    ("Citric Acid Monohydrate", "Citric Acid", 1),
    ("Sodium Citrate Dihydrate", "Sodium Citrate", 2),
    ("Calcium Citrate Tetrahydrate", "Calcium Citrate", 4),
    ("Magnesium Chloride Hexahydrate", "Magnesium Chloride", 6),
    ("Magnesium Sulfate Heptahydrate", "Magnesium Sulfate", 7),
    ("Trimagnesium Dicitrate Nonahydrate", "Trimagnesium Dicitrate", 9),
    ("Sodium Carbonate Decahydrate", "Sodium Carbonate", 10),
    ("Calcium Sulfate Hemihydrate", "Calcium Sulfate", 0.5),
    ("Sodium Carbonate Sesquihydrate", "Sodium Carbonate", 1.5),
    ("citric acid monohydrate", "citric acid", 1),
])
def test_reads_the_water_count_a_hydrate_name_states(name, substance, waters):
    form = read_form(name)
    assert form.substance == substance
    assert form.waters == waters
    assert form.stated and not form.problem


def test_every_hydrate_word_has_its_own_water_count():
    """The Greek and Latin multipliers of IUPAC Red Book 2005, Table IV."""
    counts = {
        "Hemi": 0.5, "Mono": 1, "Sesqui": 1.5, "Di": 2, "Tri": 3, "Tetra": 4, "Penta": 5,
        "Hexa": 6, "Hepta": 7, "Octa": 8, "Nona": 9, "Deca": 10, "Undeca": 11, "Dodeca": 12,
    }
    assert {word.upper() for word in counts} == set(_HYDRATE_WATERS)
    for word, waters in counts.items():
        assert read_form(f"Sodium Sulfate {word}hydrate").waters == waters


@pytest.mark.parametrize("name, substance, strength, aqueous", [
    ("Sodium Hydroxide (50% solution)", "Sodium Hydroxide", 0.50, False),
    ("Sodium Hydroxide Solution 10%", "Sodium Hydroxide", 0.10, False),
    ("Lactic Acid 88% Food Grade Solution", "Lactic Acid", 0.88, False),
    ("Citric Acid 50% Stock Solution", "Citric Acid", 0.50, False),
    ("NaOH50%", "NaOH", 0.50, False),
    ("Sodium Hydroxide 50% in Water", "Sodium Hydroxide", 0.50, True),
    ("Lactic Acid (88% aq.)", "Lactic Acid", 0.88, True),
    ("Glycolic Acid 70% w/w Aqueous Solution", "Glycolic Acid", 0.70, True),
    ("Glycolic Acid 70%", "Glycolic Acid", 0.70, False),
    ("Sodium Hydroxide in Water (50%)", "Sodium Hydroxide", 0.50, True),
    ("Sodium Hydroxide 50% in Water (w/w)", "Sodium Hydroxide", 0.50, True),
    ("Sodium Hydroxide (50% in DI Water)", "Sodium Hydroxide", 0.50, True),
    ("Sodium Hydroxide (50% in Demineralized Water)", "Sodium Hydroxide", 0.50, True),
    ("Sodium Hydroxide (50% in Deionised Water)", "Sodium Hydroxide", 0.50, True),
    ("Citric Acid (1% in RO Water)", "Citric Acid", 0.01, True),
    ("Citric Acid 1% in Filtered Water", "Citric Acid", 0.01, True),
    ("Citric Acid (1% in Purified Water USP)", "Citric Acid", 0.01, True),
    ("Citric Acid (1% in H2O)", "Citric Acid", 0.01, True),
    ("Citric Acid (1% in Aqua/Water)", "Citric Acid", 0.01, True),
    ("Citric Acid (1% aq. soln.)", "Citric Acid", 0.01, True),
    ("Citric Acid (.5% solution)", "Citric Acid", 0.005, False),
    ("Citric Acid .5%", "Citric Acid", 0.005, False),
    ("Citric Acid (0,5% solution)", "Citric Acid", 0.005, False),
])
def test_reads_a_stated_strength_and_whether_the_carrier_is_water(name, substance, strength, aqueous):
    form = read_form(name)
    assert form.substance == substance
    assert form.strength == pytest.approx(strength)
    assert form.aqueous is aqueous
    assert form.stated and not form.problem


def test_anhydrous_is_stated_and_changes_nothing():
    form = read_form("Citric Acid, Anhydrous")
    assert form.substance == "Citric Acid"
    assert form.stated and form.waters == 0 and form.strength is None


@pytest.mark.parametrize("name", [
    "Citric Acid", "Hydrated Silica", "Carbohydrate Complex", "Sodium Hyaluronate",
    "PEG-40 Hydrogenated Castor Oil", "Tocopherol in Sunflower Oil",
])
def test_a_name_that_states_no_form_is_read_as_written(name):
    form = read_form(name)
    assert not form.stated
    assert form.substance == name


@pytest.mark.parametrize("name, problem", [
    ("Sodium Citrate Hydrate", "hydrate"),
    ("Sodium Lactate Solution", "strength"),
    ("Sodium Hydroxide in Water", "strength"),
    ("Glycolic Acid 70% (35% solution)", "more than one strength"),
    ("Glycolic Acid 170%", "strength"),
    ("Sodium Citrate Dihydrate Monohydrate", "more than one hydrate"),
    ("Sodium Citrate Anhydrous Dihydrate", "both anhydrous and a hydrate"),
    ("Lactic Acid (>30%)", "limit or a range"),
    ("Lactic Acid 85-90%", "limit or a range"),
    ("Lactic Acid min. 88%", "limit or a range"),
    ("Lactic Acid (88% min.)", "limit or a range"),
    ("Lactic Acid ~88%", "limit or a range"),
    ("Lactic Acid (\u226550% solution)", "limit or a range"),
    ("Lactic Acid (50%+ solution)", "limit or a range"),
    ("Lactic Acid (\u224850% solution)", "limit or a range"),
    ("Lactic Acid (50 \u00b1 2% solution)", "limit or a range"),
    ("Lactic Acid (ca. 50% solution)", "limit or a range"),
    ("Lactic Acid (\u00a750% solution)", "\u00a7"),
    ("Lactic Acid (50% w/v)", "by volume"),
    ("Lactic Acid 1.2.5% Solution", "strength"),
    ("Sodium Lactate in 40% Water", "carrier's share"),
    ("Salicylic Acid (20% TEA solution)", "TEA"),
    ("Salicylic Acid (20% Alcohol Solution)", "Alcohol"),
    ("Salicylic Acid 20% Alcoholic Solution", "Alcoholic"),
    ("Tocopherol 10% Oil Solution", "Oil"),
    ("Citric Acid (1% in Rose Water)", "Rose Water"),
    ("Citric Acid (1% in Water and Glycerin)", "Water and Glycerin"),
    ("Tocopherol (70% in Soybean Oil)", "Soybean Oil"),
    ("Lactic Acid (30% in Sodium Lactate)", "Sodium Lactate"),
    ("Salicylic Acid Solution (20% in Alcohol)", "Alcohol"),
])
def test_a_form_it_cannot_read_says_why_instead_of_guessing(name, problem):
    form = read_form(name)
    assert form.stated
    assert problem in form.problem
    assert form.strength is None and form.waters == 0


@pytest.mark.parametrize("name, substance, carrier", [
    ("Lactic Acid (30% in Sodium Lactate)", "Lactic Acid", "Sodium Lactate"),
    ("Salicylic Acid (20% Alcohol Solution)", "Salicylic Acid", "Alcohol"),
    ("Salicylic Acid (20% TEA solution)", "Salicylic Acid", "TEA"),
    ("Menthol Solution (10% in Alcohol)", "Menthol", "Alcohol"),
])
def test_a_carrier_other_than_water_is_named_and_outranks_solution(name, substance, carrier):
    form = read_form(name)
    assert (form.substance, form.carrier, form.aqueous) == (substance, carrier, False)


# ---------------------------------------------------------------------------
# What a dose of it delivers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name, formula, anhydrous, hydrate", [
    ("Citric Acid Monohydrate", "C6H8O7", 192.12, 210.14),
    ("Sodium Citrate Dihydrate", "C6H5Na3O7", 258.07, 294.10),
    ("Magnesium Chloride Hexahydrate", "MgCl2", 95.21, 203.30),
])
def test_a_hydrate_delivers_its_anhydrous_share_and_the_rest_is_water(name, formula, anhydrous, hydrate):
    split = read_form(name).split(10.0, formula)
    assert split.substance_pct == pytest.approx(10.0 * anhydrous / hydrate, rel=1e-3)
    assert split.hydrate_water_pct == pytest.approx(10.0 * (1 - anhydrous / hydrate), rel=1e-3)
    assert split.carrier_water_pct == 0
    assert split.substance_pct + split.water_pct == pytest.approx(10.0)


def test_an_aqueous_solution_delivers_its_strength_and_the_rest_is_water():
    split = read_form("Sodium Hydroxide (50% in Water)").split(1.0, "NaOH")
    assert split.substance_pct == pytest.approx(0.5)
    assert split.carrier_water_pct == pytest.approx(0.5)
    assert split.unstated_pct == 0


def test_solution_alone_says_it_is_dissolved_and_not_in_what():
    form = read_form("Sodium Hydroxide (50% solution)")
    assert form.solution and not form.aqueous
    split = form.split(1.0, "NaOH")
    assert split.carrier_water_pct == 0
    assert split.unstated_pct == pytest.approx(0.5)


def test_a_strength_with_no_stated_carrier_leaves_the_rest_uncounted():
    split = read_form("Glycolic Acid 70%").split(10.0, "C2H4O3")
    assert split.substance_pct == pytest.approx(7.0)
    assert split.water_pct == 0
    assert split.unstated_pct == pytest.approx(3.0)


def test_a_hydrate_at_a_stated_strength_takes_both():
    """The strength is of the substance as named, hydrate water included."""
    split = read_form("Sodium Citrate Dihydrate (30% in Water)").split(10.0, "C6H5Na3O7")
    share = 258.07 / 294.10
    assert split.substance_pct == pytest.approx(3.0 * share, rel=1e-3)
    assert split.hydrate_water_pct == pytest.approx(3.0 * (1 - share), rel=1e-3)
    assert split.carrier_water_pct == pytest.approx(7.0)


def test_a_bare_name_delivers_the_whole_dose():
    split = read_form("Citric Acid").split(2.0, "C6H8O7")
    assert split.substance_pct == 2.0 and split.water_pct == 0


def test_splitting_a_form_it_could_not_read_is_an_error():
    with pytest.raises(ValueError, match="hydrate"):
        read_form("Sodium Citrate Hydrate").split(1.0, "C6H5Na3O7")


def test_the_form_is_a_plain_value():
    assert read_form("Citric Acid Monohydrate") == RawMaterialForm(
        name="Citric Acid Monohydrate", substance="Citric Acid", waters=1, stated=True,
    )
