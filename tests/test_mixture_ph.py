"""Tests for the mixture pH solver (charge balance).

Reference values are measured pH of published standard and buffer solutions.
Each group states its tolerance and why.
"""

import math

import pytest

from openmix import Formula
from openmix.mixture_ph import (
    AcidBaseSpecies,
    DAVIES_MAX_IONIC_STRENGTH,
    PKW_25C,
    UNMODELLED_BASE_MAX_SHIFT,
    _PLAUSIBLE_BASE,
    _davies_log_gamma_unit,
    check_declared_ph,
    equilibrium_ph,
    load_species,
    solve_ph,
)

S = load_species()


def _kh2_citrate() -> AcidBaseSpecies:
    citric = S["CITRIC ACID"]
    return AcidBaseSpecies(
        name="Potassium Dihydrogen Citrate", formula="C6H7KO7",
        pkas=citric.pkas, spectators=(1,),
    )


# ---------------------------------------------------------------------------
# NBS/NIST standard buffers: Staples, B. R.; Bates, R. G., J. Res. Natl. Bur.
# Stand. 73A, 37-41 (1969), pH(S) at 25 C, molal compositions: the phosphates
# from Table 1, potassium dihydrogen citrate from Table 3, carbonate from Table 4.
#
# Tolerance 0.05 pH. The standards carry an assigned uncertainty of 0.005; the
# CRC pKa values are rounded to 0.01; the rest of the budget is the Davies
# equation, a one-parameter activity model that is not exact at I = 0.1 for the
# divalent and trivalent ions these buffers contain. Worst case observed: 0.024.
# ---------------------------------------------------------------------------

STANDARDS_TOLERANCE = 0.05

NBS_STANDARDS = [
    ("0.05 m KH2 citrate", lambda: [(_kh2_citrate(), 0.05)], 3.776),
    (
        "0.025 m KH2PO4 + 0.025 m Na2HPO4",
        lambda: [(S["POTASSIUM PHOSPHATE"], 0.025), (S["DISODIUM PHOSPHATE"], 0.025)],
        6.865,
    ),
    (
        "0.008695 m KH2PO4 + 0.03043 m Na2HPO4",
        lambda: [(S["POTASSIUM PHOSPHATE"], 0.008695), (S["DISODIUM PHOSPHATE"], 0.03043)],
        7.413,
    ),
    (
        "0.025 m NaHCO3 + 0.025 m Na2CO3",
        lambda: [(S["SODIUM BICARBONATE"], 0.025), (S["SODIUM CARBONATE"], 0.025)],
        10.012,
    ),
]


@pytest.mark.parametrize("label, systems, reference", NBS_STANDARDS, ids=[s[0] for s in NBS_STANDARDS])
def test_davies_reproduces_nbs_standards(label, systems, reference):
    assert equilibrium_ph(systems(), "davies").ph == pytest.approx(reference, abs=STANDARDS_TOLERANCE)


@pytest.mark.parametrize("label, systems, reference", NBS_STANDARDS, ids=[s[0] for s in NBS_STANDARDS])
def test_ideal_reads_above_anionic_standards(label, systems, reference):
    """On these four acid/anion standards the ideal value reads above both the
    measured and the Davies value. (Davies itself reads slightly low on two of
    them, by up to 0.007, inside the 0.05 tolerance.)"""
    ideal = equilibrium_ph(systems(), "ideal").ph
    assert ideal > reference
    assert ideal > equilibrium_ph(systems(), "davies").ph


# ---------------------------------------------------------------------------
# McIlvaine citrate-phosphate buffer: McIlvaine, T. C., J. Biol. Chem. 49,
# 183-186 (1921). x mL 0.2 M Na2HPO4 + (20 - x) mL 0.1 M citric acid.
#
# A 1921 hydrogen-electrode table at room temperature, given to 0.1 pH, whose
# ionic strength climbs to 0.58 (past the Davies range). On this table the
# solver reads high on every row, by 0.03 to 0.20, consistent with sodium ion
# pairing to citrate and phosphate, which Davies does not model. Two assertions:
# agreement within 0.25 (a regression pin set just above the observed 0.20),
# and the sign on every row. The sign is a property of this table, not a
# general one: Davies reads slightly low on two of the NBS standards above.
# ---------------------------------------------------------------------------

MCILVAINE = [
    (2.2, 0.40), (2.4, 1.24), (2.6, 2.18), (2.8, 3.17), (3.0, 4.11), (3.2, 4.94),
    (3.4, 5.70), (3.6, 6.44), (3.8, 7.10), (4.0, 7.71), (4.2, 8.28), (4.4, 8.82),
    (4.6, 9.35), (4.8, 9.86), (5.0, 10.30), (5.2, 10.72), (5.4, 11.15), (5.6, 11.60),
    (5.8, 12.09), (6.0, 12.63), (6.2, 13.22), (6.4, 13.85), (6.6, 14.55), (6.8, 15.45),
    (7.0, 16.47), (7.2, 17.39), (7.4, 18.17), (7.6, 18.73), (7.8, 19.15), (8.0, 19.45),
]


@pytest.mark.parametrize("table_ph, phosphate_ml", MCILVAINE)
def test_mcilvaine_table(table_ph, phosphate_ml):
    # Molarity is taken as molality: at 0.2 M the difference is about 1%,
    # under 0.005 pH.
    systems = [
        (S["DISODIUM PHOSPHATE"], 0.2 * phosphate_ml / 20.0),
        (S["CITRIC ACID"], 0.1 * (20.0 - phosphate_ml) / 20.0),
    ]
    computed = equilibrium_ph(systems, "davies").ph
    assert computed == pytest.approx(table_ph, abs=0.25)
    assert computed > table_ph


# ---------------------------------------------------------------------------
# Equimolal ammonia and ammonium chloride at 25 C: Bates, R. G.; Pinching,
# G. D., J. Res. Natl. Bur. Stand. 42, 419-430 (1949), Table 2. (molality,
# cell voltage) for the cell Pt; H2, buffer, AgCl, Ag.
#
# The cell measures -log(a(H+) gamma(Cl-)), equation 10 of the paper, so the
# comparison needs no assumption about a single ion's activity beyond the one
# the solver makes. The constants are Table 1's; the last term is the paper's
# correction for dissolved silver chloride, 0.0015 to 0.0020 at 25 C.
#
# The solver's ammonium pKa comes from the same paper, so at low molality the
# agreement is built in. What the test measures is the Davies equation in an
# amine buffer, where it reads LOW: by 0.003 at 0.009 m to 0.026 at 0.108 m.
# ---------------------------------------------------------------------------

AMMONIA_CELLS = [
    (0.10773, 0.84090), (0.09635, 0.84321), (0.08613, 0.84548), (0.07620, 0.84817),
    (0.06499, 0.85139), (0.05463, 0.85514), (0.04354, 0.86004), (0.04272, 0.86053),
    (0.03372, 0.86559), (0.03301, 0.86613), (0.03017, 0.86798), (0.02540, 0.87180),
    (0.02124, 0.87585), (0.02069, 0.87625), (0.017015, 0.88077), (0.015834, 0.88243),
    (0.012598, 0.88755), (0.011842, 0.88897), (0.008569, 0.89649),
]


@pytest.mark.parametrize("molality, voltage", AMMONIA_CELLS)
def test_ammonia_buffers_against_the_measured_cell(molality, voltage):
    measured = (voltage - 0.22245) / 0.0591546 + math.log10(molality) + 0.0018
    eq = equilibrium_ph([(S["AMMONIA"], molality), (S["AMMONIUM CHLORIDE"], molality)], "davies")
    computed = eq.ph + _davies_log_gamma_unit(eq.ionic_strength)
    assert -0.03 < computed - measured < 0


# ---------------------------------------------------------------------------
# Saturated solutions, against the Merck Index: salicylic acid pH 2.4 (14th
# ed., 2006, p. 1438, no temperature given) and benzoic acid pH 2.8 at 25 C
# (15th ed., 2013, p. 192), each given to one decimal, so each stands for an
# interval 0.05 either side.
#
# Computed: salicylic 2.44, inside its interval. Benzoic 2.88, 0.08 above the
# stated value and 0.03 outside its interval. The gap is not explained; the
# tests record each computed value against its reference rather than hide the
# benzoic gap inside a wide tolerance. The README quotes these numbers.
# ---------------------------------------------------------------------------


def test_saturated_salicylic_acid_within_reference_rounding():
    computed = solve_ph([("Water", 98.0), ("Salicylic Acid", 2.0)]).ph
    assert 2.35 <= computed <= 2.45


def test_saturated_benzoic_acid_reads_above_reference():
    computed = solve_ph([("Water", 98.0), ("Benzoic Acid", 2.0)]).ph
    assert computed - 2.8 == pytest.approx(0.08, abs=0.01)


def test_dose_above_saturation_does_not_lower_ph():
    """Undissolved acid holds no charge, so doubling a dose past saturation
    leaves the pH where it was."""
    one = solve_ph([("Water", 99.0), ("Salicylic Acid", 1.0)]).ph
    two = solve_ph([("Water", 98.0), ("Salicylic Acid", 2.0)]).ph
    assert two == pytest.approx(one, abs=0.01)


def test_salt_shares_its_acid_solubility():
    assert S["SODIUM BENZOATE"].intrinsic_solubility == pytest.approx(
        S["BENZOIC ACID"].intrinsic_solubility,
    )


@pytest.mark.parametrize("acid, salt, base", [
    ("Salicylic Acid", "Sodium Salicylate", "Sodium Hydroxide"),
    ("Benzoic Acid", "Sodium Benzoate", "Sodium Hydroxide"),
    ("Sorbic Acid", "Potassium Sorbate", "Potassium Hydroxide"),
])
def test_acid_and_its_salt_share_one_solubility_limit(acid, salt, base):
    """The same chemistry written as acid + salt or as acid + strong base must
    solve the same: the pool dissolves to one limit, not one per row."""
    salt_moles = 0.5 / S[salt.upper()].molar_mass
    as_salt = [("Water", 97.5), (acid, 2.0), (salt, 0.5)]
    as_base = [("Water", 97.5),
               (acid, 2.0 + salt_moles * S[acid.upper()].molar_mass),
               (base, salt_moles * S[base.upper()].molar_mass)]
    assert solve_ph(as_salt).ph == pytest.approx(solve_ph(as_base).ph, abs=1e-6)


def test_one_acid_on_two_rows_is_one_pool():
    split = solve_ph([("Water", 97.0), ("Salicylic Acid", 1.5), ("Salicylic Acid", 1.5)])
    single = solve_ph([("Water", 97.0), ("Salicylic Acid", 3.0)])
    assert split.ph == pytest.approx(single.ph, abs=1e-6)


def test_rows_disagreeing_on_a_shared_ladder_are_rejected():
    rogue = AcidBaseSpecies(name="Rogue Lactate", formula="C3H5NaO3", pkas=(3.0,),
                            spectators=(1,), acid_system="Lactic Acid")
    with pytest.raises(ValueError):
        equilibrium_ph([(S["LACTIC ACID"], 0.1), (rogue, 0.1)])


# ---------------------------------------------------------------------------
# Analytic limits of the ideal model (exact, so tight tolerances)
# ---------------------------------------------------------------------------


def test_weak_acid_matches_exact_quadratic():
    ka = 10 ** -S["ACETIC ACID"].pkas[0]
    c = 0.1
    hydrogen = (-ka + math.sqrt(ka * ka + 4 * ka * c)) / 2
    computed = equilibrium_ph([(S["ACETIC ACID"], c)], "ideal").ph
    assert computed == pytest.approx(-math.log10(hydrogen), abs=1e-4)


def test_equimolal_buffer_sits_at_pka():
    systems = [(S["ACETIC ACID"], 0.1), (S["SODIUM ACETATE"], 0.1)]
    assert equilibrium_ph(systems, "ideal").ph == pytest.approx(4.756, abs=1e-3)


def test_strong_base():
    assert equilibrium_ph([(S["SODIUM HYDROXIDE"], 0.01)], "ideal").ph == pytest.approx(
        PKW_25C - 2, abs=1e-4,
    )


def test_davies_approaches_ideal_at_infinite_dilution():
    systems = [(S["ACETIC ACID"], 1e-5), (S["SODIUM ACETATE"], 1e-5)]
    assert equilibrium_ph(systems, "davies").ph == pytest.approx(
        equilibrium_ph(systems, "ideal").ph, abs=2e-3,
    )


def test_amine_buffer_activity_shift_runs_upward():
    """For BH+ -> B the conditional pKa rises with ionic strength (2z - 1 > 0),
    the opposite of a carboxylic buffer."""
    systems = [(S["TROMETHAMINE"], 0.05), (S["HYDROCHLORIC ACID"], 0.025)]
    assert equilibrium_ph(systems, "davies").ph > equilibrium_ph(systems, "ideal").ph


# ---------------------------------------------------------------------------
# Monotonicity: the properties the upper bound rests on
# ---------------------------------------------------------------------------


def test_more_acid_never_raises_ph():
    base = [("Water", 90.0), ("Lactic Acid", 2.0), ("Sodium Lactate", 2.0)]
    more = [("Water", 89.0), ("Lactic Acid", 3.0), ("Sodium Lactate", 2.0)]
    assert solve_ph(more).ph < solve_ph(base).ph


@pytest.mark.parametrize("shift", [0.1, 0.5])
def test_higher_pka_raises_ph_for_acid_and_base(shift):
    """Why the data file takes the highest well-sourced pKa."""
    lactic = S["LACTIC ACID"]
    weaker = AcidBaseSpecies(name="weaker", formula=lactic.formula,
                             pkas=tuple(p + shift for p in lactic.pkas))
    salt = S["SODIUM LACTATE"]
    stronger_base = AcidBaseSpecies(name="stronger", formula=salt.formula,
                                    pkas=tuple(p + shift for p in salt.pkas), spectators=(1,))
    assert equilibrium_ph([(weaker, 0.2)]).ph > equilibrium_ph([(lactic, 0.2)]).ph
    assert equilibrium_ph([(lactic, 0.2), (stronger_base, 0.1)]).ph > equilibrium_ph(
        [(lactic, 0.2), (salt, 0.1)],
    ).ph


# ---------------------------------------------------------------------------
# The asymmetry: open acid ledger, closed base ledger
# ---------------------------------------------------------------------------

BUFFER = [("Water", 90.0), ("Lactic Acid", 2.0), ("Sodium Lactate", 2.0)]


def test_unmodelled_acid_is_ignored():
    """Tartaric acid is deliberately absent from the table. It can only lower
    the true pH, so the solve proceeds and the result stays an upper bound."""
    with_acid = solve_ph([*BUFFER, ("Tartaric Acid", 1.0)])
    assert with_acid.solved
    assert with_acid.ph == pytest.approx(solve_ph(BUFFER).ph)


def test_unmodelled_base_blocks():
    result = solve_ph([*BUFFER, ("Sodium Gluconate", 1.0)])
    assert not result.solved
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == ("Sodium Gluconate",)
    assert result.ph is None


def test_assume_inert_unblocks_and_is_reported():
    result = solve_ph([*BUFFER, ("Xanthan Gum", 0.5)], assume_inert=["xanthan gum"])
    assert result.solved
    assert result.assumed_inert == ("Xanthan Gum",)


def test_trace_unmodelled_base_is_bounded():
    result = solve_ph([*BUFFER, ("Palmitoyl Tripeptide-1", 0.0001)])
    assert result.solved
    assert result.bounded_unknowns == ("Palmitoyl Tripeptide-1",)


def test_bound_threshold_is_the_standards_tolerance():
    assert UNMODELLED_BASE_MAX_SHIFT == STANDARDS_TOLERANCE


@pytest.mark.parametrize("name", [
    "Xanthan Gum", "Sodium Hyaluronate", "Disodium EDTA", "Aminomethyl Propanol",
    "Betaine", "Hydrolyzed Wheat Protein", "Zinc Oxide", "Glycine", "Sodium PCA",
    # amine-salt prefixes, choline and other acid salts
    "TEA-Salicylate", "TEA-Cocoyl Glutamate", "DEA-Cetyl Phosphate", "Dimethyl MEA",
    "AMP-Acrylates Copolymer", "Trolamine Salicylate", "Choline Bitartrate",
    "Choline Chloride", "Chlorhexidine Digluconate",
    # zwitterions and nitrogen bases
    "Taurine", "Theanine", "Tryptophan", "Tyrosine", "Methionine", "Carnosine",
    "Ergothioneine", "Niacin", "Pyridoxine", "Hydroxyethyl Urea",
    # proteins, hydrolysates and anionic polysaccharides
    "Hydrolyzed Collagen", "Gelatin", "Keratin", "Whey Protein", "Pectin",
    "Acacia Senegal Gum",
])
def test_plausible_bases_are_caught(name):
    assert solve_ph([*BUFFER, (name, 1.0)]).reason == "unmodelled_base"


@pytest.mark.parametrize("name", [
    "Glycerin", "Phenoxyethanol", "Glycine Soja (Soybean) Oil", "Cetearyl Alcohol",
    "Dimethicone", "Panthenol", "Caprylyl Glycol",
    "Camellia Sinensis (Tea) Leaf Extract", "Hydrogenated Polyisobutene",
    "Tocopheryl Acetate", "Ethylhexyl Salicylate",
])
def test_non_bases_pass(name):
    assert solve_ph([*BUFFER, (name, 1.0)]).solved


def test_salt_of_an_unmodelled_acid_blocks_rather_than_reads_low():
    """TEA-salicylate is a salt: ignoring it read 2.37 where modelling it as
    triethanolamine + salicylic acid gives 4.28, a false "unreachable"."""
    check = check_declared_ph([("Water", 89.5), ("TEA-Salicylate", 10.0),
                               ("Citric Acid", 0.5)], 4.3)
    assert check.verdict == "unsolved"
    assert check.solution.blocked_by == ("TEA-Salicylate",)


def test_urea_is_modelled_as_a_very_weak_base():
    acid = [("Water", 90.0), ("Glycolic Acid", 10.0)]
    with_urea = [("Water", 85.0), ("Glycolic Acid", 10.0), ("Urea", 5.0)]
    result = solve_ph(with_urea)
    assert "Urea" in result.species
    assert result.ph > solve_ph(acid).ph


def test_oil_phase_acid_skipped_but_oil_phase_base_counted():
    acid_in_oil = solve_ph([("Water", 90.0), ("Sodium Lactate", 2.0),
                            ("Lactic Acid", 2.0, "Oil Phase")])
    assert "Lactic Acid" not in acid_in_oil.species
    assert any("oil phase" in w for w in acid_in_oil.warnings)

    base_in_oil = solve_ph([("Water", 90.0), ("Lactic Acid", 2.0),
                            ("Sodium Lactate", 2.0, "Oil Phase")])
    assert "Sodium Lactate" in base_in_oil.species


def test_cosolvent_warning():
    result = solve_ph([*BUFFER, ("Propanediol", 5.0)])
    assert any("cosolvent" in w for w in result.warnings)


def test_high_ionic_strength_warning():
    result = solve_ph([("Water", 80.0), ("Sodium Citrate", 15.0), ("Citric Acid", 5.0)])
    assert result.ionic_strength > DAVIES_MAX_IONIC_STRENGTH
    assert any("Davies range" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_refuses_without_water():
    assert solve_ph([("Squalane", 98.0), ("Citric Acid", 2.0)]).reason == "no_water"


def test_refuses_without_modelled_species():
    assert solve_ph([("Water", 95.0), ("Glycerin", 5.0)]).reason == "no_modelled_species"


def test_refuses_outside_ph_scale():
    assert solve_ph([("Water", 80.0), ("Sodium Hydroxide", 20.0)]).reason == "out_of_range"


def test_unsolved_result_prints_reason():
    assert "unmodelled base" in str(solve_ph([*BUFFER, ("Sodium Gluconate", 1.0)]))


# ---------------------------------------------------------------------------
# Declared pH reachability
# ---------------------------------------------------------------------------

# A textbook leave-on glycolic acid toner with no neutraliser.
TONER = Formula(
    name="Glycolic toner",
    ingredients=[("Water", 91.0), ("Glycolic Acid", 8.0), ("Phenoxyethanol", 1.0)],
    target_ph=3.8,
)


def test_unreachable_declared_ph():
    check = check_declared_ph(TONER)
    assert check.verdict == "unreachable"
    assert check.reachable is False
    assert check.bound_ph < 3.8 - check.tolerance
    assert "UNREACHABLE" in str(check)


def test_base_to_reach_lands_on_the_declared_ph():
    check = check_declared_ph(TONER)
    dose = check.base_to_reach
    assert dose is not None and 0 < dose < 5
    fixed = [("Water", 91.0 - dose), ("Glycolic Acid", 8.0), ("Phenoxyethanol", 1.0),
             ("Sodium Hydroxide", dose)]
    assert solve_ph(fixed).ph == pytest.approx(3.8, abs=0.01)


def test_consistent_declared_ph():
    computed = solve_ph(TONER).ph
    check = check_declared_ph(TONER, computed + 0.2)
    assert check.verdict == "consistent"
    assert check.reachable is True


def test_lower_declared_ph_needs_acid_and_is_not_a_finding():
    check = check_declared_ph(BUFFER, 2.5)
    assert check.verdict == "needs_acid"
    assert check.reachable is True


def test_unsolved_declared_ph():
    check = check_declared_ph([*BUFFER, ("Sodium Gluconate", 1.0)], 4.0)
    assert check.verdict == "unsolved"
    assert check.reachable is None


QS_SERUM = [("Water", 90.0), ("Lactic Acid", 5.0), ("Glycerin", 5.0)]


def test_base_at_zero_percent_means_adjusted_not_unreachable():
    """Listing sodium hydroxide at 0% is how a sheet writes q.s. to pH."""
    check = check_declared_ph([*QS_SERUM, ("Sodium Hydroxide", 0.0)], 4.0)
    assert check.verdict == "adjusted"
    assert check.reachable is None
    assert check.solution.adjusted_by == ("Sodium Hydroxide",)
    assert check.base == "Sodium Hydroxide"
    assert check.base_to_reach is not None and check.base_to_reach > 0
    assert "not assessable" in str(check)


def test_qs_label_with_a_number_is_an_adjuster():
    check = check_declared_ph([*QS_SERUM, ("Sodium Hydroxide q.s. to pH 4.0", 0.8)], 4.0)
    assert check.verdict == "adjusted"
    assert "Sodium Hydroxide q.s. to pH 4.0" in check.solution.adjusted_by


def test_modelled_amine_at_zero_percent_is_the_adjuster():
    check = check_declared_ph([*QS_SERUM, ("Arginine", 0.0)], 4.0)
    assert check.verdict == "adjusted"
    assert check.base == "Arginine"


def test_unmodelled_base_at_zero_percent_is_adjusted_without_a_dose():
    check = check_declared_ph([*QS_SERUM, ("Aminomethyl Propanol", 0.0)], 4.0)
    assert check.verdict == "adjusted"
    assert check.base_to_reach is None


def test_free_acid_at_qs_changes_nothing():
    check = check_declared_ph([*TONER.ingredients, ("Citric Acid", 0.0)], 3.8)
    assert check.verdict == "unreachable"


def test_water_qs_still_counts_as_water():
    assert solve_ph([("Water q.s.", 91.0), ("Glycolic Acid", 8.0),
                     ("Phenoxyethanol", 1.0)]).ph == pytest.approx(solve_ph(TONER).ph)


def test_high_ionic_strength_verdict_uses_the_higher_model():
    formula = [("Water", 80.0), ("Sodium Citrate", 15.0), ("Citric Acid", 5.0)]
    check = check_declared_ph(formula, 9.0)
    ideal = solve_ph(formula, activity="ideal").ph
    assert check.bound_ph == pytest.approx(max(check.solution.ph, ideal))


def test_declared_ph_required():
    with pytest.raises(ValueError):
        check_declared_ph(BUFFER)


def test_base_must_be_modelled_base():
    with pytest.raises(ValueError):
        check_declared_ph(TONER, base="Citric Acid")


def test_custom_base():
    check = check_declared_ph(TONER, base="Triethanolamine")
    assert check.base == "Triethanolamine"
    assert check.base_to_reach is not None


# ---------------------------------------------------------------------------
# Data file integrity
# ---------------------------------------------------------------------------


def test_every_weak_system_cites_its_pka():
    for species in set(S.values()):
        if species.pkas:
            assert species.source, species.name


def test_every_solubility_is_cited():
    for species in set(S.values()):
        if species.solubility_g_per_l is not None:
            assert species.solubility_source, species.name


def test_base_equivalents_within_ladder():
    for species in set(S.values()):
        if species.pkas:
            assert -1 <= species.base_equivalents <= len(species.pkas), species.name


def test_molar_masses_from_formula():
    assert S["CITRIC ACID"].molar_mass == pytest.approx(192.12, abs=0.01)
    assert S["SODIUM CITRATE"].molar_mass == pytest.approx(258.07, abs=0.01)


def test_aliases_resolve_to_the_same_species():
    assert S["NICOTINAMIDE"] is S["NIACINAMIDE"]
    assert S["TRISODIUM CITRATE"] is S["SODIUM CITRATE"]


def test_salt_inherits_its_acid_ladder():
    assert S["SODIUM CITRATE"].pkas == S["CITRIC ACID"].pkas
    assert S["SODIUM CITRATE"].source == S["CITRIC ACID"].source


def test_invalid_species_rejected():
    with pytest.raises(ValueError):
        AcidBaseSpecies(name="bad", formula="C2H4O2", pkas=(5.0, 3.0))
    with pytest.raises(ValueError):
        AcidBaseSpecies(name="bad", formula="NaOH", spectators=(1,), solubility_g_per_l=1.0)


# ---------------------------------------------------------------------------
# What counts as water
# ---------------------------------------------------------------------------

GLYCOLIC_IN_WATER = [("Water", 90.0), ("Glycolic Acid", 5.0), ("Glycerin", 5.0)]


@pytest.mark.parametrize("name", ["Aqua/Water/Eau", "Water (Aqua)", "Aqua", "Eau"])
def test_water_spellings_count_as_water(name):
    renamed = [(name, 90.0), *GLYCOLIC_IN_WATER[1:]]
    assert solve_ph(renamed).ph == pytest.approx(solve_ph(GLYCOLIC_IN_WATER).ph)
    assert not any("counted as water" in w for w in solve_ph(renamed).warnings)


@pytest.mark.parametrize("carrier", [
    "Hamamelis Virginiana (Witch Hazel) Water",
    "Rosa Damascena Flower Water",
    "Aloe Barbadensis Leaf Juice",
])
def test_botanical_waters_count_as_water_with_a_caveat(carrier):
    """Leaving an 80% hydrosol out of the water inflated every molality and
    read the pH 0.48 low."""
    result = solve_ph([("Water", 10.0), (carrier, 80.0), *GLYCOLIC_IN_WATER[1:]])
    assert result.ph == pytest.approx(solve_ph(GLYCOLIC_IN_WATER).ph)
    assert any(f"counted as water: {carrier}" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Tolerance and the bounded-unknown shift
# ---------------------------------------------------------------------------


def test_unreachable_text_states_the_tolerance():
    assert "more than the 0.5 tolerance below it" in str(check_declared_ph(TONER))


def test_tolerance_decides_the_verdict():
    declared = solve_ph(TONER).ph + 0.3
    assert check_declared_ph(TONER, declared).verdict == "consistent"
    assert check_declared_ph(TONER, declared, tolerance=0.1).verdict == "unreachable"


def test_bounded_unknown_shift_is_added_to_the_bound():
    formula = [*BUFFER, ("Palmitoyl Tripeptide-1", 0.0001)]
    check = check_declared_ph(formula, 3.0)
    shift = check.solution.unknown_base_shift
    assert 0 < shift <= UNMODELLED_BASE_MAX_SHIFT
    assert check.bound_ph == pytest.approx(check.solution.ph + shift)


def test_pka_tables_agree_where_they_overlap():
    """knowledge/pka.py (Henderson-Hasselbalch observations) and the solver
    read separate tables; a shared ingredient must carry one ladder."""
    from openmix.knowledge.pka import load_pka_data

    shared = [(name, entry) for name, entry in load_pka_data().items() if name in S]
    assert shared
    for name, entry in shared:
        assert tuple(entry.pka) == S[name].pkas, name


def test_rule_one_keeps_the_higher_published_pka():
    """Lower published alternatives are recorded in the notes, not used."""
    assert S["SORBIC ACID"].pkas == (4.76,)
    assert S["ARGININE"].pkas == (2.18, 9.09, 13.8)


# ---------------------------------------------------------------------------
# Raw materials read as sold (openmix.raw_material). A hydrate or a stated
# strength is converted to the substance it delivers, and the water it carries
# joins the water phase. Each case is checked against the same formula written
# on an active, anhydrous basis, so the expected pH needs no reference value.
# ---------------------------------------------------------------------------


def _anhydrous_share(formula: str, waters: float) -> float:
    from openmix.knowledge.atomic_weights import molar_mass

    anhydrous = molar_mass(formula)
    return anhydrous / (anhydrous + waters * molar_mass("H2O"))


def test_a_salt_named_as_its_hydrate_is_modelled_not_blocked():
    """Sodium citrate is usually sold as the dihydrate, and under that name it
    blocked the solve as an unmodelled base."""
    share = _anhydrous_share("C6H5Na3O7", 2)
    as_sold = solve_ph([("Water", 95.0), ("Citric Acid", 1.0), ("Sodium Citrate Dihydrate", 4.0)])
    active = solve_ph([
        ("Water", 95.0 + 4.0 * (1 - share)), ("Citric Acid", 1.0), ("Sodium Citrate", 4.0 * share),
    ])
    assert as_sold.solved
    assert as_sold.ph == pytest.approx(active.ph, abs=1e-9)
    assert as_sold.water_phase_pct == pytest.approx(95.0 + 4.0 * (1 - share))
    assert as_sold.carried_water_pct == pytest.approx(4.0 * (1 - share))


def test_an_acid_named_as_its_hydrate_delivers_its_anhydrous_share():
    share = _anhydrous_share("C6H8O7", 1)
    as_sold = solve_ph([("Water", 98.0), ("Citric Acid Monohydrate", 2.0)])
    active = solve_ph([("Water", 98.0 + 2.0 * (1 - share)), ("Citric Acid", 2.0 * share)])
    assert as_sold.ph == pytest.approx(active.ph, abs=1e-9)
    assert any(r.startswith("Citric Acid Monohydrate 2%") for r in as_sold.read_as)
    assert "Read as sold" in str(as_sold)


def test_an_aqueous_solution_delivers_its_strength_and_its_water():
    """Sodium hydroxide named as a 50% solution blocked the solve."""
    as_sold = solve_ph([
        ("Water", 89.0), ("Glycolic Acid", 10.0), ("Sodium Hydroxide (50% solution)", 1.0),
    ])
    active = solve_ph([("Water", 89.5), ("Glycolic Acid", 10.0), ("Sodium Hydroxide", 0.5)])
    assert as_sold.solved
    assert as_sold.ph == pytest.approx(active.ph, abs=1e-9)


def test_an_acid_without_its_carrier_is_read_with_the_rest_as_water():
    """Water is the reading that keeps the computed pH an upper bound."""
    result = solve_ph([("Water", 90.0), ("Glycolic Acid 70%", 10.0)])
    assert result.ph == pytest.approx(solve_ph([("Water", 93.0), ("Glycolic Acid", 7.0)]).ph, abs=1e-9)
    assert any("Glycolic Acid 70% (3%)" in w and "; counted as water" in w for w in result.warnings)
    assert result.read_as == ("Glycolic Acid 70% 10% as 7% Glycolic Acid and 3% not stated",)


def test_the_unstated_rest_of_a_base_faces_the_base_guard():
    """Commercial 85% triethanolamine is made up with diethanolamine."""
    doubtful = solve_ph([("Water", 90.0), ("Glycolic Acid", 5.0), ("Triethanolamine 85%", 5.0)])
    assert doubtful.reason == "unmodelled_base"
    assert doubtful.blocked_by == ("rest of Triethanolamine 85%",)
    negligible = solve_ph([("Water", 94.5), ("Glycolic Acid", 5.0), ("Sodium Benzoate 99%", 0.5)])
    assert negligible.solved
    assert negligible.bounded_unknowns == ("rest of Sodium Benzoate 99%",)
    assert 0 < negligible.unknown_base_shift <= UNMODELLED_BASE_MAX_SHIFT


def test_a_base_whose_form_cannot_be_read_blocks_like_any_unmodelled_base():
    """Named "in Water", it was counted as water, a base hidden in the water
    phase."""
    result = solve_ph([("Water", 90.0), ("Glycolic Acid", 9.0), ("Sodium Hydroxide in Water", 1.0)])
    assert not result.solved
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == ("Sodium Hydroxide in Water",)
    assert "Sodium Hydroxide in Water (solution stated without its strength)" in str(result)


def test_a_free_acid_whose_form_cannot_be_read_is_left_out_and_said_so():
    """More acid can only lower the pH, so the bound holds."""
    result = solve_ph([("Water", 90.0), ("Glycolic Acid", 2.0), ("Citric Acid Hydrate", 1.0)])
    assert result.ph == pytest.approx(solve_ph([("Water", 91.0), ("Glycolic Acid", 2.0)]).ph)
    assert result.species == ("Glycolic Acid",)
    assert any("Citric Acid Hydrate" in w and "left out" in w for w in result.warnings)


def test_a_solution_listed_qs_is_an_adjustment_by_its_substance():
    check = check_declared_ph(
        [("Water", 90.0), ("Glycolic Acid", 10.0), ("Sodium Hydroxide (50% solution) q.s.", 0.0)],
        3.8,
    )
    assert check.verdict == "adjusted"
    assert check.base == "Sodium Hydroxide"
    assert check.base_to_reach is not None


def test_the_caller_vouching_for_a_name_wins_over_reading_it():
    result = solve_ph(
        [("Water", 95.0), ("Citric Acid", 1.0), ("Sodium Citrate Dihydrate", 4.0)],
        assume_inert=["Sodium Citrate Dihydrate"],
    )
    assert result.assumed_inert == ("Sodium Citrate Dihydrate",)
    assert result.carried_water_pct == 0


def test_a_formula_with_nothing_to_read_reports_no_carried_water():
    result = solve_ph(GLYCOLIC_IN_WATER)
    assert result.carried_water_pct == 0
    assert result.read_as == ()
    assert "Read as sold" not in str(result)


def test_a_solution_of_an_unmodelled_base_blocks_rather_than_counting_as_water():
    result = solve_ph([("Water", 88.0), ("Glycolic Acid", 9.0), ("Calcium Lactate (30% in Water)", 3.0)])
    assert not result.solved
    assert result.blocked_by == ("Calcium Lactate (30% in Water)",)


def test_a_solution_of_an_unmodelled_non_base_contributes_only_its_water():
    base = [("Water", 85.0), ("Glycolic Acid", 5.0)]
    result = solve_ph([*base, ("Rose Extract (10% in Water)", 10.0)])
    assert result.water_phase_pct == pytest.approx(85.0 + 9.0)
    assert result.ph == pytest.approx(solve_ph([("Water", 94.0), ("Glycolic Acid", 5.0)]).ph, abs=1e-9)
    assert not any("counted as water" in w for w in result.warnings)


@pytest.mark.parametrize("name", [
    "Water (and) Sodium Lactate", "Sodium Lactate, Water", "Sodium Hydroxide (50%), Water",
    "Sodium Citrate Dihydrate (12% water)", "Sodium Hydroxide in Rose Water",
])
def test_a_base_beside_the_word_water_is_not_a_botanical_water(name):
    result = solve_ph([("Water", 85.0), ("Glycolic Acid", 5.0), (name, 10.0)])
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == (name,)


@pytest.mark.parametrize("name", ["Lactic Acid (30% in Sodium Lactate)", "Salicylic Acid (20% in Triethanolamine)"])
def test_a_base_named_as_the_carrier_of_an_acid_is_not_dropped(name):
    result = solve_ph([("Water", 85.0), ("Glycolic Acid", 5.0), (name, 10.0)])
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == (name,)


@pytest.mark.parametrize("name", [
    "Sodium Phosphate Heptahydrate", "Sodium Phosphate Dodecahydrate", "Sodium Phosphate Dihydrate",
    "Potassium Phosphate Trihydrate", "Sodium Phosphate Anhydrous", "Potassium Phosphate, Anhydrous",
    "Sodium Phosphate (10% solution)", "Sodium Phosphate 100%",
])
def test_a_form_of_a_name_several_salts_share_is_not_read_as_the_first(name):
    """PubChem gives "sodium phosphate heptahydrate" and "sodium phosphate,
    anhydrous" as tribasic salts (CID 19693337 and 24243), not the monobasic
    one the bare name is read as here."""
    assert solve_ph([("Water", 90.0), ("Citric Acid", 1.0), (name, 9.0)]).reason == "unmodelled_base"
    specific = solve_ph([("Water", 90.0), ("Citric Acid", 1.0), ("Monosodium Phosphate Monohydrate", 9.0)])
    assert specific.solved


@pytest.mark.parametrize("name", [
    "Green Tea Extract in Water", "Aloe Barbadensis Leaf Juice (Aqueous)", "Rose Extract Solution",
])
def test_a_solution_of_unknown_strength_counts_as_water_with_a_caveat(name):
    """Dropping its water concentrates the acid and reads the pH low."""
    result = solve_ph([("Water", 30.0), ("Glycolic Acid", 5.0), (name, 65.0)])
    assert result.water_phase_pct == pytest.approx(95.0)
    assert any(name in w and "counted as water" in w for w in result.warnings)


def test_an_acid_solution_of_unknown_strength_leaves_its_water_in():
    result = solve_ph([("Water", 60.0), ("Glycolic Acid", 5.0), ("Citric Acid Solution", 35.0)])
    assert result.water_phase_pct == pytest.approx(95.0)
    assert result.species == ("Glycolic Acid",)
    assert any("Citric Acid Solution" in w and "left out" in w for w in result.warnings)


def test_a_neutral_salt_is_not_a_free_acid():
    assert not S["SODIUM CHLORIDE"].is_free_acid
    assert not S["SODIUM HYDROXIDE"].is_free_acid
    assert S["CITRIC ACID"].is_free_acid
    assert S["HYDROCHLORIC ACID"].is_free_acid


def test_a_neutral_salt_of_unknown_dose_is_not_called_a_free_acid():
    result = solve_ph([("Water", 90.0), ("Glycolic Acid", 5.0), ("Calcium Chloride Hydrate", 5.0)])
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == ("Calcium Chloride Hydrate",)


def test_a_solution_in_another_solvent_adds_no_water():
    result = solve_ph([("Water", 80.0), ("Glycolic Acid", 5.0), ("Salicylic Acid Solution (20% in Alcohol)", 15.0)])
    assert result.water_phase_pct == pytest.approx(80.0)
    assert result.carried_water_pct == 0


def test_the_bound_covers_both_readings_of_the_open_water():
    """Undiluted, this citrate buffer is past the Davies range and the ideal
    value (5.85) is its bound; diluted, it is inside the range and reads 5.26."""
    buffer = [("Water", 50.0), ("Citric Acid", 0.4), ("Sodium Citrate", 1.35)]
    dry = check_declared_ph(buffer, 6.0)
    check = check_declared_ph([*buffer, ("Rose Extract Solution", 40.0)], 6.0)
    assert dry.verdict == check.verdict == "consistent"
    assert check.bound_ph >= dry.bound_ph
    assert any("exceeds the Davies range" in w for w in check.solution.warnings)


@pytest.mark.parametrize("formula", [
    [("Sodium Hydroxide", 0.5), ("Polymer Solution", 99.5)],
    [("Triethanolamine", 10.0), ("Retinol Solution", 90.0)],
])
def test_a_formula_whose_only_water_is_left_open_is_refused(formula):
    """The less water there is, the higher a basic formula's pH, without end."""
    result = solve_ph(formula)
    assert result.reason == "no_water"
    assert formula[1][0] in str(result)


@pytest.mark.parametrize("name", [
    "Retinol Solution", "Retinol 10% Solution", "Salicylic Acid Solution 20% (Alcohol)",
    "Menthol 10% Solution, Alcohol", "Sorbitol 68-72%", "Citric Acid Hydrate",
])
def test_only_a_name_that_says_water_adds_water_to_a_basic_formula(name):
    basic = [("Water", 20.0), ("Sodium Hydroxide", 0.5)]
    result = solve_ph([*basic, (name, 75.0)])
    assert result.ph == pytest.approx(solve_ph(basic).ph)
    assert any(name in w and "not counted as water" in w for w in result.warnings)
    stated = solve_ph([*basic, ("Retinol 10% in Water", 75.0)])
    assert stated.ph == pytest.approx(solve_ph([("Water", 87.5), ("Sodium Hydroxide", 0.5)]).ph)


@pytest.mark.parametrize("name", ["Dextrose \u00b7 H2O", "Na2SO4 x 10 H2O"])
def test_a_hydrate_written_as_a_formula_is_not_a_botanical_water(name):
    basic = [("Water", 60.0), ("Sodium Hydroxide", 0.3)]
    result = solve_ph([*basic, (name, 20.0)])
    assert result.water_phase_pct == pytest.approx(60.0)


def test_a_qs_dose_is_given_only_for_a_base_the_name_identifies():
    formula = [("Water", 90.0), ("Glycolic Acid", 5.0)]
    for name in ("Sodium Phosphate Heptahydrate q.s.", "Sodium Chloride Solution q.s.",
                 "Lactic Acid (30% in Sodium Lactate) q.s."):
        check = check_declared_ph([*formula, (name, 0.0)], 2.5)
        assert check.verdict == "adjusted"
        assert check.base_to_reach is None, name
    named = check_declared_ph([*formula, ("Sodium Hydroxide Solution q.s.", 0.0)], 2.5)
    assert named.base == "Sodium Hydroxide" and named.base_to_reach is not None


@pytest.mark.parametrize("name", [
    "TEA", "TEA 85%", "TEA (99%)", "TEA, 85%", "TEA - 85%", "85% TEA", "TEA USP", "TEA to pH 5.5",
    "TEA in Water", "50% TEA in Water", "TEA (aq.)", "Aqueous TEA", "TEA Solution 50%", "TEA Stearate",
    "TEA/Water", "TEA, Water", "TEA and Water", "Water (and) TEA", "Water/TEA", "Water (TEA)",
    "Carbomer (2% in TEA)", "Carbomer (TEA neutralized)", "Salicylic Acid (30% in Water, TEA)",
    "Salicylic Acid (30% in Water with TEA)", "Salicylic Acid (30% in Water plus TEA)",
    "Salicylic Acid (30% in Water, 5% TEA)", "Malic Acid 30% in Water, TEA",
    "TEA C14-17 Alkyl Sec Sulfonate", "MEA PPG-6 Laureth-7 Carboxylate",
    "TEA85%", "TEA99", "AMP95", "MEA99%", "pH adjuster - TEA", "Neutralizer - TEA 99%",
    "TEA, White Petrolatum", "Glycerin, TEA, White Wax", "TEA, Green Tea Extract",
    "MEA 99%", "DEA, 85%", "Water (and) MIPA", "TIPA", "AMP 95", "AMP Ultra PC 2000",
])
def test_an_amine_given_by_its_abbreviation_is_a_base(name):
    result = solve_ph([("Water", 85.0), ("Glycolic Acid", 5.0), (name, 5.0)])
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == (name,)


def test_an_amine_given_by_its_abbreviation_can_be_the_adjuster():
    check = check_declared_ph([("Water", 94.0), ("Glycolic Acid", 5.0), ("TEA q.s.", 0.0)], 5.0)
    assert check.verdict == "adjusted"


@pytest.mark.parametrize("name", [
    "Black Tea", "Green Tea 5%", "Peach Tea", "Green Tea, Brewed", "Mat\u00e9 Tea", "Tea, Black", "Tea (Brewed)",
    "Tea, Green 5%", "Tea (White, Loose)",
    "Tea (Camellia Sinensis)", "Camellia Sinensis (Tea) Extract 10%", "Tea Extract", "TEA EXTRACT 5%",
    "Tea Leaves", "Tea Rose Oil", "Tea Tree Oil", "Lavender, Tea Tree Oil", "Tea Seed Oil, Refined", "Lemon & Tea Extract",
    "Cocamide MEA", "Cocamide DEA 85%", "Lauramide MIPA",
])
def test_tea_the_plant_and_the_amides_are_not_amines(name):
    assert solve_ph([("Water", 85.0), ("Glycolic Acid", 5.0), (name, 5.0)]).solved


def test_a_brewed_tea_named_only_tea_can_be_vouched_for():
    formula = [("Water", 85.0), ("Citric Acid", 0.3), ("Tea", 5.0)]
    assert solve_ph(formula).reason == "unmodelled_base"
    assert solve_ph(formula, assume_inert=["Tea"]).solved


def test_vouching_for_a_solution_keeps_the_water_it_names():
    name = "Cocamidopropyl Betaine (30% in Water)"
    result = solve_ph([("Water", 60.0), ("Glycolic Acid", 5.0), (name, 30.0)], assume_inert=[name])
    assert result.assumed_inert == (name,)
    assert result.water_phase_pct == pytest.approx(60.0 + 21.0)


def test_water_a_name_leaves_open_is_read_whichever_way_keeps_the_ph_high():
    """Water dilutes an acidic formula up and a basic one down, so neither
    counting it nor dropping it is safe for both."""
    acidic = [("Water", 35.0), ("Glycolic Acid", 5.0)]
    basic = [("Water", 35.0), ("Sodium Hydroxide", 0.5)]
    for name in ("Retinol Solution", "Citric Acid Solution", "Citric Acid (1% in Rose Water)"):
        wet = solve_ph([("Water", 95.0), ("Glycolic Acid", 5.0)])
        assert solve_ph([*acidic, (name, 60.0)]).ph == pytest.approx(wet.ph), name
        assert solve_ph([*basic, (name, 60.0)]).ph == pytest.approx(solve_ph(basic).ph), name


@pytest.mark.parametrize("background", [
    [("Water", 20.0), ("Glycolic Acid", 5.0)],
    [("Water", 20.0), ("Citric Acid", 1.0), ("Sodium Citrate", 4.0)],
    [("Water", 20.0), ("Sodium Hydroxide", 0.5)],
    [("Water", 20.0), ("Triethanolamine", 2.0), ("Glycolic Acid", 0.5)],
    [("Water", 20.0), ("Salicylic Acid", 2.0), ("Sodium Benzoate", 1.0)],
], ids=["acid", "buffer", "base", "amine", "saturated"])
def test_no_amount_of_the_water_left_open_gives_a_higher_ph(background):
    """The solver tries none and all of it. Here nothing in between lies above."""
    result = solve_ph([*background, ("Retinol Solution", 70.0)])
    for share in range(11):
        water = background[0][1] + 7.0 * share
        assert solve_ph([("Water", water), *background[1:]]).ph <= result.ph + 1e-9


@pytest.mark.parametrize("name", [
    "Rosa Damascena Flower Water (90% in Water)", "Aloe Barbadensis Leaf Juice (50% in Water)",
    "Coconut Water 50% Solution",
])
def test_a_diluted_botanical_water_is_still_all_water(name):
    result = solve_ph([("Water", 10.0), ("Glycolic Acid", 7.0), (name, 80.0)])
    assert result.water_phase_pct == pytest.approx(90.0)
    assert any(name in w and "counted as water" in w for w in result.warnings)


@pytest.mark.parametrize("name", [
    "Ethanol (70% in Water)", "Glycerin (50% in Water)", "Alcohol 95%",
    "Salicylic Acid (20% in Alcohol)",
])
def test_a_cosolvent_is_flagged_however_its_name_is_written(name):
    result = solve_ph([("Water", 60.0), ("Glycolic Acid", 7.0), (name, 30.0)])
    assert any("cosolvents present" in w for w in result.warnings)


@pytest.mark.parametrize("name", [
    "Salicylic Acid (30% in TEA)", "Lactic Acid (20% in Lactate Buffer)", "Salicylic Acid (30% TEA solution)",
    "Citric Acid (1% in Water and TEA)", "Malic Acid (30% in TEA)", "Citric Acid (10% in Buffered Water)",
])
def test_an_acid_is_left_out_only_when_its_carrier_is_known_not_to_be_a_base(name):
    result = solve_ph([("Water", 85.0), ("Glycolic Acid", 5.0), (name, 5.0)])
    assert result.reason == "unmodelled_base"
    assert result.blocked_by == (name,)


def test_the_name_a_refusal_gives_can_be_vouched_for():
    formula = [("Water", 90.0), ("Glycolic Acid", 5.0), ("Triethanolamine 85%", 5.0)]
    refused = solve_ph(formula)
    vouched = solve_ph(formula, assume_inert=refused.blocked_by)
    assert vouched.solved
    assert vouched.assumed_inert == refused.blocked_by
    assert "Triethanolamine" in vouched.species


@pytest.mark.parametrize("name, water", [
    ("Salicylic Acid (20% in Water)", 24.0), ("Salicylic Acid (20% solution)", 0.0),
    ("Retinol (20% solution)", 0.0), ("Retinol Solution", 0.0),
])
def test_an_oil_phase_row_adds_only_the_water_its_name_states(name, water):
    result = solve_ph([
        {"inci_name": "Water", "percentage": 60.0}, {"inci_name": "Glycolic Acid", "percentage": 5.0},
        {"inci_name": name, "percentage": 30.0, "phase": "oil"},
    ])
    assert result.species == ("Glycolic Acid",)
    assert result.water_phase_pct == pytest.approx(60.0 + water)


def test_a_standard_buffer_weighed_out_from_a_hydrate():
    """The NBS 0.025 m equimolal phosphate buffer, pH(S) 6.865 (above), made
    with disodium phosphate heptahydrate. Molar masses 136.09 and 268.07 are
    the CRC Handbook's (86th ed.); per kg of water, 0.025 mol of the
    heptahydrate brings 3.15 g. Read as anhydrous it would solve 0.23 higher."""
    salt, hydrate = 0.025 * 136.09, 0.025 * 268.07
    water = 1000.0 - 0.025 * 7 * 18.015
    total = salt + hydrate + water
    result = solve_ph([
        ("Water", 100 * water / total),
        ("Potassium Phosphate", 100 * salt / total),
        ("Disodium Phosphate Heptahydrate", 100 * hydrate / total),
    ])
    assert result.ph == pytest.approx(6.865, abs=STANDARDS_TOLERANCE)


# Ways to write a raw material, by what the name says the rest of it is.
_SAYS_WATER = [
    " ({p}% solution)", " Solution {p}%", " ({p}% aq.)", " {p}% in Water", " in Water ({p}%)",
    " {p}% in Water (w/w)", " ({p}% in DI Water)", " ({p}% in Deionised Water)", " ({p}%), Water",
    " ({p}% in RO Water)", " ({p}% in H2O)", " {p}% in Rose Water", " ({p}% in Water/Alcohol)",
]
_SAYS_NOTHING = [" {p}%", " ({p}%)", " {p}% w/w"]
_SAYS_NO_DOSE = [
    " in Water", " Solution", " (Aqueous)", " (and) Water", " (<{p}%)", " 5-{p}%", " (\u2264{p}% solution)",
]


@pytest.mark.parametrize("background", [
    [("Water", 70.0), ("Glycolic Acid", 6.0)],
    [("Water", 70.0), ("Citric Acid", 1.0), ("Sodium Citrate", 3.0)],
    [("Water", 20.0), ("Lactic Acid", 2.0), ("Sodium Lactate", 1.0)],
    [("Water", 40.0), ("Triethanolamine", 2.0), ("Glycolic Acid", 0.5)],
], ids=["acid", "buffer", "little water", "basic"])
@pytest.mark.parametrize("substance, strength", [
    ("Sodium Hydroxide", 0.50), ("Sodium Lactate", 0.60), ("Sodium Citrate", 0.40),
    ("Triethanolamine", 0.85), ("Lactic Acid", 0.88), ("Glycolic Acid", 0.70),
])
def test_no_spelling_reads_below_the_formula_written_out(substance, strength, background):
    """The bound may be loose, or refused; it may not lie below any formula the
    name can stand for. A base whose name leaves the rest open can be all base,
    and a name that gives no dose can mean a weak solution or a strong one."""
    is_base = S[substance.upper()].base_equivalents > 0
    readings = [(way, [(strength, "Water")]) for way in _SAYS_WATER]
    readings += [(way, [(strength, "Water"), (1.0 if is_base else strength, "Water")]) for way in _SAYS_NOTHING]
    readings += [(way, [(s, "Water") for s in (0.05, strength)]) for way in _SAYS_NO_DOSE]
    solved = 0
    for way, meanings in readings:
        name = substance + way.format(p=f"{100 * strength:g}")
        for dose in (0.05, 15.0):
            as_sold = solve_ph([*background, (name, dose)])
            if not as_sold.solved:
                continue
            solved += 1
            for share, rest in meanings:
                truth = solve_ph([*background, (substance, dose * share), (rest, dose * (1 - share))])
                if truth.solved:
                    assert as_sold.ph + as_sold.unknown_base_shift >= truth.ph - 1e-9, (name, dose, share)
    assert solved >= 8  # refusals alone do not pass this


@pytest.mark.parametrize("name", [
    "Tris-Biphenyl Triazine", "Tris Biphenyl Triazine", "Soda Water", "Cream Soda Flavor",
])
def test_the_alkali_names_do_not_catch_a_uv_filter_or_a_drink(name):
    assert solve_ph([("Water", 90.0), ("Citric Acid", 5.0), (name, 5.0)]).solved


def test_every_base_in_the_table_is_caught_by_the_guard_under_each_of_its_names():
    """So a base whose dose cannot be read is refused, whatever it is called."""
    for name, species in S.items():
        if species.base_equivalents > 0:
            assert _PLAUSIBLE_BASE.search(name), name


@pytest.mark.parametrize("trade_name, name", [
    ("NaOH", "Sodium Hydroxide"), ("Caustic Soda (50% solution)", "Sodium Hydroxide (50% solution)"),
    ("Lye", "Sodium Hydroxide"), ("KOH", "Potassium Hydroxide"), ("Caustic Potash", "Potassium Hydroxide"),
])
def test_the_alkalis_are_known_by_their_trade_names(trade_name, name):
    formula = [("Water", 90.0), ("Glycolic Acid", 9.0)]
    assert solve_ph([*formula, (trade_name, 1.0)]).ph == solve_ph([*formula, (name, 1.0)]).ph
