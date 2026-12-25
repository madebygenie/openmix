"""The pH solver against NBS phosphate and hydrochloric acid buffers at 25 C.

    Bates, R. G.; Acree, S. F., J. Res. Natl. Bur. Stand. 30, 129 (1943)
    Bates, R. G.; Acree, S. F., J. Res. Natl. Bur. Stand. 34, 373 (1945)
    Bower, V. E.; Bates, R. G., J. Res. Natl. Bur. Stand. 55, 197 (1955)

The comparison with 75 cells and 36 table points, and its pass mark (within
0.05 up to 0.5 mol/kg), were written down before the tables were opened. The
solver missed the mark at 31 of 110 points, so these tests record how far off
it reads, and in which direction. The voltages are in international volts and
the standard potential in absolute ones; with both in one unit the count is 30.
The buffers without added salt and the pH values from the 1943 paper were
compared afterwards.

The first two give the voltage of the cell Pt; H2, buffer, AgCl, Ag, which
measures -log(a(H+) gamma(Cl-)) and needs no assumption about one ion's
activity. The standard potential is from the paper they cite: Hamer, W. J.;
Burton, J. O.; Acree, S. F., J. Res. Natl. Bur. Stand. 24, 269 (1940).
"""

import math

import pytest

from openmix.mixture_ph import _davies_log_gamma_unit, equilibrium_ph, load_species

S = load_species()
STANDARD_POTENTIAL = 0.22238
NERNST_SLOPE = 0.05914
WATER_KG_PER_L = 0.997

# (dihydrogen phosphate, disodium phosphate, voltage); sodium chloride equals
# the first. mol per kg of water. 1943, Tables 1 to 3.
SODIUM_SALTS = [
    (0.09079, 0.08961, 0.68515), (0.07340, 0.07245, 0.69228), (0.05507, 0.05435, 0.70191),
    (0.03726, 0.03678, 0.71455), (0.03017, 0.02977, 0.72119), (0.010491, 0.010354, 0.75382),
    (0.09079, 0.08915, 0.68510), (0.07475, 0.07340, 0.69160), (0.05199, 0.05105, 0.70370),
    (0.03592, 0.03527, 0.71560), (0.018456, 0.018122, 0.73653), (0.015090, 0.014818, 0.74268),
    (0.010151, 0.009968, 0.75471), (0.008598, 0.008442, 0.75972), (0.005978, 0.005870, 0.77045),
    (0.004213, 0.004137, 0.78059), (0.09079, 0.05789, 0.67466), (0.07410, 0.04725, 0.68183),
    (0.05294, 0.03375, 0.69276), (0.03459, 0.02205, 0.70659), (0.02343, 0.014937, 0.71897),
    (0.014911, 0.009507, 0.73276), (0.009764, 0.006226, 0.74583), (0.007546, 0.004811, 0.75316),
    (0.005365, 0.003420, 0.76338), (0.09079, 0.13882, 0.69533), (0.06661, 0.10185, 0.70575),
    (0.04820, 0.07371, 0.71622), (0.02578, 0.03943, 0.73612), (0.011957, 0.018283, 0.75993),
    (0.007914, 0.012102, 0.77240), (0.004944, 0.007560, 0.78622), (0.002943, 0.004501, 0.80152),
    (0.0019314, 0.002953, 0.81338),
]
POTASSIUM_SALT = [
    (0.09077, 0.05787, 0.67567), (0.05151, 0.03284, 0.69430), (0.04604, 0.02935, 0.69787),
    (0.02877, 0.018341, 0.71271), (0.009373, 0.005976, 0.74694), (0.006059, 0.003863, 0.75965),
    (0.004099, 0.002614, 0.77097), (0.002835, 0.0018073, 0.78151),
]
# (each phosphate, sodium chloride, voltage). 1945, Table 1.
EQUAL_PHOSPHATES = [
    (0.06568, 0.06568, 0.69706), (0.03898, 0.03898, 0.71392), (0.02873, 0.02875, 0.72342),
    (0.02820, 0.02822, 0.72407), (0.02157, 0.02158, 0.73246), (0.02157, 0.02158, 0.73248),
    (0.02000, 0.02000, 0.73481), (0.019412, 0.019422, 0.73559), (0.018981, 0.018999, 0.73635),
    (0.013668, 0.013672, 0.74638), (0.012317, 0.012328, 0.74950), (0.009647, 0.009651, 0.75683),
    (0.007584, 0.007591, 0.76398), (0.007040, 0.007043, 0.76616), (0.004657, 0.004660, 0.77819),
    (0.09928, 0.05170, 0.70158), (0.05478, 0.02853, 0.72087), (0.03073, 0.016003, 0.73912),
    (0.019053, 0.009921, 0.75381), (0.09928, 0.03087, 0.71528), (0.05143, 0.016069, 0.73637),
    (0.02691, 0.008411, 0.75654), (0.08250, 0.010026, 0.74597), (0.06265, 0.007614, 0.75489),
    (0.05571, 0.006771, 0.75845), (0.04935, 0.005998, 0.76227), (0.04277, 0.005199, 0.76680),
    (0.03079, 0.003742, 0.77715), (0.017007, 0.002067, 0.79496), (0.010457, 0.0012709, 0.80954),
    (0.09928, 0.010012, 0.74491), (0.03802, 0.003834, 0.77531), (0.017598, 0.0017745, 0.79881),
]
# (pH, ml of 0.1 M NaOH added to 50 ml of 0.1 M KH2PO4, made up to 100 ml).
# 1955, Table 4.
WITH_SODIUM_HYDROXIDE = [
    (5.80, 3.6), (5.90, 4.6), (6.00, 5.6), (6.10, 6.8), (6.20, 8.1), (6.30, 9.7), (6.40, 11.6),
    (6.50, 13.9), (6.60, 16.4), (6.70, 19.3), (6.80, 22.4), (6.90, 25.9), (7.00, 29.1),
    (7.10, 32.1), (7.20, 34.7), (7.30, 37.0), (7.40, 39.1), (7.50, 40.9), (7.60, 42.4),
    (7.70, 43.5), (7.80, 44.5), (7.90, 45.3), (8.00, 46.1),
]
# (pH, ml of 0.2 M HCl added to 25 ml of 0.2 M KCl, made up to 100 ml).
# 1955, Table 1.
WITH_HYDROCHLORIC_ACID = [
    (1.00, 67.0), (1.10, 52.8), (1.20, 42.5), (1.30, 33.6), (1.40, 26.6), (1.50, 20.7),
    (1.60, 16.2), (1.70, 13.0), (1.80, 10.2), (1.90, 8.1), (2.00, 6.5), (2.10, 5.1), (2.20, 3.9),
]
# (each phosphate, pH) without sodium chloride. 1945, Table 5.
WITHOUT_SALT = [
    (0.005, 7.018), (0.01, 6.959), (0.02, 6.886), (0.025, 6.860),
    (0.04, 6.802), (0.05, 6.772), (0.075, 6.714), (0.1, 6.671),
]


def _cell_errors() -> list[tuple[float, float]]:
    """(ionic strength, solver minus measured) for the 75 cells."""
    cells = [("SODIUM PHOSPHATE", a, b, a, volts) for a, b, volts in SODIUM_SALTS]
    cells += [("POTASSIUM PHOSPHATE", a, b, a, volts) for a, b, volts in POTASSIUM_SALT]
    cells += [("POTASSIUM PHOSPHATE", m, m, salt, volts) for m, salt, volts in EQUAL_PHOSPHATES]
    out = []
    for acid, dihydrogen, hydrogen, chloride, volts in cells:
        eq = equilibrium_ph([
            (S[acid], dihydrogen), (S["DISODIUM PHOSPHATE"], hydrogen), (S["SODIUM CHLORIDE"], chloride),
        ], "davies")
        measured = (volts - STANDARD_POTENTIAL) / NERNST_SLOPE + math.log10(chloride)
        out.append((eq.ionic_strength, eq.ph + _davies_log_gamma_unit(eq.ionic_strength) - measured))
    return out


@pytest.mark.parametrize("above, up_to, lowest, highest", [
    (0.0, 0.05, 0.014, 0.022), (0.05, 0.1, 0.021, 0.039), (0.1, 0.2, 0.028, 0.063),
    (0.2, 0.3, 0.049, 0.108), (0.3, 0.5, 0.084, 0.150), (0.5, 0.6, 0.178, 0.178),
])
def test_salted_phosphate_buffers_read_high(above, up_to, lowest, highest):
    errors = [error for strength, error in _cell_errors() if above < strength <= up_to]
    assert min(errors) == pytest.approx(lowest, abs=0.0006)
    assert max(errors) == pytest.approx(highest, abs=0.0006)


def test_phosphate_buffers_without_added_salt_read_high_too():
    errors = [
        equilibrium_ph([(S["POTASSIUM PHOSPHATE"], m), (S["DISODIUM PHOSPHATE"], m)], "davies").ph - ph
        for m, ph in WITHOUT_SALT
    ]
    assert errors == sorted(errors)
    assert errors[0] == pytest.approx(0.012, abs=0.0006)
    assert errors[-1] == pytest.approx(0.131, abs=0.0006)


@pytest.mark.parametrize("dihydrogen, hydrogen, ph, error", [
    (0.09079, 0.08961, 6.634, 0.163), (0.06661, 0.10185, 6.830, 0.157), (0.09079, 0.13882, 6.779, 0.223),
])
def test_ph_error_against_the_1943_paper(dihydrogen, hydrogen, ph, error):
    """In these three the pH error is larger than the cell error: the solver's
    chloride term is too small and hides part of it. Tables 8 and 10."""
    eq = equilibrium_ph([
        (S["SODIUM PHOSPHATE"], dihydrogen), (S["DISODIUM PHOSPHATE"], hydrogen),
        (S["SODIUM CHLORIDE"], dihydrogen),
    ], "davies")
    assert eq.ph - ph == pytest.approx(error, abs=0.0006)


def _table_errors(table, salt, titrant, dose_per_ml) -> list[float]:
    return [
        equilibrium_ph([
            (S[salt], 0.05 / WATER_KG_PER_L), (S[titrant], dose_per_ml * ml / WATER_KG_PER_L),
        ], "davies").ph - ph
        for ph, ml in table
    ]


SODIUM_HYDROXIDE_TABLE = (WITH_SODIUM_HYDROXIDE, "POTASSIUM PHOSPHATE", "SODIUM HYDROXIDE", 0.001)
HYDROCHLORIC_ACID_TABLE = (WITH_HYDROCHLORIC_ACID, "POTASSIUM CHLORIDE", "HYDROCHLORIC ACID", 0.002)


@pytest.mark.parametrize("table, lowest, highest", [
    (SODIUM_HYDROXIDE_TABLE, -0.072, 0.045), (HYDROCHLORIC_ACID_TABLE, -0.023, -0.003),
])
def test_clark_and_lubs_mixtures(table, lowest, highest):
    """Points read from smoothed curves, stated accuracy 0.02. The lowest
    phosphate value is the last, pH 8.0, where 3.9 of the 50 ml of acid are left
    and an error of 1.2% in either solution's strength would account for it."""
    errors = _table_errors(*table)
    assert min(errors) == pytest.approx(lowest, abs=0.0006)
    assert max(errors) == pytest.approx(highest, abs=0.0006)


def test_points_that_missed_the_mark():
    errors = [error for strength, error in _cell_errors() if strength <= 0.5]
    errors += _table_errors(*SODIUM_HYDROXIDE_TABLE) + _table_errors(*HYDROCHLORIC_ACID_TABLE)
    assert (sum(abs(error) > 0.05 for error in errors), len(errors)) == (31, 110)
