"""
Mixture pH by charge balance.

Solves the pH of the water phase of a mixture from the acids, their salts and
the bases it contains at stated mass fractions, and says whether a declared
pH is one the composition can actually reach.

    from openmix.mixture_ph import solve_ph, check_declared_ph

    solve_ph([("Water", 89.0), ("Citric Acid", 1.0), ("Sodium Citrate", 10.0)])
    check_declared_ph(formula)       # uses formula.target_ph

WHY

A target pH written on a formula is a claim. Whether the composition can
reach it is a property of its acid-base ledger, and the two are often
inconsistent: an acid active is dosed, a pH is declared, and the base that
would produce that pH is never added. This module computes the pH the
ledger produces, so the claim can be checked.

HOW IT STAYS HONEST

The solver balances charge over the species it recognises. Its usefulness
rests on an asymmetry:

  * A FREE acid (dosed fully protonated, like citric or glycolic acid) that
    it fails to recognise can only make the true pH LOWER than the computed
    one. So free acids may be missing from the ledger.
  * Anything else it fails to recognise could make the true pH HIGHER: a
    base, and also a salt of an acid, an acid salt (a bitartrate, a hydrogen
    citrate) or a zwitterion (an amino acid, betaine), all of which take up
    protons. So the ledger must otherwise be closed: any water-phase
    ingredient whose name marks it as one of these and that is not modelled
    blocks the solve, unless even the most base-dense plausible substance at
    that dose could not move the pH by more than UNMODELLED_BASE_MAX_SHIFT.

With that ledger closed, the computed pH is an upper bound. "The declared pH
is unreachably high" is then a finding that survives free acids missing from
the ingredient list; "the declared pH is lower than computed" is not a
contradiction, because acid can always be added. The guard that closes the
ledger is a name heuristic, so the bound is only as good as the names.

The data file applies the same rule to its own constants: where sources
disagree it takes the higher pKa and the lower solubility, both of which
can only raise the computed pH (see knowledge/data/acid_base_species.yaml).

PHYSICS

Concentrations are molalities: moles per kg of the water rows. For each
species with fully protonated charge z0, spectator ions s_k and mean number
of protons released n(pH), electroneutrality reads

    [H+] - [OH-] + sum_i m_i (z0_i + sum_k s_ik - n_i(pH)) = 0

which falls monotonically with pH and is solved by bisection. Activity
coefficients follow the Davies equation, iterated to self-consistent ionic
strength; pass ``activity="ideal"`` for unit activities. pH is reported on
the activity scale, -log10 a(H+), which is what a glass electrode reads.

An acid with a cited water solubility dissolves only up to its intrinsic
solubility (the neutral form); the rest is solid and holds no charge.

LIMITS (stated, not hidden)

  * Davies activity is usually taken as valid to an ionic strength of about
    0.5 mol/kg, but in phosphate buffers it passes 0.05 high between 0.13 and
    0.2 mol/kg and reaches 0.15 at 0.45 (tests/test_mixture_ph_phosphate.py).
    Above 0.5 the result carries a warning, and the reachability verdict uses
    the higher of the ideal and Davies values. For amine (cationic-acid)
    buffers the ideal value reads below the Davies one, so that fallback adds
    no margin there, and the Davies value itself reads up to 0.026 low in measured
    ammonia buffers (tests/test_mixture_ph.py).
  * Salts that are neither modelled nor flagged by the base guard (sea salt,
    quaternary ammonium chlorides) are not counted toward ionic strength. In
    an amine buffer more ionic strength raises the pH, so the computed value
    can read low: by 0.03 to 0.05 for 3% sodium chloride in a
    triethanolamine or tromethamine buffer.
  * Constants are for 25 C in pure water. Organic cosolvents (glycols,
    glycerin, ethanol) raise the pKa of carboxylic acids, so with cosolvent
    present the true pH may sit above the computed one; the result says so.
  * No metal complexation (citrate or phosphate with Ca2+, Mg2+, Zn2+), no
    cation hydrolysis, no CO2 exchange with air, no partition into an oil
    phase beyond skipping acids labelled as oil phase.
  * A name that states a hydrate or a strength ("Citric Acid Monohydrate",
    "Sodium Hydroxide (50% in Water)") delivers the substance it names, and
    the water it carries joins the water phase (openmix.raw_material). A
    base or salt whose dose the name leaves in doubt ("Sodium Hydroxide
    Solution") counts as unmodelled, and so does the unnamed half of "Sodium
    Hydroxide 50%". An acid in doubt is left out, unless its carrier could be
    a base.
  * Where a name leaves open how much of a row is water ("Retinol Solution",
    the rest of "Glycolic Acid 70%"), the solver tries none and all of it and
    takes the higher pH. An amount in between can read higher still, usually
    by less than 0.1 and by more far outside the Davies range. With no other
    water in the formula there is no bound for a basic one, and the solver
    refuses.
  * The rest of an acid is not taken as a salt of it, so an acid powder made
    on its own salt (lactic acid 60% on calcium lactate) reads low.
  * Any other name is read as the pure, anhydrous substance; nothing is
    inferred from how a raw material is usually sold. An acid entered by its
    bare name at the weight of a solution or hydrate is overstated, which
    lowers the computed pH.
  * Botanical waters and juices count as water, with a caveat; what they
    carry besides water (acids, salts, alcohol) is not modelled.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal, Union

import yaml

from openmix.knowledge.atomic_weights import molar_mass
from openmix.raw_material import RawMaterialForm, RawMaterialSplit, read_form
from openmix.schema import Formula, Ingredient

SPECIES_DATA_PATH = Path(__file__).parent / "knowledge" / "data" / "acid_base_species.yaml"

ActivityModel = Literal["davies", "ideal"]
SolveFailure = Literal["no_water", "no_modelled_species", "unmodelled_base", "out_of_range"]
Verdict = Literal["consistent", "unreachable", "needs_acid", "adjusted", "unsolved"]
IngredientLike = Union[Ingredient, Mapping, Sequence]

# pKw of water at 25 C and 0.1 MPa: Bandura, A. V.; Lvov, S. N., J. Phys. Chem.
# Ref. Data 35, 15-30 (2006).
PKW_25C = 13.995

# Debye-Hueckel A for water at 25 C, log10 basis, (mol/kg)^-1/2: Robinson, R. A.;
# Stokes, R. H., Electrolyte Solutions, 2nd ed., Butterworths, 1959.
DAVIES_A = 0.509
# Davies, C. W., Ion Association, Butterworths, 1962: log g = -A z^2 (sqrt(I) /
# (1 + sqrt(I)) - 0.3 I). Stumm, W.; Morgan, J. J., Aquatic Chemistry, 3rd ed.,
# Wiley, 1996, Table 3.3, gives its range of use as I below about 0.5 M.
DAVIES_LINEAR_TERM = 0.3
DAVIES_MAX_IONIC_STRENGTH = 0.5

# The conventional pH scale of dilute aqueous solution. A charge balance with
# no root inside it describes a system the molality model does not cover.
PH_MIN = 0.0
PH_MAX = 14.0

# Base equivalents per gram of the most base-dense Bronsted base in formulating
# use: ammonia, NH3, one equivalent per 17.031 g/mol (CIAAW atomic weights).
# An unmodelled ingredient is assumed to deliver at most this much base.
MAX_BASE_EQUIVALENTS_PER_G = 1.0 / molar_mass("NH3")

# The largest worst-case pH shift for which unmodelled bases are let through
# rather than blocking the solve. A policy value, set equal to the tolerance of
# the standard-buffer tests (tests/test_mixture_ph.py) so it stays small beside
# the reachability tolerance. It is not a claim about the solver's error, and
# the shift actually found is added to the upper bound the verdict uses.
UNMODELLED_BASE_MAX_SHIFT = 0.05

# Policy default for check_declared_ph, not a measured error: ten times the
# standard-buffer test tolerance (0.05), about twenty times the worst deviation
# those buffers show (0.024). The margin is for what the model does not
# represent: activity above I = 0.5, cosolvents, temperature, hydrate basis.
# Callers with better knowledge of their system should pass their own.
DEFAULT_REACHABILITY_TOLERANCE = 0.5

WATER_NAMES = frozenset({
    "WATER", "AQUA", "EAU", "H2O", "PURIFIED WATER", "DEIONIZED WATER", "DISTILLED WATER",
})

# Botanical waters (hydrosols, "Rosa Damascena Flower Water") and juices are
# mostly water. They are counted as water so molalities are not inflated, with a
# caveat: what they carry besides water (acids, salts, alcohol) is not modelled.
_AQUEOUS_CARRIER = re.compile(r"\bWATER\b|\bAQUA\b|\bEAU\b|HYDROSOL|\bJUICE\b")

COSOLVENT_NAMES = frozenset({
    "ALCOHOL", "ALCOHOL DENAT.", "ETHANOL", "GLYCERIN", "GLYCEROL",
    "PROPANEDIOL", "PROPYLENE GLYCOL", "BUTYLENE GLYCOL", "PENTYLENE GLYCOL",
    "DIPROPYLENE GLYCOL", "HEXYLENE GLYCOL", "METHYLPROPANEDIOL",
})
# How a name says its carrier is one of those ("20% Alcoholic Solution").
_ALCOHOLIC_CARRIER = re.compile(r"\bALCOHOL\b|ALCOHOLIC\b|\bETHANOLIC\b")
_OIL_CARRIER = re.compile(r"\bOILS?\b|\bTRIGLYCERIDES?\b|\bCAPRYLIC\b|\bSQUALANE\b")

# "TEA" is triethanolamine or the plant. It is the plant after another word
# ("Green Tea") or before one of these.
_TEA_THE_PLANT = (
    r"[\s)]+(?:EXTRACTS?|LEAF|LEAVES|TREE|ROSE|SEEDS?|OIL|POWDER|FLOWERS?|INFUSION|ABSOLUTE|"
    r"POLYPHENOLS?|CATECHINS?|BAGS?|FLAVOU?RS?)\b"
    # "Tea, White", but not "TEA, White Petrolatum"
    r"|\s*[,(]\s*(?:CAMELLIA\b|(?:BLACK|GREEN|WHITE|OOLONG|HERBAL|BREWED)(?=\s*(?:$|[),;(\d])))"
)
# An amine given by its abbreviation: first in the name, or after a number, a
# mark or a joining word. After any other word it is something else ("Cocamide
# MEA" is an amide).
_AMINE_ABBREVIATION = (
    r"(?:^|(?:\d|[^\w\s-])\s*|\s-\s+|\b(?:IN|WITH|AND|PLUS|BY|AQUEOUS|AQ)\s+)"
    rf"(?:MEA|DEA|TIPA|MIPA|AMP|TEA(?!{_TEA_THE_PLANT}))(?![A-Z])"
)

# Names that mark an ingredient as a plausible base. Anything that is not a
# free acid can carry base capacity: salts of weak acids (metal cations, and
# the amine-salt prefixes TEA-, MEA-, DEA-, AMP- and their kin), acid salts
# (bitartrates, hydrogen citrates), choline salts, hydroxides and oxides,
# basic anions, nitrogen bases, zwitterions whose carboxylate takes up protons
# in acid (amino acids, betaine, taurine), proteins and their hydrolysates,
# and anionic polysaccharides (carboxylate salts). This is deliberately
# over-broad: a false match costs an answer, a missed base costs a wrong one.
# It is still a name heuristic and cannot see a base sold under a name that
# carries none of these words.
_PLAUSIBLE_BASE = re.compile(
    # cations, trade names of the alkalis, and the amine-salt prefixes of INCI
    r"\b(SODIUM|POTASSIUM|LITHIUM|AMMONIUM|CALCIUM|MAGNESIUM|ZINC|ALUMINUM|"
    r"ALUMINIUM|FERROUS|FERRIC|IRON|COPPER|CUPRIC|MANGANESE|CHOLINE|"
    r"(DI|TRI|TETRA|PENTA|HEXA)(SODIUM|POTASSIUM))\b"
    r"|\b(NAOH|KOH|CAUSTIC|LYE|POTASH|TROMETAMOL)\b|\bTRIS\b(?![- ]BIPHENYL)"
    r"|(?<!CREAM )\bSODA\b(?! WATER)"
    rf"|{_AMINE_ABBREVIATION}"
    r"|\b(TEA|MEA|DEA|TIPA|MIPA|AMP)-|\bDIMETHYL MEA\b|\bTROLAMINE\b|CHLORHEXIDINE"
    # basic anions and acid salts
    r"|BUFFER|HYDROXIDE|\bOXIDE\b|CARBONATE|PHOSPHATE|BORATE|BORAX|SILICATE|TARTRATE"
    r"|\bBI(SULFATE|SULFITE|PHOSPHATE)\b"
    r"|\bHYDROGEN (CITRATE|TARTRATE|PHOSPHATE|SULFATE|PHTHALATE|MALATE|SUCCINATE)\b"
    # nitrogen bases
    r"|AMINE\b|AMINO|AMMONIA|TROMETHAMINE|ETHANOLAMINE|NIACINAMIDE|NICOTINAMIDE"
    r"|\bNIACIN\b|PYRIDOXINE|\bUREA\b"
    # amino acids and other zwitterions
    r"|ARGININE|LYSINE|HISTIDINE|ORNITHINE|CITRULLINE|ALANINE|SERINE|PROLINE|THREONINE"
    r"|LEUCINE|VALINE|CYSTEINE|CYSTINE|GLUTAMINE|ASPARAGINE|GLUTAMIC|ASPARTIC"
    r"|\bGLYCINE\b(?!\s+SOJA)|METHIONINE|TRYPTOPHAN|TYROSINE|THEANINE|TAURINE|CARNOSINE"
    r"|ANSERINE|SARCOSINE|ERGOTHIONEINE|GLUTATHIONE|ECTOIN|BETAINE|CARNITINE|CREATINE"
    # proteins and hydrolysates
    r"|PROTEIN|PEPTIDE|HYDROLYZED|COLLAGEN|GELATIN|KERATIN|ELASTIN|WHEY|CASEIN|ALBUMIN"
    r"|\bSILK\b|SERICIN|CHITOSAN"
    # anionic polysaccharides
    r"|XANTHAN|CELLULOSE GUM|\bALGIN\b|CARRAGEENAN|GELLAN|HYALURON|PECTIN|ACACIA"
    r"|\bARABIC\b|TRAGACANTH"
)

_OIL_PHASE = re.compile(r"oil", re.IGNORECASE)

# "q.s." written after a name ("Sodium Hydroxide q.s. to pH 5.5", "Citric Acid
# (qs)"): the amount is whatever reaches the target, not the number listed.
_QUANTUM_SATIS = re.compile(r"[\s(]+q\.?\s?s\b.*$", re.IGNORECASE)


# ============================================================================
# Species
# ============================================================================


@dataclass(frozen=True)
class AcidBaseSpecies:
    """One raw material's acid-base behaviour, as dosed.

    ``pkas`` is the ladder of the fully protonated form (charge
    ``charge_protonated``), ascending. ``spectators`` are the charges of the
    ions delivered per formula unit that take no part in proton transfer.
    ``acid_system`` names the acid whose ladder this species carries (a salt
    names its acid); rows that share one are pooled before solving, so an
    acid and its salt share one solubility limit. Empty means the species'
    own name. ``generic_name`` marks a ``name`` that several salts go by.
    """

    name: str
    formula: str
    pkas: tuple[float, ...] = ()
    charge_protonated: int = 0
    spectators: tuple[int, ...] = ()
    solubility_g_per_l: float | None = None
    solubility_formula: str = ""
    source: str = ""
    solubility_source: str = ""
    aliases: tuple[str, ...] = ()
    note: str = ""
    acid_system: str = ""
    generic_name: bool = False

    def __post_init__(self) -> None:
        if list(self.pkas) != sorted(self.pkas):
            raise ValueError(f"{self.name}: pKa ladder must be ascending")
        if self.solubility_g_per_l is not None:
            if self.solubility_g_per_l <= 0:
                raise ValueError(f"{self.name}: solubility must be positive")
            if self.charge_protonated != 0 or not self.pkas:
                raise ValueError(f"{self.name}: solubility applies to a neutral weak acid")

    @cached_property
    def molar_mass(self) -> float:
        """g/mol from the formula and CIAAW atomic weights."""
        return molar_mass(self.formula)

    @property
    def base_equivalents(self) -> int:
        """Protons the species can take up as dosed, relative to its fully
        protonated form. Positive for a base, zero or negative for an acid
        (negative counts strong-acid protons, as in HCl or H2SO4)."""
        return self.charge_protonated + sum(self.spectators)

    @property
    def is_free_acid(self) -> bool:
        """True for an acid dosed fully protonated; False for a base, and for
        a neutral salt such as sodium chloride."""
        return self.base_equivalents < 0 or (self.base_equivalents == 0 and bool(self.pkas))

    @cached_property
    def intrinsic_solubility(self) -> float | None:
        """Molality of the dissolved neutral acid at saturation, or None.

        The measured water solubility includes the share that ionised in the
        saturated solution; the neutral share is what limits dissolution.
        Taking it, rather than the larger total, keeps the computed pH high.
        ``solubility_formula`` names the acid the solubility was measured on,
        so a salt converts g/L against its acid's molar mass.
        """
        if self.solubility_g_per_l is None:
            return None
        acid = replace(self, spectators=(), solubility_g_per_l=None)
        total = self.solubility_g_per_l / molar_mass(self.solubility_formula or self.formula)
        ph = _solve_fixed_activity(_pool([(acid, total)]), log_gamma_unit=0.0)
        return total * _state_fractions(acid.pkas, 0, ph, 0.0)[0]

    @property
    def system_key(self) -> str:
        return (self.acid_system or self.name).upper().strip()


def load_species(path: str | Path | None = None) -> dict[str, AcidBaseSpecies]:
    """Load the species table, keyed by upper-case name and alias."""
    if path is None:
        return dict(_load_default_species())
    return _load_species_file(Path(path))


@lru_cache(maxsize=1)
def _load_default_species() -> tuple[tuple[str, AcidBaseSpecies], ...]:
    return tuple(_load_species_file(SPECIES_DATA_PATH).items())


def _load_species_file(path: Path) -> dict[str, AcidBaseSpecies]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or []

    by_name: dict[str, dict] = {}
    for entry in raw:
        by_name[entry["name"].upper().strip()] = entry

    table: dict[str, AcidBaseSpecies] = {}
    for entry in raw:
        acid_ref = entry.get("acid")
        acid = by_name[acid_ref.upper().strip()] if acid_ref else entry
        solubility = acid.get("solubility_g_per_l")
        species = AcidBaseSpecies(
            name=entry["name"],
            formula=entry["formula"],
            pkas=tuple(float(p) for p in acid.get("pka", [])),
            charge_protonated=int(acid.get("charge_protonated", 0)),
            spectators=tuple(int(s) for s in entry.get("spectators", [])),
            solubility_g_per_l=float(solubility) if solubility is not None else None,
            solubility_formula=acid["formula"] if solubility is not None else "",
            source=str(acid.get("source", "")),
            solubility_source=str(acid.get("solubility_source", "")),
            aliases=tuple(entry.get("aliases", [])),
            note=str(entry.get("note", "")),
            acid_system=acid["name"],
            generic_name=bool(entry.get("generic_name", False)),
        )
        for key in (species.name, *species.aliases):
            table[key.upper().strip()] = species
    return table


# ============================================================================
# Equilibrium core (molalities in, pH out)
# ============================================================================


@dataclass(frozen=True)
class Equilibrium:
    """Solution of the charge balance for species at given molalities."""

    ph: float
    ionic_strength: float
    activity: ActivityModel
    converged: bool = True


class PHOutOfRange(ValueError):
    """The charge balance has no root on the modelled pH scale."""

    def __init__(self, above: bool) -> None:
        side = f"above {PH_MAX:g}" if above else f"below {PH_MIN:g}"
        super().__init__(f"charge balance root lies {side}")
        self.above = above


def equilibrium_ph(
    systems: Sequence[tuple[AcidBaseSpecies, float]],
    activity: ActivityModel = "davies",
) -> Equilibrium:
    """Solve the charge balance for ``(species, molality)`` pairs.

    Molality is mol per kg of water. Rows that share an acid system are pooled
    first (see ``AcidBaseSpecies.acid_system``). Raises ``PHOutOfRange`` when
    the balance has no root between ``PH_MIN`` and ``PH_MAX``.
    """
    pooled = _pool(systems)
    if activity == "ideal":
        ph = _solve_fixed_activity(pooled, 0.0)
        return Equilibrium(ph, _ionic_strength(pooled, ph, 0.0), "ideal")

    ionic = 0.0
    ph = PH_MIN
    for _ in range(200):
        log_gamma_unit = _davies_log_gamma_unit(ionic)
        ph = _solve_fixed_activity(pooled, log_gamma_unit)
        updated = _ionic_strength(pooled, ph, log_gamma_unit)
        if abs(updated - ionic) < 1e-12 + 1e-9 * updated:
            return Equilibrium(ph, updated, "davies")
        # Half-step damping: the plain fixed point oscillates at high ionic
        # strength, where the Davies linear term turns the coefficient over.
        ionic = 0.5 * (ionic + updated)
    return Equilibrium(ph, ionic, "davies", converged=False)


def _davies_log_gamma_unit(ionic_strength: float) -> float:
    """-log10 of the activity coefficient of a singly charged ion."""
    root = math.sqrt(ionic_strength)
    return DAVIES_A * (root / (1.0 + root) - DAVIES_LINEAR_TERM * ionic_strength)


def _state_fractions(
    pkas: Sequence[float], charge_protonated: int, ph: float, log_gamma_unit: float,
) -> list[float]:
    """Fraction of a polyprotic system in each protonation state.

    State j has released j protons and carries charge z0 - j. On the activity
    pH scale the step j constant becomes pKa_j + A' (2q - 1), with q the charge
    of the protonated side of the step and A' the singly charged -log gamma.
    """
    logs = [0.0]
    for j, pka in enumerate(pkas, start=1):
        q = charge_protonated - (j - 1)
        conditional_pka = pka + log_gamma_unit * (2 * q - 1)
        logs.append(logs[-1] + ph - conditional_pka)
    top = max(logs)
    weights = [10.0 ** (v - top) for v in logs]
    total = sum(weights)
    return [w / total for w in weights]


@dataclass(frozen=True)
class _AcidSystem:
    """One acid's protonation ladder with the molality of every row that
    carries it, pooled so its solubility limit applies once."""

    pkas: tuple[float, ...]
    charge_protonated: int
    intrinsic_solubility: float | None
    molality: float


@dataclass(frozen=True)
class _Pooled:
    """The charge-balance inputs: acid systems, plus the fixed charges
    (spectator ions and strong acids or bases) summed over all rows."""

    systems: tuple[_AcidSystem, ...]
    fixed_charge: float
    fixed_charge_squared: float


def _pool(rows: Sequence[tuple[AcidBaseSpecies, float]]) -> _Pooled:
    """Merge rows by acid system. An acid and its salt dissolve into the same
    pool: capping each at the full solubility would let twice the solubility
    dissolve and read the pH low."""
    groups: dict[str, list[tuple[AcidBaseSpecies, float]]] = {}
    fixed_charge = 0.0
    fixed_squared = 0.0
    for species, molality in rows:
        fixed_charge += molality * sum(species.spectators)
        fixed_squared += molality * sum(z * z for z in species.spectators)
        if species.pkas:
            groups.setdefault(species.system_key, []).append((species, molality))
        else:
            fixed_charge += molality * species.charge_protonated
            fixed_squared += molality * species.charge_protonated ** 2

    systems = []
    for key, members in groups.items():
        first = members[0][0]
        if any(s.pkas != first.pkas or s.charge_protonated != first.charge_protonated
               for s, _ in members):
            raise ValueError(f"rows sharing acid system {key!r} disagree on its pKa ladder")
        caps = {s.intrinsic_solubility for s, _ in members} - {None}
        if len(caps) > 1:
            raise ValueError(f"rows sharing acid system {key!r} disagree on its solubility")
        systems.append(_AcidSystem(
            pkas=first.pkas,
            charge_protonated=first.charge_protonated,
            intrinsic_solubility=caps.pop() if caps else None,
            molality=sum(m for _, m in members),
        ))
    return _Pooled(tuple(systems), fixed_charge, fixed_squared)


def _dissolved_total(system: _AcidSystem, fractions: list[float]) -> float:
    """Dissolved molality of the acid system, after any neutral-form solid."""
    cap = system.intrinsic_solubility
    if cap is None:
        return system.molality
    neutral = fractions[system.charge_protonated]
    if neutral * system.molality <= cap:
        return system.molality
    return cap / neutral


def _charge_balance(pooled: _Pooled, ph: float, log_gamma_unit: float) -> float:
    hydrogen = 10.0 ** (-ph + log_gamma_unit)
    hydroxide = 10.0 ** (ph - PKW_25C + log_gamma_unit)
    balance = hydrogen - hydroxide + pooled.fixed_charge
    for system in pooled.systems:
        fractions = _state_fractions(system.pkas, system.charge_protonated, ph, log_gamma_unit)
        released = sum(j * f for j, f in enumerate(fractions))
        balance += _dissolved_total(system, fractions) * (system.charge_protonated - released)
    return balance


def _solve_fixed_activity(pooled: _Pooled, log_gamma_unit: float) -> float:
    lo, hi = PH_MIN, PH_MAX
    if _charge_balance(pooled, lo, log_gamma_unit) < 0:
        raise PHOutOfRange(above=False)
    if _charge_balance(pooled, hi, log_gamma_unit) > 0:
        raise PHOutOfRange(above=True)
    while hi - lo > 1e-10:
        mid = 0.5 * (lo + hi)
        if _charge_balance(pooled, mid, log_gamma_unit) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ionic_strength(pooled: _Pooled, ph: float, log_gamma_unit: float) -> float:
    total = 10.0 ** (-ph + log_gamma_unit) + 10.0 ** (ph - PKW_25C + log_gamma_unit)
    total += pooled.fixed_charge_squared
    for system in pooled.systems:
        fractions = _state_fractions(system.pkas, system.charge_protonated, ph, log_gamma_unit)
        total += _dissolved_total(system, fractions) * sum(
            f * (system.charge_protonated - j) ** 2 for j, f in enumerate(fractions)
        )
    return 0.5 * total


# ============================================================================
# Ledger: mass fractions in, species and refusals out
# ============================================================================

_WORST_CASE_BASE = AcidBaseSpecies(name="worst-case unmodelled base", formula="NaOH", spectators=(1,))


@dataclass
class _Ledger:
    water_pct: float
    entries: list[tuple[AcidBaseSpecies, float]] = field(default_factory=list)
    unknown_bases: list[Ingredient] = field(default_factory=list)
    cosolvents: list[Ingredient] = field(default_factory=list)
    assumed_inert: list[str] = field(default_factory=list)
    oil_phase_acids: list[str] = field(default_factory=list)
    aqueous_carriers: list[str] = field(default_factory=list)
    # Water brought in by hydrates and aqueous solutions, already in water_pct.
    carried_water_pct: float = 0.0
    # Rows that may be water, by how much, because the name leaves it open. Not
    # in water_pct: the pH is solved with and without them (_solve_ledger).
    open_water: list[tuple[str, float]] = field(default_factory=list)
    open_water_counted: bool = False
    read_as: list[str] = field(default_factory=list)
    # Bases and salts with a strength whose carrier the name does not state.
    unstated_carriers: list[str] = field(default_factory=list)
    # Free acids whose stated form could not be read; left out.
    unread_acids: list[str] = field(default_factory=list)
    # Bases and salts whose stated form could not be read; unmodelled.
    unread_bases: list[str] = field(default_factory=list)
    # Bases listed at 0% or q.s.: the pH will be adjusted with them, so the
    # composition as written does not fix it.
    adjusted_by: list[tuple[str, AcidBaseSpecies | None]] = field(default_factory=list)

    def systems(self, extra_water_pct: float = 0.0) -> list[tuple[AcidBaseSpecies, float]]:
        water_kg = (self.water_pct + extra_water_pct) / 1000.0
        return [(sp, pct / sp.molar_mass / water_kg) for sp, pct in self.entries]


def _as_ingredients(ingredients: Formula | Iterable[IngredientLike]) -> list[Ingredient]:
    if isinstance(ingredients, Formula):
        return list(ingredients.ingredients)
    return list(Formula(ingredients=list(ingredients)).ingredients)


def _build_ledger(
    ingredients: list[Ingredient],
    registry: Mapping[str, AcidBaseSpecies],
    assume_inert: Iterable[str],
) -> _Ledger:
    inert = {n.upper().strip() for n in assume_inert}
    ledger = _Ledger(water_pct=0.0)
    for ing in ingredients:
        key = _key(ing)
        species = registry.get(key)
        if species is None and _is_plain_water(key):
            ledger.water_pct += ing.percentage
            continue
        # A name that states a hydrate or a strength ("Sodium Citrate
        # Dihydrate", "Sodium Hydroxide (50% solution)") is the substance it
        # names, at the dose that form delivers.
        form = RawMaterialForm(name=key, substance=key)
        if species is None:
            form = read_form(key)
            if form.stated and key not in inert:
                species = registry.get(form.substance.upper())
        if (species is None and key not in inert and _AQUEOUS_CARRIER.search(form.substance)
                and not _PLAUSIBLE_BASE.search(key)):
            # A botanical water, diluted or not, is all water. The guard comes
            # first: "Water (and) Sodium Lactate" is not a botanical water.
            ledger.water_pct += ing.percentage
            ledger.aqueous_carriers.append(ing.inci_name)
            continue
        unread = _why_unread(form, species) if species is not None else ""
        if _QUANTUM_SATIS.search(ing.inci_name) or ing.percentage == 0:
            # 0% is how a formula sheet writes q.s. A free acid there can only
            # lower the pH and changes nothing here; a base there means the pH
            # is set by adjustment, which no composition check can contradict.
            is_base = (species.base_equivalents > 0 if species is not None and not unread
                       else key not in inert and bool(_PLAUSIBLE_BASE.search(key)))
            if is_base:
                # A dose can be worked out only for a base the name identifies.
                known = (species if species is not None and species.base_equivalents > 0
                         and not form.carrier and not _names_several_salts(form, species) else None)
                ledger.adjusted_by.append((ing.inci_name, known))
        elif species is None:
            _add_unmodelled(ledger, ing, key, form, vouched=key in inert)
        elif unread:
            _add_unread(ledger, ing, key, form, species, unread)
        else:
            _add_modelled(ledger, ing, form, species, inert)
    return ledger


def _add_modelled(
    ledger: _Ledger, ing: Ingredient, form: RawMaterialForm, species: AcidBaseSpecies, inert: set[str],
) -> None:
    split = form.split(ing.percentage, species.formula)
    # The water a name states joins the water phase wherever the row is listed.
    ledger.water_pct += split.water_pct
    ledger.carried_water_pct += split.water_pct
    if form.stated:
        ledger.read_as.append(_read_as(ing, species.name, split, form))
    # An acid held in the oil phase does not titrate the water; skipping it can
    # only raise the computed pH. A base is counted wherever it is listed,
    # because skipping one could lower it.
    if species.base_equivalents <= 0 and _in_oil_phase(ing):
        ledger.oil_phase_acids.append(ing.inci_name)
        return
    ledger.entries.append((species, split.substance_pct))
    if split.unstated_pct > 0:
        ledger.open_water.append((ing.inci_name, split.unstated_pct))
        if not species.is_free_acid and not form.solution:
            # Beside a base or a salt the rest may be base as well
            # ("Triethanolamine 85%" is made up with diethanolamine).
            rest = ing.model_copy(update={
                "inci_name": f"rest of {ing.inci_name}", "percentage": split.unstated_pct,
            })
            if rest.inci_name.upper() in inert:
                ledger.assumed_inert.append(rest.inci_name)
            else:
                ledger.unknown_bases.append(rest)
                ledger.unstated_carriers.append(f"{ing.inci_name} ({split.unstated_pct:.3g}%)")


def _add_unread(
    ledger: _Ledger, ing: Ingredient, key: str, form: RawMaterialForm, species: AcidBaseSpecies,
    unread: str,
) -> None:
    """A modelled substance whose dose the name does not give. Only a free acid
    may be left out, and only when nothing else in the name could be a base
    ("Lactic Acid (30% in Sodium Lactate)", "Salicylic Acid (30% in TEA)")."""
    reason = f"{ing.inci_name} ({unread})"
    if species.is_free_acid and not _PLAUSIBLE_BASE.search(key) and _is_known_carrier(form.carrier):
        ledger.unread_acids.append(reason)
        # It may be mostly water, and dropping that would concentrate the rest.
        if _may_hold_water(ing, form):
            ledger.open_water.append((ing.inci_name, ing.percentage))
        if _names_cosolvent(form):
            ledger.cosolvents.append(ing)
    else:
        ledger.unknown_bases.append(ing)
        ledger.unread_bases.append(reason)


def _add_unmodelled(
    ledger: _Ledger, ing: Ingredient, key: str, form: RawMaterialForm, vouched: bool,
) -> None:
    """An ingredient the table does not model: its water joins the water phase,
    and the rest faces the base guard unless the caller vouches for it."""
    if form.strength is not None:
        rest = ing.percentage * (1.0 - form.strength)
        split = RawMaterialSplit(
            substance_pct=ing.percentage * form.strength,
            carrier_water_pct=rest if form.aqueous else 0.0,
            unstated_pct=0.0 if form.aqueous else rest,
        )
        ledger.water_pct += split.water_pct
        ledger.carried_water_pct += split.water_pct
        ledger.read_as.append(_read_as(ing, form.substance, split, form))
        if split.unstated_pct > 0 and _may_hold_water(ing, form):
            ledger.open_water.append((ing.inci_name, split.unstated_pct))
    elif form.problem and _may_hold_water(ing, form):
        ledger.open_water.append((ing.inci_name, ing.percentage))
    if _names_cosolvent(form):
        ledger.cosolvents.append(ing)
    if vouched:
        ledger.assumed_inert.append(ing.inci_name)
    elif _PLAUSIBLE_BASE.search(key) or (
            # An acid the table does not have, in a carrier that may be a base:
            # "Malic Acid (30% in TEA)".
            re.search(r"\bACID\b", form.substance) and not _is_known_carrier(form.carrier)):
        ledger.unknown_bases.append(ing)


def _why_unread(form: RawMaterialForm, species: AcidBaseSpecies) -> str:
    """Why the stated form gives no dose of ``species`` to rely on, or ""."""
    if form.problem:
        return form.problem
    if _names_several_salts(form, species):
        return "several salts go by this name, and the form does not say which"
    return ""


def _names_several_salts(form: RawMaterialForm, species: AcidBaseSpecies) -> bool:
    return form.stated and species.generic_name and form.substance.upper() == species.name.upper()


def _carrier_has_water(carrier: str) -> bool:
    return bool(_AQUEOUS_CARRIER.search(carrier) or re.search(r"\bH2O\b", carrier))


def _is_known_carrier(carrier: str) -> bool:
    """True when every part of a named carrier is one that cannot be a base:
    water, a cosolvent or an oil."""
    parts = [p.strip() for p in re.split(r"\bAND\b|[/&+]", carrier) if p.strip()]
    return all(
        p in COSOLVENT_NAMES or _carrier_has_water(p) or _ALCOHOLIC_CARRIER.search(p)
        or _OIL_CARRIER.search(p) for p in parts
    )


def _may_hold_water(ing: Ingredient, form: RawMaterialForm) -> bool:
    """Whether what the name leaves unsaid could be water. In an oil phase a
    solvent nobody named is taken as oil."""
    if form.carrier:
        return _carrier_has_water(form.carrier)
    return form.aqueous or not _in_oil_phase(ing)


def _names_cosolvent(form: RawMaterialForm) -> bool:
    parts = [p.strip() for p in re.split(r"\bAND\b|[/&+]", form.carrier)]
    return (form.substance in COSOLVENT_NAMES or any(p in COSOLVENT_NAMES for p in parts)
            or bool(_ALCOHOLIC_CARRIER.search(form.carrier)))


def _in_oil_phase(ing: Ingredient) -> bool:
    return bool(ing.phase and _OIL_PHASE.search(ing.phase))


def _read_as(ing: Ingredient, substance: str, split: RawMaterialSplit, form: RawMaterialForm) -> str:
    text = f"{ing.inci_name} {ing.percentage:g}% as {split.substance_pct:.3g}% {substance}"
    if split.water_pct > 0:
        text += f" and {split.water_pct:.3g}% water"
    if split.unstated_pct > 0:
        text += f" and {split.unstated_pct:.3g}% " + ("solvent" if form.solution else "not stated")
    return text


def _key(ing: Ingredient) -> str:
    """Upper-case name with any q.s. annotation removed, for table lookup."""
    return " ".join(_QUANTUM_SATIS.sub("", ing.inci_name).upper().split())


def _is_plain_water(key: str) -> bool:
    """True for water under any of its INCI spellings ("Aqua/Water/Eau",
    "Water (Aqua)")."""
    parts = [p.strip() for p in re.split(r"[/()]", key) if p.strip()]
    return bool(parts) and all(p in WATER_NAMES for p in parts)


# ============================================================================
# Public API
# ============================================================================


@dataclass(frozen=True)
class PHSolution:
    """The pH a composition's acid-base ledger produces, or why there is none.

    When ``solved`` is False, ``ph`` is None and ``reason`` says why. Treat that
    as "nothing can be said", never as "no problem".
    """

    solved: bool
    ph: float | None = None
    reason: SolveFailure | None = None
    blocked_by: tuple[str, ...] = ()
    species: tuple[str, ...] = ()
    ionic_strength: float | None = None
    activity: ActivityModel = "davies"
    bounded_unknowns: tuple[str, ...] = ()
    unknown_base_shift: float = 0.0
    assumed_inert: tuple[str, ...] = ()
    adjusted_by: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    # The water the molalities are computed against (% w/w of the formula),
    # and the part of it brought in by hydrates and aqueous solutions.
    water_phase_pct: float | None = None
    carried_water_pct: float = 0.0
    read_as: tuple[str, ...] = ()

    def __str__(self) -> str:
        if not self.solved:
            lines = [f"Mixture pH: not solved ({_FAILURE_TEXT[self.reason or 'out_of_range']})"]
            if self.blocked_by:
                lines.append(f"  Blocked by: {', '.join(self.blocked_by)}")
            if self.reason == "unmodelled_base":
                lines.append(
                    "  An unmodelled base could raise the pH, so no bound can be given. "
                    "Add the species, or pass it in assume_inert if you know it is not a base."
                )
            for warning in self.warnings:
                lines.append(f"  Warning: {warning}")
            return "\n".join(lines)

        model = "Davies" if self.activity == "davies" else "ideal"
        before = " before adjustment" if self.adjusted_by else ""
        lines = [
            f"Mixture pH{before} (charge balance, {model} activity): {self.ph:.2f}",
            f"  Ionic strength: {self.ionic_strength:.3f} mol/kg",
            f"  Species: {', '.join(self.species)}",
        ]
        if self.read_as:
            lines.append(f"  Read as sold: {'; '.join(self.read_as)}")
            lines.append(
                f"  Water phase: {self.water_phase_pct:.2f}% w/w, {self.carried_water_pct:.2f}% "
                "of it carried in by hydrates and solutions"
            )
        if self.bounded_unknowns:
            lines.append(
                f"  Unmodelled, at most +{self.unknown_base_shift:.3f} pH even as the "
                f"strongest plausible base: {', '.join(self.bounded_unknowns)}"
            )
        if self.assumed_inert:
            lines.append(f"  Assumed inert by the caller: {', '.join(self.assumed_inert)}")
        if self.adjusted_by:
            lines.append(f"  Adjusted q.s. with: {', '.join(self.adjusted_by)} (not counted)")
        for warning in self.warnings:
            lines.append(f"  Warning: {warning}")
        return "\n".join(lines)


_FAILURE_TEXT: dict[str, str] = {
    "no_water": "no water phase",
    "no_modelled_species": "no modelled acid, base or salt",
    "unmodelled_base": "unmodelled base in the water phase",
    "out_of_range": f"charge balance has no root between pH {PH_MIN:g} and {PH_MAX:g}",
}


def solve_ph(
    ingredients: Formula | Iterable[IngredientLike],
    *,
    activity: ActivityModel = "davies",
    assume_inert: Iterable[str] = (),
    species: Mapping[str, AcidBaseSpecies] | None = None,
) -> PHSolution:
    """Solve the pH of a mixture's water phase by charge balance.

    Args:
        ingredients: a ``Formula``, or ingredients as ``(name, percent)``
            tuples, ``Ingredient`` objects or dicts. Percentages are w/w of
            the whole mixture, as sold: a name that states a hydrate or a
            strength is converted (``openmix.raw_material``), and any other
            name is read as the pure, anhydrous substance.
        activity: "davies" (default) or "ideal".
        assume_inert: names the caller vouches are not bases. They are
            reported back in ``assumed_inert``.
        species: a custom species table (see ``load_species``).

    Returns a ``PHSolution``. It refuses, rather than guesses, when the base
    ledger is not closed.
    """
    registry = species if species is not None else load_species()
    ledger = _build_ledger(_as_ingredients(ingredients), registry, assume_inert)
    return _solve_ledger(ledger, activity)


def _solve_ledger(ledger: _Ledger, activity: ActivityModel) -> PHSolution:
    """Solve without the water a name leaves open and with all of it, and keep
    the higher pH: more water raises an acidic formula's pH and lowers a basic
    one's, so neither reading is the upper bound for both."""
    solutions = [_solve_at_stated_water(reading, activity) for reading in _water_readings(ledger)]
    unsolved = [s for s in solutions if not s.solved]
    if unsolved:
        return unsolved[0]
    best = max(solutions, key=lambda s: (s.ph or 0.0) + s.unknown_base_shift)
    strongest = max(s.ionic_strength or 0.0 for s in solutions)
    if strongest > DAVIES_MAX_IONIC_STRENGTH >= (best.ionic_strength or 0.0):
        best = replace(best, warnings=(*best.warnings, (
            f"without the water the names leave open, ionic strength {strongest:.2f} mol/kg "
            f"exceeds the Davies range ({DAVIES_MAX_IONIC_STRENGTH})"
        )))
    return best


def _water_readings(ledger: _Ledger) -> list[_Ledger]:
    """The ledger with none and with all of the water its names leave open."""
    if not ledger.open_water:
        return [ledger]
    open_pct = sum(pct for _, pct in ledger.open_water)
    return [ledger, replace(
        ledger, water_pct=ledger.water_pct + open_pct,
        carried_water_pct=ledger.carried_water_pct + open_pct, open_water_counted=True,
    )]


def _upper_bound(ledger: _Ledger, activity: ActivityModel) -> float:
    """The highest pH a solved ledger allows, over both readings of its water.
    Past the Davies range the ideal value stands in where it is higher."""
    bounds = []
    for reading in _water_readings(ledger):
        solution = _solve_at_stated_water(reading, activity)
        ph = solution.ph or 0.0
        if activity == "davies" and (solution.ionic_strength or 0.0) > DAVIES_MAX_IONIC_STRENGTH:
            ph = max(ph, _solve_at_stated_water(reading, "ideal").ph or 0.0)
        bounds.append(ph + solution.unknown_base_shift)
    return max(bounds)


def _solve_at_stated_water(ledger: _Ledger, activity: ActivityModel) -> PHSolution:
    if ledger.water_pct <= 0:
        return PHSolution(
            solved=False, reason="no_water", activity=activity, warnings=tuple(_refusal_warnings(ledger)),
        )
    if not ledger.entries:
        reason: SolveFailure = "unmodelled_base" if ledger.unknown_bases else "no_modelled_species"
        return PHSolution(
            solved=False,
            reason=reason,
            blocked_by=tuple(i.inci_name for i in ledger.unknown_bases),
            activity=activity,
            warnings=tuple(_refusal_warnings(ledger)),
        )

    systems = ledger.systems()
    try:
        eq = equilibrium_ph(systems, activity)
    except ValueError:
        return PHSolution(solved=False, reason="out_of_range", activity=activity)

    bounded: tuple[str, ...] = ()
    shift = 0.0
    if ledger.unknown_bases:
        worst = _worst_case_shift(ledger, systems, eq, activity)
        if worst is None or worst > UNMODELLED_BASE_MAX_SHIFT:
            return PHSolution(
                solved=False,
                reason="unmodelled_base",
                blocked_by=tuple(i.inci_name for i in ledger.unknown_bases),
                activity=activity,
                warnings=tuple(_refusal_warnings(ledger)),
            )
        bounded = tuple(i.inci_name for i in ledger.unknown_bases)
        shift = worst

    seen: dict[str, None] = {}
    for sp, _ in ledger.entries:
        seen.setdefault(sp.name, None)

    return PHSolution(
        solved=True,
        ph=eq.ph,
        species=tuple(seen),
        ionic_strength=eq.ionic_strength,
        activity=activity,
        bounded_unknowns=bounded,
        unknown_base_shift=shift,
        assumed_inert=tuple(ledger.assumed_inert),
        adjusted_by=tuple(name for name, _ in ledger.adjusted_by),
        warnings=tuple(_warnings(ledger, eq)),
        water_phase_pct=ledger.water_pct,
        carried_water_pct=ledger.carried_water_pct,
        read_as=tuple(ledger.read_as),
    )


def _worst_case_shift(
    ledger: _Ledger,
    systems: list[tuple[AcidBaseSpecies, float]],
    eq: Equilibrium,
    activity: ActivityModel,
) -> float | None:
    """How far every unmodelled base together could raise the pH if each
    delivered the most base any formulating substance can per gram. None when
    that would push the pH off the modelled scale."""
    grams = sum(i.percentage for i in ledger.unknown_bases)
    worst_molality = grams * MAX_BASE_EQUIVALENTS_PER_G / (ledger.water_pct / 1000.0)
    try:
        worst = equilibrium_ph([*systems, (_WORST_CASE_BASE, worst_molality)], activity)
    except ValueError:
        return None
    return worst.ph - eq.ph


def _refusal_warnings(ledger: _Ledger) -> list[str]:
    out = []
    if ledger.unread_bases:
        out.append(f"dose not readable from the name: {', '.join(ledger.unread_bases)}")
    if ledger.water_pct <= 0 and ledger.open_water:
        names = ", ".join(name for name, _ in ledger.open_water)
        out.append(f"the only possible water is in rows whose names do not say how much: {names}")
    return out


def _warnings(ledger: _Ledger, eq: Equilibrium) -> list[str]:
    out: list[str] = _refusal_warnings(ledger)
    if eq.ionic_strength > DAVIES_MAX_IONIC_STRENGTH:
        out.append(
            f"ionic strength {eq.ionic_strength:.2f} mol/kg exceeds the Davies range "
            f"({DAVIES_MAX_IONIC_STRENGTH}); activity corrections are approximate"
        )
    if not eq.converged:
        out.append("ionic strength iteration did not converge")
    if ledger.cosolvents:
        names = ", ".join(f"{i.inci_name} {i.percentage:g}%" for i in ledger.cosolvents)
        out.append(
            f"cosolvents present ({names}); pKa values are for pure water and organic "
            "cosolvents raise carboxylic-acid pKa, so the true pH may sit above the computed one"
        )
    if ledger.oil_phase_acids:
        out.append(f"acids in the oil phase not counted: {', '.join(ledger.oil_phase_acids)}")
    if ledger.aqueous_carriers:
        out.append(
            f"counted as water: {', '.join(ledger.aqueous_carriers)}; the acids, salts or "
            "alcohol a botanical water or juice carries are not modelled"
        )
    if ledger.open_water:
        names = ", ".join(f"{name} ({pct:.3g}%)" for name, pct in ledger.open_water)
        choice = "counted as water" if ledger.open_water_counted else "not counted as water"
        out.append(
            f"may be water, the name does not say: {names}; {choice}, the reading that gives "
            "the higher pH"
        )
    if ledger.unstated_carriers:
        out.append(
            f"strength stated without its carrier: {', '.join(ledger.unstated_carriers)}; "
            "beside a base or a salt the rest is also taken as a possible base"
        )
    if ledger.unread_acids:
        out.append(
            f"acid left out, its dose not readable: {', '.join(ledger.unread_acids)}; "
            "more acid can only lower the pH"
        )
    return out


@dataclass(frozen=True)
class DeclaredPHCheck:
    """Whether a declared pH is one the composition can reach.

    ``verdict``:
      consistent   the computed pH is within ``tolerance`` of the declared one.
      unreachable  the declared pH exceeds the computed upper bound by more
                   than ``tolerance``. Unmodelled free acids would only lower
                   the true pH further, so this holds when free acids are
                   missing from the list.
                   ``base_to_reach`` is the dose (% w/w, displacing water) of
                   ``base`` that brings the computed pH to the declared value.
      needs_acid   the declared pH is below the computed one by more than
                   ``tolerance``: reachable by adding acid, or explained by an
                   acid the solver does not model. Not a contradiction.
      adjusted     a base is listed at 0% or q.s., so the pH is set by
                   adjustment and the declared value cannot be assessed from
                   the composition. ``solution`` is the pH before adjustment;
                   ``base_to_reach`` estimates the q.s. dose when the adjuster
                   is a modelled base and the target lies above that pH.
      unsolved     no pH could be computed; see ``solution.reason``.
    """

    declared_ph: float
    solution: PHSolution
    verdict: Verdict
    reachable: bool | None
    tolerance: float
    bound_ph: float | None = None
    base: str = "Sodium Hydroxide"
    base_to_reach: float | None = None

    def __str__(self) -> str:
        if self.verdict == "unsolved":
            return f"Declared pH {self.declared_ph:g}: cannot check.\n{self.solution}"
        if self.verdict == "adjusted":
            lines = [
                f"Declared pH {self.declared_ph:g}: set by adjustment "
                f"({', '.join(self.solution.adjusted_by)} q.s.), so not assessable from the "
                f"composition. Before adjustment it solves to {self.solution.ph:.2f}."
            ]
            if self.base_to_reach is not None:
                lines.append(
                    f"  Estimated q.s.: {self.base_to_reach:.2f}% w/w {self.base} (displacing water)."
                )
            lines.append(str(self.solution))
            return "\n".join(lines)
        head = {
            "consistent": (
                f"Declared pH {self.declared_ph:g}: consistent with the composition "
                f"(computed {self.solution.ph:.2f}, tolerance {self.tolerance:g})."
            ),
            "unreachable": (
                f"Declared pH {self.declared_ph:g}: UNREACHABLE. The composition's upper bound "
                f"is pH {self.bound_ph:.2f}, more than the {self.tolerance:g} tolerance below "
                f"it; free acids the solver does not model could only lower it further."
            ),
            "needs_acid": (
                f"Declared pH {self.declared_ph:g}: below the computed {self.solution.ph:.2f}. "
                f"Reachable by adding acid, or explained by an acid the solver does not model."
            ),
        }[self.verdict]
        lines = [head]
        if self.verdict == "unreachable":
            if self.base_to_reach is not None:
                lines.append(
                    f"  {self.base} to reach it: {self.base_to_reach:.2f}% w/w (displacing water)."
                )
            else:
                lines.append(f"  {self.base} cannot reach it within the water budget.")
        lines.append(str(self.solution))
        return "\n".join(lines)


def check_declared_ph(
    ingredients: Formula | Iterable[IngredientLike],
    declared_ph: float | None = None,
    *,
    tolerance: float = DEFAULT_REACHABILITY_TOLERANCE,
    base: str = "Sodium Hydroxide",
    activity: ActivityModel = "davies",
    assume_inert: Iterable[str] = (),
    species: Mapping[str, AcidBaseSpecies] | None = None,
) -> DeclaredPHCheck:
    """Check a declared pH against the pH the composition produces.

    ``declared_ph`` defaults to ``formula.target_ph`` when a ``Formula`` is
    passed. See ``DeclaredPHCheck`` for the verdicts. ``tolerance`` defaults
    to ``DEFAULT_REACHABILITY_TOLERANCE`` (0.5 pH, a policy margin, not a
    measured error). When the ionic strength exceeds the Davies range, the
    verdict uses the higher of the Davies and ideal values, and the worst-case
    shift of any bounded unmodelled base is added to the upper bound.
    """
    if declared_ph is None and isinstance(ingredients, Formula):
        declared_ph = ingredients.target_ph
    if declared_ph is None:
        raise ValueError("declared_ph is required when the formula has no target_ph")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    registry = species if species is not None else load_species()
    base_key = base.upper().strip()
    if base_key not in registry or registry[base_key].base_equivalents <= 0:
        raise ValueError(f"{base!r} is not a modelled base")

    ledger = _build_ledger(_as_ingredients(ingredients), registry, assume_inert)
    solution = _solve_ledger(ledger, activity)
    if not solution.solved or solution.ph is None:
        return DeclaredPHCheck(declared_ph, solution, "unsolved", None, tolerance, base=base)

    # A base dose is worked out against the water phase the solution used.
    solved_ledger = replace(ledger, water_pct=solution.water_phase_pct or ledger.water_pct)
    if ledger.adjusted_by:
        adjuster = next((sp for _, sp in ledger.adjusted_by if sp is not None), None)
        dose = None
        if adjuster is not None and declared_ph > solution.ph:
            dose = _base_to_reach(solved_ledger, adjuster, declared_ph, activity)
        return DeclaredPHCheck(
            declared_ph, solution, "adjusted", None, tolerance, solution.ph,
            adjuster.name if adjuster is not None else base, dose,
        )

    bound = _upper_bound(ledger, activity)
    if declared_ph > bound + tolerance:
        dose = _base_to_reach(solved_ledger, registry[base_key], declared_ph, activity)
        return DeclaredPHCheck(
            declared_ph, solution, "unreachable", False, tolerance, bound, base, dose,
        )
    if declared_ph < solution.ph - tolerance:
        return DeclaredPHCheck(declared_ph, solution, "needs_acid", True, tolerance, bound, base)
    return DeclaredPHCheck(declared_ph, solution, "consistent", True, tolerance, bound, base)


def _base_to_reach(
    ledger: _Ledger, base: AcidBaseSpecies, target_ph: float, activity: ActivityModel,
) -> float | None:
    """Dose of ``base`` (% w/w, displacing water) that brings the pH to target."""

    def reaches(dose: float) -> bool:
        trial = replace(ledger, entries=[*ledger.entries, (base, dose)])
        try:
            return equilibrium_ph(trial.systems(extra_water_pct=-dose), activity).ph >= target_ph
        except PHOutOfRange as exc:
            return exc.above

    # Double from a trace dose until the target is passed; the base can never
    # displace more water than the formula has.
    lo, hi = 0.0, 1e-3
    while not reaches(hi):
        lo, hi = hi, 2.0 * hi
        if hi >= ledger.water_pct:
            return None
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    return hi
