# Changelog

Notable changes to OpenMix. Versions follow [semantic versioning](https://semver.org/);
before 1.0, a minor version may change public APIs. Releases before 0.4.0 are
recorded in the git history.

## [0.4.0] - Unreleased

The deterministic physics layer grows two tools that compute what a formula
states: its pH, and the elemental or vitamin dose its ingredients deliver.

### Added

- `openmix.mixture_ph`: pH of a mixture's water phase by charge balance over
  polyprotic acids, their salts, amines and strong bases, with Davies activity
  iterated to self-consistent ionic strength (or ideal, on request).
  `solve_ph`, `check_declared_ph` (consistent / unreachable / needs acid /
  adjusted / unsolved, with the base dose that reaches an unreachable target;
  a base listed at 0% or q.s. means the pH is adjusted, not assessed) and the
  molality-level `equilibrium_ph`. Free acids may be missing from the ledger;
  an unmodelled ingredient whose name marks it as a base, a salt, an acid salt
  or a zwitterion blocks the solve unless a worst-case bound shows it cannot
  move the pH by more than 0.05. The computed pH is then an upper bound, as
  good as the ingredient names it is given. Sparingly soluble acids dissolve only to their intrinsic
  solubility.
- `knowledge/data/acid_base_species.yaml`: 41 species, every pKa and
  solubility cited, chosen by a stated rule (highest published pKa, lowest
  solubility, unverified acids left out).
- `openmix.dose_basis`: `convert_dose` from a salt, ester or complex to its
  elemental or vitamin-activity basis (zinc, magnesium, calcium, iron and other
  minerals; RAE, alpha-tocopherol, ascorbic acid, DFE). Ambiguous names return
  every candidate; unlisted forms and forms with no established conversion
  return "unknown" with the reason. `knowledge/data/dose_basis.yaml`: 46
  conversions, each printed with its full citation.
- `openmix.knowledge.atomic_weights`: molar mass and mass fraction from a
  molecular formula, using the CIAAW 2024 abridged standard atomic weights.
- `observe()`: when a target pH is set, a formula-level observation says
  whether the composition can reach it.
- MCP tools `solve_mixture_ph` and `convert_dose_basis` (10 tools in all).
- CLI commands `openmix ph` (exits 1 when the declared pH is unreachable) and
  `openmix dose` (exits 1 when the form is ambiguous or unknown).
- `docs/roadmap-q4-2026.md`: water budget and solubility, a stated-versus-
  computed benchmark, and the plan for a second paper.

### Changed

- `observe()` adds a pH observation for formulas with a target pH and a
  modelled acid or base. An unreachable target is a discrepancy, so in
  engineering mode the concern count of such a formula rises by one.
- `mcp` is now a declared optional dependency: `pip install "openmix[mcp]"`
  (also in `dev` and `all`). It is pinned below 2, because mcp 2 renamed
  FastMCP and the server does not import under it.

### Fixed

- The README `observe()` example showed output from an earlier release.
- The `observe_formulation` MCP tool described 258 interaction rules; there
  are 273.

### Validation

- NBS/NIST standard buffers (Staples & Bates 1969): within 0.024 pH.
- McIlvaine citrate-phosphate table (1921): computed pH reads high on every
  row, by 0.03 to 0.20, across pH 2.2 to 8.0.
- Saturated salicylic acid (Merck Index, pH 2.4): 2.44. Saturated benzoic
  acid (Merck Index, pH 2.8 at 25 C): 2.88, 0.08 high and not explained.
- Test suite: 197 to 364 tests.
