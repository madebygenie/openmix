# Changelog

Notable changes to OpenMix. Versions follow [semantic versioning](https://semver.org/);
before 1.0, a minor version may change public APIs. Releases before 0.4.0 are
recorded in the git history.

## [0.4.0] - 2026-11-01

The deterministic physics layer grows two tools that compute what a formula
states: its pH, and the elemental or vitamin dose its ingredients deliver.

### Added

- `openmix.mixture_ph`: pH of a mixture's water phase by charge balance over
  polyprotic acids, their salts, amines and strong bases, with Davies activity
  iterated to self-consistent ionic strength (or ideal, on request).
  `solve_ph`, `check_declared_ph` and the molality-level `equilibrium_ph`.
  - Verdicts: consistent, unreachable (with the base dose that would reach the
    target), needs acid, adjusted (a base listed at 0% or q.s., so the pH is
    set by adjustment and not assessed), unsolved. "Unreachable" means more
    than a tolerance (default 0.5 pH, a policy margin) above the computed
    upper bound.
  - Free acids may be missing from the ledger. An unmodelled ingredient whose
    name marks it as a base, a salt, an acid salt or a zwitterion blocks the
    solve unless a worst-case bound shows it cannot move the pH by more than
    0.05; that worst-case shift is added to the bound. The computed pH is then
    an upper bound, as good as the ingredient names it is given.
  - An acid and its salts share one solubility limit. Sparingly soluble acids
    dissolve only to their intrinsic solubility.
  - Every INCI spelling of water counts as water; botanical waters and juices
    count too, with a caveat.
- `knowledge/data/acid_base_species.yaml`: 42 species, every pKa and
  solubility cited, chosen by stated rules (highest well-sourced pKa, lowest
  attributed solubility at 25 C, unverified free acids left out).
- `openmix.dose_basis`: `convert_dose` from a salt, ester or complex to its
  elemental or vitamin-activity basis (zinc, magnesium, calcium, iron and other
  minerals; RAE, alpha-tocopherol, ascorbic acid, DFE). Names that cover
  several hydrates or forms return every candidate; unlisted forms and forms
  with no established conversion (methylfolate, the cobalamins) return
  "unknown" with the reason. `knowledge/data/dose_basis.yaml`: 46 conversions,
  each printed with its full citation.
- `openmix.knowledge.atomic_weights`: molar mass and mass fraction from a
  molecular formula, using the CIAAW 2024 abridged standard atomic weights.
- `observe()`: when a target pH is set, a formula-level observation says
  whether the composition can reach it, carrying the solver's caveats.
- MCP tools `solve_mixture_ph` (with `tolerance`) and `convert_dose_basis`
  (10 tools in all).
- CLI commands `openmix ph` (`--tolerance`; exits 1 when the declared pH is
  unreachable) and `openmix dose` (exits 1 when the form is ambiguous or
  unknown).
- `docs/roadmap-q4-2026.md`: water budget and solubility, a stated-versus-
  computed benchmark, and the plan for a second paper.

### Changed

- `observe()` adds a pH observation for formulas with a target pH and a
  modelled acid or base. An unreachable target is a discrepancy, so in
  engineering mode the concern count of such a formula rises by one.
- `mcp` is now a declared optional dependency: `pip install "openmix[mcp]"`
  (also in `dev` and `all`). It is pinned below 2, because mcp 2 renamed
  FastMCP and the server does not import under it.
- Ruff's lint rules are named explicitly (E4, E7, E9, F), so the lint gate no
  longer moves with ruff's defaults.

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
- Test suite: 197 to 424 tests.
