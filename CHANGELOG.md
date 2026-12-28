# Changelog

Notable changes to OpenMix. Versions follow [semantic versioning](https://semver.org/);
before 1.0, a minor version may change public APIs. Releases before 0.4.0 are
recorded in the git history.

## [Unreleased]

The pH solver reads a raw material's name for the form it is sold in, and
counts the water that form carries.

### Added

- `openmix.raw_material`: `read_form` reads the form a raw material's name
  states: a hydrate (hemihydrate to dodecahydrate), "anhydrous", a strength
  ("70%", "50% w/w"), and whether the rest is water ("aqueous", "aq.", "in
  water"). "Solution" alone says it is dissolved and not in what.
  `RawMaterialForm.split` gives what a dose
  delivers: the substance, its water of crystallisation (from the anhydrous
  formula and the CIAAW atomic weights) and its carrier water. A form that
  gives no dose sets `problem` and leaves the strength and water count empty:
  "hydrate" with no count, a solution with no strength, a strength given as a
  limit, a range or by volume, a carrier other than plain water. Nothing is
  inferred from how a raw material is usually sold.
- Ammonia (also read from "Ammonium Hydroxide") and ammonium chloride in the
  pH solver, with the ammonium pKa measured by Bates and Pinching (NBS, 1949).
  Against the 19 buffer cells that pKa was measured in, the solver reads 0.003
  to 0.026 low, more so as the buffer gets stronger.
- A check of the pH solver against 111 NBS data points (1943 to 1955): 75
  cells of phosphate buffer with sodium chloride, and 36 points from smoothed
  tables of KH2PO4 with sodium hydroxide and of potassium chloride with
  hydrochloric acid. The pass mark, set beforehand, was 0.05 at an ionic
  strength of up to 0.5 mol/kg, and about 30 of 110 missed it. In phosphate
  buffers the solver reads high, by up to 0.15 at 0.45 mol/kg and 0.18 at
  0.60, and without added salt by 0.13 at 0.4. KH2PO4 almost neutralised with
  sodium hydroxide reads up to 0.072 low. The README gives the figures.
- `examples/preprint/audit_de_interact.py`: an audit of the two public
  DE-INTERACT files as a benchmark for drug-excipient compatibility. It counts
  repeated rows, reproduces the split in the authors' notebook, scores lookup
  tables that see one ID and no structure, and compares a random forest given
  both fingerprints with one given a single molecule's. It prints every figure
  the loader's description gives. The files are not redistributed.
- `openmix.benchmarks.pair_shortcuts`: checks for a benchmark whose examples
  are pairs with a binary label. `distinct_pairs` keeps one example per pair,
  `folds` holds out whole IDs on either side, and `shortcut_table` scores two
  lookup tables, each keyed on one ID, that hold no structure. A model has
  shown that it uses the pair only where it beats both tables on IDs it has
  not seen. `DrugExcipientCompatibility` has the same three as methods.
  `examples/run_drug_excipient_clean_eval.py` prints a random forest on the
  DE-INTERACT fingerprints beside the two tables: with whole drugs held out,
  the forest reaches an AUROC of 0.777 and the excipient-ID table 0.848.
- `examples/preprint/label_sources.py`: a check of where the labels in the
  DE-INTERACT file come from. The article says its compatible pairs are the
  excipients on the FDA label of a reference listed drug. The script counts
  how many excipients each drug is paired with, then compares each drug's
  compatible excipients with the ingredient lists of FDA labels of that drug
  and of every other drug, from a snapshot of public data that
  `label_sources_fetch.py` builds. The rule for reading it was fixed before
  the run, and by that rule the claim that a compatible label mostly means a
  label listing is not supported: 30% of drugs match their own label better
  than 95% of other drugs' labels, where the rule asked for more than half.
  An excipient in a compatible pair is on a label of the same drug 41% of the
  time and on another drug's labels 23%; for incompatible pairs the two
  figures are 25% and 24%.
- `examples/preprint/audit_hang_2024.py`: the checks of the DE-INTERACT audit
  run on the data that Hang et al. (Int. J. Pharm. 2024) released with their
  code. The file is read from the authors' repository and is not copied here.
  The plan and two rules for reading it were fixed before any label was
  counted. 99% of the compatible pairs are in the DE-INTERACT file with the
  same label, and 191 of the 344 incompatible pairs are not in it. Under the
  authors' random 60/20/20 split a lookup table of drug IDs reaches 0.941
  accuracy where the published model reaches 0.97, so by the first rule the
  table does not reproduce the published score. With drugs held out, a random
  forest given both molecules (AUROC 0.821) scores below one given the
  excipient alone (0.883); with excipients held out, 0.924 against 0.968 for
  the drug alone. By the second rule that forest does not show that it uses
  the pair. The authors' own model was not rerun.
- `examples/preprint/figures.py`: redraws the six figures in version 3 of the
  drug-excipient preprint from the package and the files beside it, and prints
  the numbers behind them: the functional groups detected in the 100 study
  drugs, the 82 predictions by rule with the published support read for each
  rule, shampoo stability by charge ratio (overall, and within the formulations
  whose only cationic ingredient is polyquaternium-6), and the discourse output
  for an amlodipine tablet. `reproduce.py` prints what it printed before.
- `examples/preprint/figures_audit.py`: draws the six figures of the audit of
  the public DE-INTERACT data from the saved output of `audit_de_interact.py`,
  `label_sources.py` and `audit_hang_2024.py`, and prints the numbers behind
  them. Every number drawn is read from that output; a line the script expects
  and does not find stops it. Needs matplotlib and nothing from the package.

### Changed

- `solve_ph` and `check_declared_ph` read those names. "Sodium Citrate
  Dihydrate" and "Sodium Hydroxide (50% in Water)" are modelled at the dose
  they deliver, where before they blocked the solve as unmodelled bases, and
  the water they carry joins the water phase. `PHSolution` reports
  `water_phase_pct`, `carried_water_pct` and `read_as`.
- A base or salt whose name leaves its dose open is an unmodelled base, and so
  is the unnamed rest of "Triethanolamine 85%", which may be another amine. A
  refusal says what could not be read. A free acid whose dose cannot be read
  is left out with a warning, or refused when its carrier could be a base.
- Where a name leaves open how much of a row is water ("Citric Acid
  Solution", the rest of "Glycolic Acid 70%" or of a "50% solution"), the
  solver tries none and all of it, takes the higher pH and says which. The
  bound `check_declared_ph` uses covers both. If the formula has no other
  water, the solver refuses.
- A solution of something the solver does not model adds the water its name
  states ("Rose Extract (10% in Water)" at 10% adds 9%). Before, it added its
  whole weight if its name had a word for water in it, and nothing otherwise.
  Botanical waters and juices still count in full.
- A q.s. dose is estimated only for a base the name identifies.
- "Sodium Phosphate" and "Potassium Phosphate" with a hydrate, "anhydrous" or
  a strength are refused: several salts go by those names. "Disodium Phosphate
  Heptahydrate" is read.
- The cosolvent warning covers names that state a strength or a carrier
  ("Ethanol (70% in Water)", "Salicylic Acid (20% in Alcohol)").

### Fixed

- The plain-text discourse output showed a claim's confidence to one decimal
  place, so 0.85 was printed as 0.8 and 0.75 as 0.8. It now shows two. A claim
  with no detail was printed blank; it now shows what was observed and expected.
- An ingredient with the word "water" in its name was counted as a botanical
  water before the base guard saw it, so the base in "Sodium Hydroxide in
  Water" or "Water (and) Sodium Lactate" went unseen and the computed pH was
  too low. The guard now comes first.
- Sodium and potassium hydroxide listed as NaOH, caustic soda, lye, KOH or
  caustic potash were neither modelled nor flagged, so the computed pH was
  too low. They are now modelled.
- "TEA" was seen as a base only before a hyphen ("TEA-Lactate"). As a whole
  name, with a strength, in a carrier or in a list ("TEA 85%", "Water (and)
  TEA") it went unseen and the computed pH was too low. It now blocks the
  solve, and "TEA q.s." counts as a pH adjuster. The same goes for MEA, DEA,
  TIPA, MIPA and AMP. After another word it is still not seen ("Carbomer
  TEA"), because "Green Tea" and "Cocamide MEA" look the same.
- As a result, a row where "Tea" stands without a word that marks it as the
  plant is refused, such as "Tea", "Tea, Organic" or "Camellia Sinensis
  (Tea)". Pass its name in `assume_inert`, or call it "Black Tea" or "Tea
  Extract".
- The drug-excipient benchmark loader called the file's 4,248 rows pairs,
  named a licence that neither source repository states, and said only that
  some pairs are duplicated. The rows hold 3,514 distinct pairs. The source
  article replicated the incompatible class four times and the file holds the
  data after that step, so almost every incompatible pair appears 4 to 12
  times and a random split of rows tests on rows seen in training. The
  docstrings and `str()` now say so, with figures the audit script prints. The
  splits themselves are unchanged.

### Removed

- The rule that flagged any sulfonamide next to an alkaline excipient for
  hydrolysis. It cited no source. Sulfonamide groups are still detected; no rule
  uses them. The preprint script keeps its own copy, so its counts do not change.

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
- Test suite: 197 to 426 tests.
