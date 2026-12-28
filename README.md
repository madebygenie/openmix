<div align="center">

# OpenMix

### The Open-Source Framework for Computational Formulation Science

*From physics observation to autonomous mixture design — the missing infrastructure between single-molecule tools and real-world formulation.*

**RDKit is for molecules. OpenMix is for mixtures.**

Created by [Vijay Krishnan](https://github.com/vijayvkrishnan) · Developed at [Made By Genie](https://www.madebygenie.com)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![CI](https://github.com/madebygenie/openmix/actions/workflows/ci.yml/badge.svg)](https://github.com/madebygenie/openmix/actions)
[![Tests](https://img.shields.io/badge/Tests-717-brightgreen.svg)](tests/)
[![Rules](https://img.shields.io/badge/Knowledge-273%20rules%2C%206%20domains-orange.svg)](src/openmix/knowledge/data/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madebygenie/openmix/blob/main/notebooks/tutorial.ipynb)

[Discourse](#discourse) · [Observe](#observe-a-formulation) · [Mixture pH](#mixture-ph) · [Dose Basis](#dose-basis) · [Two Modes](#two-modes) · [Autonomous Experiments](#autonomous-experiments) · [Architecture](#architecture) · [Knowledge Base](#contributing-knowledge) · [Roadmap](#roadmap) · [Citation](#citation)

</div>

<div align="center">

![OpenMix Demo: Mechanism-Based Drug-Excipient Prediction](assets/demo.gif)

</div>

---

## The Problem

Chemistry has excellent open-source tools for individual molecules — [RDKit](https://www.rdkit.org/), [DeepChem](https://deepchem.io/), [ChemProp](https://github.com/chemprop/chemprop). But the moment you ask *"what happens when I mix these ingredients together?"* — the tooling disappears.

Every formulation scientist — cosmetics, pharma, food, supplements — relies on institutional memory, expensive trial-and-error, and proprietary databases locked inside large corporations. There is no open-source framework for computational mixture science.

**OpenMix changes that.**

OpenMix resolves any ingredient to its molecular identity and observes formulations through physics, out of the box, no training data required. The knowledge base catches dangerous interactions. The experiment runner automates exploration. And because evaluation is pluggable, proprietary stability data becomes a force multiplier. The more diverse your ingredient space, the more the molecular features differentiate.

---

## Quick Start

```bash
pip install openmix
```

<a id="observe-a-formulation"></a>

### Observe a formulation

The physics observation engine resolves each ingredient to its molecular identity (INCI → SMILES → LogP, MW, charge, HLB), then reports what it **sees**, what it **expected**, and where they **disagree**. No arbitrary scores — structured physics observations.

```python
from openmix import Formula, observe

cream = Formula(
    name="Retinol Night Cream",
    ingredients=[
        ("Water", 60.0),
        ("Retinol", 2.0),
        ("Squalane", 15.0),
        ("Cetyl Alcohol", 5.0),
        ("Glycerin", 8.0),
        ("Niacinamide", 5.0),
        ("Ascorbic Acid", 5.0),
    ],
    target_ph=5.5,
    category="skincare",
)

print(observe(cream))
```

```
Physics Observation (engineering): Retinol Night Cream
Resolved: 100% of ingredients

Violations (0 hard, 2 soft):
  [SOFT (conf 0.5)] NIACINAMIDE + ASCORBIC ACID
    At low pH and high concentrations, niacinamide may convert to nicotinic acid.
    Widely debated. Many commercial products combine these successfully.
  [SOFT (conf 0.7)] RETINOL + ASCORBIC ACID
    Retinol is unstable in the acidic conditions required for L-Ascorbic Acid.

MOLECULAR:
  [!] Squalane: LogP 14.7 at 15.0% — hydrophobic
      Expected: Hydrophobic ingredients in aqueous systems need solubilization
      LogP 14.7 suggests poor water solubility. At 15.0%, ensure adequate emulsifier.
  [?] Cetyl Alcohol: LogP 7.3 at 5.0% — hydrophobic

STRUCTURAL:
  [ ] formula: Total: 100.0%
  [!] formula: Water-based formula without detected preservative

PHASE:
  [?] formula: Hydrophobic phase: 22.0% — Retinol (2.0%), Squalane (15.0%),
      Cetyl Alcohol (5.0%)

PH:
  [ ] Niacinamide: Niacinamide at pH 5.5: 99% deprotonated (pKa 3.35).
  [!] Ascorbic Acid: Ascorbic Acid at pH 5.5: 96% ionized (pKa 4.17).
      Expected: Optimal pH 2.5-3.5 for Ascorbic Acid
  [!] formula: Composition solves to pH 3.88 (ionic strength 0.19 mol/kg)
      Expected: Declared pH 5.5
      Computed upper bound pH 3.88, more than the 0.5 tolerance below the
      declared value; free acids the solver does not model could only lower it
      further. Sodium Hydroxide 1.08% w/w (displacing water) would reach it.
      Caveat: cosolvents present (Glycerin 8%); pKa values are for pure water
      and organic cosolvents raise carboxylic-acid pKa, so the true pH may sit
      above the computed one.

Concern count: 5.2 (lower = better, 0 = no concerns)
```

The engine caught: two ingredient interactions with confidence scores and literature context, a hydrophobic solubility concern from molecular LogP, a missing preservative system, a 22% oil phase needing emulsification, ascorbic acid outside its working pH, and a declared pH of 5.5 that the composition, as modelled, cannot reach: solved by charge balance it sits at 3.88 even with niacinamide buffering the acid, with the caveat that glycerin can raise the true value. Each observation reports what was seen, what was expected, and whether they agree.

<a id="mixture-ph"></a>

### Mixture pH by charge balance

A target pH on a formula is a claim. `check_declared_ph` solves the water phase by charge balance (polyprotic acids, their salts, amines and strong bases at the stated mass fractions, Davies activity) and says whether the composition can reach it. "Unreachable" means the declared pH sits more than a tolerance above the computed upper bound; the default, 0.5 pH, is a policy margin for what the model does not represent, not a measured error, and `tolerance=` (CLI `--tolerance`) changes it. A base listed at 0% or q.s. means the pH is adjusted, and the check says so instead of judging it.

```python
from openmix import Formula
from openmix.mixture_ph import check_declared_ph

toner = Formula(
    name="Glycolic Toner",
    ingredients=[
        ("Water", 85.0), ("Glycolic Acid", 8.0), ("Propanediol", 5.0),
        ("Xanthan Gum", 0.5), ("Phenoxyethanol", 1.0), ("Sodium Benzoate", 0.5),
    ],
    target_ph=3.8,
)

print(check_declared_ph(toner))
```

```
Declared pH 3.8: cannot check.
Mixture pH: not solved (unmodelled base in the water phase)
  Blocked by: Xanthan Gum
  An unmodelled base could raise the pH, so no bound can be given. Add the
  species, or pass it in assume_inert if you know it is not a base.
```

Xanthan gum is a sodium and potassium carboxylate salt, so it could raise the pH, and the solver refuses rather than guess. If you know it does not matter at this dose, say so, and the assumption is reported back:

```python
print(check_declared_ph(toner, assume_inert=["Xanthan Gum"]))
```

```
Declared pH 3.8: UNREACHABLE. The composition's upper bound is pH 2.33, more
than the 0.5 tolerance below it; free acids the solver does not model could
only lower it further.
  Sodium Hydroxide to reach it: 2.24% w/w (displacing water).
Mixture pH (charge balance, Davies activity): 2.33
  Ionic strength: 0.046 mol/kg
  Species: Glycolic Acid, Sodium Benzoate
  Assumed inert by the caller: Xanthan Gum
  Warning: cosolvents present (Propanediol 5%); pKa values are for pure water
  and organic cosolvents raise carboxylic-acid pKa, so the true pH may sit
  above the computed one
```

**Why one direction can be trusted.** A *free* acid (dosed fully protonated, like citric or glycolic acid) that the solver does not recognise can only lower the true pH. Anything else it does not recognise could raise it: a base, but also a salt of an acid, an acid salt (a bitartrate, a hydrogen citrate) or a zwitterion (an amino acid, betaine, taurine), because each takes up protons. So free acids may be missing, but everything else in the water phase must be modelled, or shown by a worst-case bound unable to move the pH by more than 0.05; an unmodelled ingredient whose name marks it as one of these blocks the answer. With that ledger closed, the computed pH is an upper bound, to within the errors in the table below, which the default tolerance of 0.5 is there to cover: "declared pH unreachable" holds even when free acids are missing from the list, while a declared pH below the computed one is never flagged, because acid can always be added. The guard works on ingredient names, so the bound is only as good as the names. The species table ([`acid_base_species.yaml`](src/openmix/knowledge/data/acid_base_species.yaml), every pKa and solubility cited) follows the same rule: the highest well-sourced pKa, the lowest solubility, and free acids left out rather than guessed. Sparingly soluble acids (salicylic, benzoic, sorbic) dissolve only to their intrinsic solubility, one limit per acid shared with its salts.

**Validation** ([`tests/test_mixture_ph.py`](tests/test_mixture_ph.py), [`tests/test_mixture_ph_phosphate.py`](tests/test_mixture_ph_phosphate.py)):

| Reference | Result |
|---|---|
| NBS/NIST standard buffers: potassium dihydrogen citrate, two phosphates, carbonate ([Staples & Bates 1969](https://doi.org/10.6028/jres.073A.004)) | within 0.024 pH (tolerance 0.05) |
| McIlvaine citrate-phosphate table, pH 2.2 to 8.0 (McIlvaine 1921) | reads high on every row, by 0.03 to 0.20 |
| 19 ammonia and ammonium chloride buffers, 0.009 to 0.108 mol/kg, measured cell voltages ([Bates & Pinching 1949](https://doi.org/10.6028/jres.042.037)) | reads 0.003 to 0.026 low, more as the buffer gets stronger. The solver's ammonium pKa comes from these same cells, so only that trend is a test |
| 75 cells of phosphate buffer with sodium chloride, 74 solutions ([Bates & Acree 1943](https://doi.org/10.6028/jres.030.012), [1945](https://doi.org/10.6028/jres.034.020)) | reads high, more as ionic strength rises: 0.014 to 0.039 up to 0.1 mol/kg, up to 0.063 between 0.1 and 0.2, 0.108 between 0.2 and 0.3, 0.150 between 0.3 and 0.45, and 0.178 in the one solution at 0.60 |
| Phosphate buffer without added salt, 0.005 to 0.1 mol/kg of each phosphate (ionic strength 0.02 to 0.4), pH derived in the 1945 paper | reads 0.012 to 0.131 high |
| KH2PO4 with sodium hydroxide, pH 5.8 to 8.0: 23 points read from smoothed curves, stated accuracy 0.02 ([Bower & Bates 1955](https://doi.org/10.6028/jres.055.021)) | from 0.045 high to 0.072 low. The lowest is at pH 8.0, where 8% of the acid is left and an error of 1.2% in the strength of either solution would account for it |
| Potassium chloride with hydrochloric acid, pH 1.0 to 2.2: 13 points, same paper | reads 0.003 to 0.023 low |
| Saturated salicylic acid, reference pH 2.4 (Merck Index) | 2.44 |
| Saturated benzoic acid, reference pH 2.8 at 25 °C (Merck Index) | 2.88, reads 0.08 high (not explained) |

The cell rows compare -log(a(H+)γ(Cl-)), which the voltage measures, with the solver's pH plus its own chloride term. Against the pH the 1943 paper derives from the same cells, the solver reads up to 0.163 high at 0.45 mol/kg and 0.223 high at 0.60. The pass mark for the salted phosphate, sodium hydroxide and hydrochloric acid rows, set before their tables were opened, was 0.05 at up to 0.5 mol/kg; about 30 of the 110 points in that range missed it.

**Limits.** Davies activity is usually taken as valid to an ionic strength of about 0.5 mol/kg. In phosphate buffers it passes 0.05 high between 0.13 and 0.2 mol/kg and reaches 0.15 at 0.45; without added salt it reaches 0.13 at 0.4. The ammonia buffers were checked only to 0.11 mol/kg, and hydrochloric acid with potassium chloride only to 0.18. Above 0.5 the result is flagged and the verdict uses the higher of the Davies and ideal values. That fallback adds no margin for amine (cationic-acid) buffers such as tromethamine or triethanolamine, where the ideal value reads below the Davies one; in measured ammonia buffers the Davies value itself reads up to 0.026 low. Salts the solver does not recognise and that carry no basic marker (sea salt, quaternary ammonium chlorides) are not counted toward ionic strength; in an amine buffer added ionic strength raises the pH, so the computed value can read low (by 0.03 to 0.05 for 3% sodium chloride in a triethanolamine or tromethamine buffer). `activity="ideal"` is available and reads 0.17 to 0.35 pH high on the standards. Constants are for 25 °C in pure water; cosolvents are flagged, not corrected. No metal complexation, no cation hydrolysis, no CO2 exchange with air. Doses are read as sold when the name says how: a hydrate ("Sodium Citrate Dihydrate") or a strength ("Sodium Hydroxide (50% in Water)") delivers the substance it names, and the water it carries joins the water phase. Where the name leaves the dose open ("Sodium Hydroxide Solution", or the other 15% of "Triethanolamine 85%"), a base blocks the solve unless its dose is too small to matter; an acid with no stated strength is left out with a warning, or blocks too when its carrier could be a base; and a rest that may be water ("50% solution" does not say in what) is counted in full or not at all, whichever gives the higher pH. Any other name is read as the pure, anhydrous substance, so an acid entered by its bare name at the weight of a solution reads low. Botanical waters (hydrosols) and juices count as water; the acids, salts or alcohol they carry are not modelled. The base guard is a name heuristic and cannot see a base sold under a name with no basic marker in it.

<a id="dose-basis"></a>

### Dose basis

Labels declare elemental minerals and vitamin activity, not the weight of the salt or ester dosed. `convert_dose` converts one to the other, and names the ambiguity when a name covers more than one compound:

```python
from openmix.dose_basis import convert_dose

print(convert_dose("Zinc Gluconate", 50))
```

```
Zinc Gluconate: ambiguous. Name the form; candidates:
  Zinc Gluconate Anhydrous -> zinc: factor 0.1435 (7.174)
  Zinc Gluconate Trihydrate -> zinc: factor 0.1283 (6.413)
  Sold as a mixture of hydrates up to the trihydrate (FCC-ZN); name the form or
  use the assay on the anhydrous basis.
  [FCC-ZN] Food Chemicals Codex, Zinc Gluconate monograph: a mixture of
  hydration states up to the trihydrate, assayed on the anhydrous basis.
```

```python
convert_dose("Zinc Gluconate Anhydrous", 50).converted     # 7.17 mg zinc
convert_dose("dl-alpha-Tocopheryl Acetate", 30).converted  # 13.7 mg alpha-tocopherol
convert_dose("Retinyl Palmitate", 1000).converted          # 546 mcg RAE
convert_dose("Folic Acid", 400).converted                  # 680 mcg DFE (with food)
convert_dose("L-Methylfolate", 400).status                 # "unknown": no established factor
```

Factors come from molecular formulas and the CIAAW atomic weights, or from a cited convention (IOM Dietary Reference Intakes, NIH Office of Dietary Supplements, FDA labeling, EU Annex II), and every result prints its references. A form outside the table, or with no established conversion, returns `"unknown"` with the reason. These are composition and labeling conversions, not absorption.

<a id="discourse"></a>

### Multi-perspective discourse

Multiple computational perspectives evaluate the same formulation. The discourse engine identifies where they agree, where one corrects another, and where they **genuinely disagree** -- true disagreements where both sides have defensible evidence.

```python
from openmix import Formula
from openmix.discourse import evaluate_discourse
from openmix.protocol import Protocol, Phase

formula = Formula(
    name="Retinol Serum",
    ingredients=[
        ("Water", 68.0), ("Ascorbic Acid", 15.0), ("Squalane", 10.0),
        ("Retinol", 1.0), ("Glycerin", 5.0), ("Phenoxyethanol", 1.0),
    ],
    target_ph=3.5, category="skincare",
)

# Protocol with a deliberate error: retinol in the heat phase
protocol = Protocol(phases=[
    Phase("A", "Water Phase", 75.0, ["Water", "Glycerin", "Ascorbic Acid"]),
    Phase("B", "Oil Phase", 75.0, ["Squalane", "Retinol"]),
    Phase("C", "Cool-Down", 40.0, ["Phenoxyethanol"]),
])

disc = evaluate_discourse(formula, protocol=protocol)
print(disc)
```

```
MULTI-PERSPECTIVE DISCOURSE: Retinol Serum

  AGREEMENTS (2):
    Physics + Chemistry: Retinol + Ascorbic Acid interaction at low pH
    Process: Ascorbic Acid degrades above 40C, assigned to 75C phase

  CORRECTIONS (1):
    Process corrects protocol: Retinol degrades above 40C but assigned
    to Oil Phase at 75C. Must be cool-down phase.

  TRUE DISAGREEMENTS (1):
    Physics vs Chemistry: oil phase emulsion stability
      Physics: "12% oil phase, ensure adequate emulsifier" (computational)
      Chemistry: "HLB ~6.3 required for stable o/w emulsion" (rule-based)
      Process: "No homogenization step specified" (heuristic)
```

The evidence hierarchy determines classification:
- **Correction**: one perspective has significantly stronger evidence (gap >= 2 levels)
- **True disagreement**: perspectives have comparable evidence but disagree. These are worth investigating -- the system flags where our understanding is incomplete.
- **Knowledge gap**: no perspective has enough information

Evidence levels: empirical data > computational prediction > rule-based > heuristic > LLM reasoning.

### Validate interactions

```python
from openmix import Formula, validate

report = validate(Formula(
    ingredients=[
        ("Sodium Hypochlorite", 5.0),
        ("Ammonia", 3.0),
        ("Water", 92.0),
    ],
    category="home_care",
))
print(report)
```

```
OpenMix Validation Report
Score: 75/100  |  1 errors, 0 warnings, 0 info

  [X] SODIUM HYPOCHLORITE + AMMONIA
      Produces toxic Chloramine gas (NH2Cl). Leading cause of household
      chemical poisoning. Never combine.
```

### CLI

```bash
openmix discourse formula.yaml                 # Multi-perspective evaluation
openmix discourse formula.yaml --protocol p.yaml  # With manufacturing protocol
openmix observe formula.yaml                   # Physics observations
openmix observe formula.yaml --mode discovery  # Discovery mode
openmix validate formula.yaml                  # Rule-based validation
openmix ph formula.yaml                        # Mixture pH; is the target pH reachable?
openmix dose "Zinc Gluconate Anhydrous" 50     # Dose to elemental or vitamin basis
openmix run "Design a stable vitamin C serum"  # Autonomous experiment (needs API key)
openmix memory                                 # Inspect experiment memory
openmix memory --discoveries                   # List accumulated findings
openmix demo                                   # Try it now (no API key)
```

---

<a id="two-modes"></a>

## Two Modes: One Engine

The same physics observation engine serves two fundamentally different goals. Same observations, different interpretation.

### Engineering Mode (default)

*"Build me a stable formula."*

Discrepancies are problems to fix. Soft violations are risks to mitigate. The optimization target is **zero concerns**.

```python
obs = observe(formula, mode="engineering")
# Concern count: 3.4 (lower = better, 0 = no concerns)
```

The autonomous experiment runner uses engineering mode to iterate toward stable, manufacturable formulations. Every concern the physics engine flags is something the LLM resolves on the next iteration.

### Discovery Mode

*"Why does this work despite the rules saying it shouldn't?"*

Hard violations still count — safety is non-negotiable. But soft violations become **signals** and low-confidence discrepancies become **knowledge gaps** worth investigating.

```python
obs = observe(formula, mode="discovery")
# Hard violations: 0  |  Signals: 2  |  Knowledge gaps: 1

obs.signals        # Soft violations — interesting interactions to explore
obs.discoveries    # Low-confidence discrepancies — where expectations may be wrong
```

Every major scientific breakthrough follows the same pattern: expectation existed → something violated it → someone **noticed** → they **investigated** instead of dismissing. Penicillin. CRISPR. GLP-1. Discovery mode is the noticing.

| | Engineering | Discovery |
|---|---|---|
| **Goal** | Zero concerns | Investigate surprises |
| **Hard violations** | Block (safety) | Block (safety) |
| **Soft violations** | Penalize | Surface as `signals` |
| **Physics discrepancies** | Fix them | Investigate them |
| **Low-confidence expectations** | Flag as uncertain | Highlight as `discoveries` |
| **Best for** | Product development | Research, novel combinations |

---

## Ingredient Resolution

OpenMix resolves any INCI ingredient name to its molecular identity and physicochemical properties through a three-tier lookup:

```
INCI Name → Seed Cache (2,400+ ingredients, ships with package)
          → User Cache (~/.openmix/, grows over time)
          → PubChem API (runtime fallback)
          → RDKit enrichment (optional: LogP, MW, HLB, charge from SMILES)
```

```python
from openmix.resolver import resolve

props = resolve("Niacinamide")
# ResolvedIngredient(smiles='c1ccc(c(c1)C(=O)N)N', log_p=-0.35,
#                    molecular_weight=122.12, charge_type='nonionic', ...)
```

This is how the observation engine knows that Retinol (LogP 5.7) is hydrophobic and needs solubilization, or that mixing an anionic surfactant with a cationic one will cause precipitation. Not a lookup table — molecular physics.

---

<a id="autonomous-experiments"></a>

## Autonomous Experiments

An LLM agent that explores the formulation space through iterative optimization, guided by physics observations. Not "generate and check" — the agent reads structured observations, analyzes what the physics shows, and converges.

### From natural language

```bash
pip install openmix[agent]
export ANTHROPIC_API_KEY=sk-ant-...

openmix run "Design a stable vitamin C serum under $30/kg"
```

OpenMix plans the experiment from your brief, selects ingredients, and iterates:

```
======================================================================
  OPENMIX EXPERIMENT: vitamin-c-stability
======================================================================
  Pool: 29 ingredients  |  Target: zero concerns  |  Max: 30 iterations

  [ 1] REJECTED — Total is 90.0%, target is 100%
  [ 2] concerns:  0.0  violations:0H/0S  *NEW BEST*

  Converged at iteration 2 — zero concerns.

  BEST FORMULATION
  Concerns: 0.0  |  pH: 3.0  |  12 ingredients
  Violations: 0 hard, 0 soft  |  Resolved: 100%

  Water                                     70.0%  solvent
  Ascorbic Acid                             15.0%  active
  Propanediol                                8.0%  humectant
  Glycerin                                   5.0%  humectant
  Ferulic Acid                               0.5%  antioxidant
  Phenoxyethanol                             0.5%  preservative
  ...
```

### From YAML (for reproducibility)

```yaml
# experiments/vitamin_c_stability.yaml
name: vitamin-c-stability
brief: |
  Find the most stable vitamin C serum formulation. Maximize ascorbic acid
  concentration while maintaining pH 2.5-3.5 and total COGS under $30/kg.

ingredient_pool:
  required:
    - name: Ascorbic Acid
      min_pct: 10.0
      max_pct: 20.0
      function: active
  available:
    - Water
    - Glycerin
    - Niacinamide
    - Ferulic Acid
    - Tocopherol
    - Phenoxyethanol
    # ... full ingredient pool

constraints:
  target_ph: [2.5, 3.5]
  max_ingredients: 12
  total_percentage: 100
  category: skincare

llm:
  provider: anthropic           # or: openai, ollama, together, groq, custom
  model: claude-sonnet-4-20250514
  api_key_env: ANTHROPIC_API_KEY

settings:
  max_iterations: 30
  mode: formulation             # or: discovery
```

```bash
openmix experiment experiments/vitamin_c_stability.yaml --save results.json
```

### The loop

```
Natural Language Brief       "Design a stable vitamin C serum..."
     |
Experiment Planner           LLM generates ingredient pool + constraints
     |
LLM (pluggable)             Anthropic, OpenAI, Ollama, any provider
     |
Constraint Enforcement       Rejects non-compliant formulas before observation
     |
Physics Observation Engine   Resolve ingredients → observe → report discrepancies
     |
Iteration Loop               Propose → Observe → Analyze → Improve → Repeat
     |
Post-Experiment Analysis     Which ingredients, patterns, violations matter
     |
Experiment Log (JSON)        Every trial recorded. Reproducible. Shareable.
```

Every component is pluggable. The framework handles the loop.

### Pluggable evaluation

The experiment runner accepts custom evaluation functions for when you have real data:

```python
from openmix import Experiment
from openmix.scorers import ModelScorer, ManualScorer

# Built-in physics observations (default — works out of the box)
exp = Experiment.from_file("experiment.yaml")

# Trained ML model (domain-specific)
scorer = ModelScorer.load("models/stability.pkl", feature_fn=my_features)
exp = Experiment.from_file("experiment.yaml", evaluate=scorer)

# Real lab feedback (cloud lab, robotic platform, or manual entry)
exp = Experiment.from_file("experiment.yaml", evaluate=ManualScorer())
```

This is how the framework scales from "try it on your laptop" to "run it in a cloud lab."

---

## Validation Modes

Not all formulation is the same. A consumer brand needs strict guardrails. A drug discovery researcher needs freedom to explore.

```python
report = validate(formula, mode="safety")       # Flag everything
report = validate(formula, mode="formulation")   # Real issues only, with mitigations
report = validate(formula, mode="discovery")     # Only block genuinely dangerous reactions
```

| Mode | Hard Rules (toxic gas, carcinogens) | Soft Rules (pH conflicts, absorption) | Use Case |
|------|:---:|:---:|----------|
| **`safety`** | Error | Warning | Consumer products, home care, OTC |
| **`formulation`** | Error | Info (with mitigations) | Professional formulators, trained chemists |
| **`discovery`** | Error | Ignored | Drug discovery, research, novel combinations |

Hard rules **always fire in every mode**. Bleach + ammonia produces toxic gas regardless of intent. But debated interactions like Niacinamide + Vitamin C? In discovery mode, you're free to explore.

### Coverage honesty

When OpenMix validates a formula in a domain with thin rule coverage, it says so:

```
  [!] COVERAGE WARNING: Category 'pharma' has 15 dedicated rules.
      Consider additional domain-specific review. Contributions welcome.
```

A 100/100 in a domain with limited rules is misleading. We'd rather be honest about what we know and don't know.

<details>
<summary><b>Beverage: Catches carcinogen formation</b></summary>

```python
validate(Formula(
    ingredients=[("Ascorbic Acid", 0.5), ("Sodium Benzoate", 0.1),
                 ("Citric Acid", 2.0), ("Water", 97.4)],
    category="beverage",
))
# [X] ERROR: Ascorbic Acid + Sodium Benzoate can form benzene
#     (a Group 1 carcinogen) in acidic conditions with heat or UV.
#     Source: FDA beverage benzene survey 2006
```

</details>

<details>
<summary><b>Pharma: Catches Maillard degradation</b></summary>

```python
validate(Formula(
    ingredients=[("Lactose Monohydrate", 60.0), ("Amlodipine", 5.0),
                 ("Microcrystalline Cellulose", 30.0),
                 ("Magnesium Stearate", 1.0), ("Croscarmellose Sodium", 4.0)],
    category="pharma",
))
# [X] ERROR: Lactose + Amlodipine — Maillard reaction degrades drug.
#     Source: Narang et al. 2012, J Pharm Biomed Anal
```

</details>

<details>
<summary><b>Same formula, three modes</b></summary>

```python
formula = Formula(
    ingredients=[("Retinol", 1.0), ("Glycolic Acid", 8.0), ("Water", 91.0)],
    category="skincare",
)

validate(formula, mode="safety")
# [!] WARNING: Retinol + Glycolic Acid increases irritation at high
#     concentrations. Use in separate products.

validate(formula, mode="formulation")
# [-] INFO: Retinol + Glycolic Acid — irritation risk at high concentrations.
#     Mitigation: Reduce to <0.5% retinol, <5% glycolic.

validate(formula, mode="discovery")
# (no issue — only dangerous reactions flagged in discovery mode)
```

</details>

---

## Heuristic Scoring

In addition to the observation engine, OpenMix includes a deterministic stability score — a decomposed objective function that tells you exactly what to improve.

| Sub-Score | Weight | What It Measures |
|-----------|--------|------------------|
| **Compatibility** | /35 | No dangerous interactions (hard rule = instant zero) |
| **pH Suitability** | /25 | All pH-sensitive ingredients in their optimal range |
| **Emulsion Balance** | /20 | Oil phase HLB matched by emulsifier system |
| **Formula Integrity** | /10 | Percentages sum to 100%, no duplicates |
| **System Completeness** | /10 | Preservative present, reasonable ingredient count |

```python
from openmix import Formula, score

s = score(my_formula)
print(f"Total: {s.total}/100")
print(f"Weakest area: pH ({s.ph_suitability}/25)")
```

This is a heuristic model. The observation engine provides richer physics-based feedback. Both are available; the experiment runner uses observations by default.

---

<a id="architecture"></a>

## Architecture

OpenMix is built in layers. Each is independently useful. Together, they form the infrastructure for autonomous formulation science.

```
+---------------------------------------------------------------------+
|                                                                     |
|   Layer 4: EXPERIMENT          Autonomous Formulation Agent         |
|   +-------------------------------------------------------------+  |
|   |  LLM proposes formula + protocol -> Discourse -> Iterate    |  |
|   |  Experiment memory . Learning across runs . Cloud lab API    |  |
|   +-------------------------------------------------------------+  |
|                              ^                                      |
|   Layer 3: OPTIMIZE          |  Multi-Objective Design              |
|   +--------------------------+----------------------------------+   |
|   |  Bayesian optimization . Ingredient substitution            |   |
|   |  Pareto frontier (cost vs stability vs efficacy)            |   |
|   +-------------------------------------------------------------+   |
|                              ^                                      |
|   Layer 2: PREDICT           |  ML Mixture Properties               |
|   +--------------------------+----------------------------------+   |
|   |  Stability prediction . Phase behavior . Shelf life         |   |
|   |  FormulaBench benchmark . Mixture fingerprints              |   |
|   +-------------------------------------------------------------+   |
|                              ^                                      |
|   Layer 1.5: DISCOURSE  <====+====  CURRENT (v0.3)                  |
|   +--------------------------+----------------------------------+   |
|   |  Multi-perspective evaluation (physics, chemistry, data,    |   |
|   |  process) . Evidence hierarchy . Disagreement classification|   |
|   |  Experiment memory . Manufacturing protocol evaluation      |   |
|   +-------------------------------------------------------------+   |
|                              ^                                      |
|   Layer 1: OBSERVE           |  Physics + Rules                     |
|   +--------------------------+----------------------------------+   |
|   |  Physics observation engine . 273 rules (87 hard + 186 soft)|   |
|   |  Dual modes (engineering / discovery) . 3 validation modes  |   |
|   |  INCI->SMILES resolver (2,400+) . Coverage honesty          |   |
|   +-------------------------------------------------------------+   |
|                              ^                                      |
|   Layer 0: FOUNDATION        |  Schema & Bridges                    |
|   +--------------------------+----------------------------------+   |
|   |  Formula + Protocol schema . RDKit integration              |   |
|   |  Community knowledge base (YAML -- no code to contribute)   |   |
|   +-------------------------------------------------------------+   |
|                                                                     |
+---------------------------------------------------------------------+
```

---

## Domains

| Domain | Example Checks | Rules |
|--------|---------------|-------|
| **Skincare & Cosmetics** | Retinol + AHA pH conflict, BPO + antioxidant oxidation, copper peptide Fenton reaction, emulsion HLB | 21 |
| **Pharma** | Lactose-amine Maillard, MgSt ester hydrolysis, PVP peroxide, gelatin crosslinking | 15 |
| **Supplements** | Calcium/Iron absorption competition, probiotics + preservatives, B12 degradation | 13 |
| **Food Science** | Sulfite-thiamine destruction, sorbic acid + nitrite mutagenicity, phytate-mineral chelation | 10 |
| **Home Care** | Bleach + acid/ammonia toxic gas, cationic + anionic surfactant precipitation | 21 |
| **Beverages** | Protein precipitation at low pH, benzene formation, tannin-iron complexes | 5 |

---

## What Makes OpenMix Different

| Capability | RDKit | DeepChem | AI Scientist | Proprietary | **OpenMix** |
|:-----------|:-----:|:--------:|:------------:|:-----------:|:-----------:|
| Single-molecule properties | Yes | Yes | N/A | Yes | Via RDKit |
| **Mixture/formulation analysis** | No | No | No | Closed | **Open** |
| **Multi-perspective discourse** | N/A | N/A | N/A | No | **4 perspectives** |
| **Disagreement classification** | N/A | N/A | N/A | No | **Evidence hierarchy** |
| **Experiment memory (learning)** | N/A | N/A | No | No | **Cross-run** |
| **Manufacturing protocol eval** | N/A | N/A | N/A | Partial | **Computational** |
| **Molecular resolution (INCI->SMILES)** | N/A | N/A | N/A | Closed | **Open (2,400+)** |
| **Autonomous experiment loop** | No | No | ML only | No | **Chemistry** |
| Ingredient interaction rules | No | No | No | Partial | **273 rules, 6 domains** |
| Pluggable evaluation (model/lab) | N/A | N/A | No | No | **Yes** |
| Coverage honesty | N/A | N/A | N/A | No | **Warns on thin domains** |
| Community-contributable knowledge | N/A | N/A | N/A | No | **YAML, no code** |
| Bring your own LLM | N/A | N/A | Partial | No | **Any provider** |

---

## FormulaBench

A benchmark for formulation property prediction, complementary to [CheMixHub](https://arxiv.org/html/2506.12231v1) (which covers thermophysical mixture properties). CheMixHub answers "what are the physical properties of this mixture?" — FormulaBench answers "will this formulation work?"

| Dataset | Domain | Records | Task | Metric | Baseline |
|---------|--------|---------|------|--------|----------|
| **Shampoo Stability** | Personal care | 812 | Binary classification | AUROC | XGBoost: 0.85 |
| **Pharma Solubility** | Drug delivery | 251 | Regression (mg/mL) | MAE | XGBoost: 2.30 |

- **Leave-ingredients-out evaluation**: domain features improve generalization to unseen ingredients
- **Shortcut checks for pair benchmarks**: `openmix.benchmarks.pair_shortcuts` scores two lookup tables that hold no chemistry, on held-out drugs and on held-out excipients. A model has learned something about pairs only where it beats both (`examples/run_drug_excipient_clean_eval.py`)
- **4 planned tasks**: stability classification, compatibility scoring, shelf life regression, failure mode prediction
- Data sources: [Chitre et al. 2024 (Nature Sci Data)](https://doi.org/10.1038/s41597-024-03573-w), [CheMixHub (Rajaonson et al. 2025)](https://arxiv.org/abs/2506.12231)

See [docs/formulabench-spec.md](docs/formulabench-spec.md) for the full specification.

---

## Bring Your Own LLM

```yaml
# Anthropic
llm:
  provider: anthropic
  model: claude-sonnet-4-20250514
  api_key_env: ANTHROPIC_API_KEY

# OpenAI
llm:
  provider: openai
  model: gpt-4o
  api_key_env: OPENAI_API_KEY

# Local model via Ollama (free, no API key)
llm:
  provider: ollama
  model: llama3.1

# Any OpenAI-compatible endpoint (Together, Groq, vLLM, LM Studio)
llm:
  provider: custom
  model: meta-llama/Llama-3.1-70B
  base_url: https://api.together.xyz/v1
  api_key_env: TOGETHER_API_KEY
```

---

<a id="contributing-knowledge"></a>

## Contributing Knowledge

OpenMix knowledge lives in YAML. **Chemists contribute domain expertise without writing code.**

Two rule types:

```yaml
# HARD — unconditional, dangerous. Always fires in all modes.
- a: SODIUM HYPOCHLORITE
  b: AMMONIA
  type: hard
  severity: error
  mechanism: chemical_reaction
  confidence: 1.0
  source: "CDC NIOSH Pocket Guide"
  category: all
  message: Produces toxic Chloramine gas. Never combine.

# SOFT — conditional, context-dependent. Mode affects severity.
- a: NIACINAMIDE
  b: ASCORBIC ACID
  type: soft
  mechanism: pH_conflict
  confidence: 0.5
  source: "Cosmetics & Toiletries 2005; challenged by Fu et al. 2010"
  conditions:
    ph_below: 3.5
    min_concentration_either: 5.0
  severity_by_mode:
    safety: warning
    formulation: info
    discovery: ignore
  mitigation: "Buffer pH above 5.0, or use SAP instead of L-AA"
  category: skincare
  message: >
    At low pH and high concentrations, niacinamide may convert to
    nicotinic acid. Widely debated. Many products combine these.
```

Every rule has a **confidence score**, a **source citation**, and optional **conditions** and **mitigations**. This isn't a binary lookup table — it's a nuanced knowledge base.

**We especially need:** pharmaceutical excipient compatibility, food science interactions, drug delivery, and regional regulatory constraints.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide.

---

<a id="roadmap"></a>

## Roadmap

| Milestone | Target | What Ships |
|-----------|--------|------------|
| **v0.1** | March 2026 | Formula schema, 258 rules, heuristic scoring, autonomous experiment loop, 3 validation modes, FormulaBench baselines, CLI |
| **v0.2** | March 2026 | Physics observation engine, ingredient resolver (INCI->SMILES), dual modes, molecular scorer, MCP server |
| **v0.3** | Q2 2026 | Multi-perspective discourse engine, experiment memory, manufacturing protocol schema, protocol generation in experiment runner, 8 MCP tools |
| **v0.4** | Q4 2026 | **Mixture pH by charge balance, dose-basis conversion, pH reachability in `observe()`, 10 MCP tools** |
| **v0.5** | Next | Water budget and pH-dependent solubility |
| **v0.6** | Next | Open benchmark: stated versus computed physical properties |
| **v1.0** | TBD | Trained stability models, mixture property prediction (stability, phase, shelf life), cloud lab integration, published paper |
| **v2.0** | 2027 | Multi-objective optimization, ingredient substitution, Bayesian search |
| **v3.0** | 2028+ | Autonomous formulation agent with cloud lab integration and active learning |

The near-term plan, including the outline of a second paper, is in [docs/roadmap-q4-2026.md](docs/roadmap-q4-2026.md).

---

## Project Structure

```
openmix/
  src/openmix/
    discourse.py            # Multi-perspective evaluation + disagreement classification
    observe.py              # Physics observation engine (engineering / discovery)
    validate.py             # Rule-based validation (3 modes)
    protocol.py             # Manufacturing protocol schema (phases, steps, equipment)
    memory.py               # Three-layer experiment memory (index, logs, discoveries)
    experiment.py           # Autonomous experiment runner (formula + protocol + discourse)
    schema.py               # Formula, Ingredient, ValidationReport
    score.py                # Heuristic stability scoring (5 sub-scores)
    mixture_ph.py           # Mixture pH by charge balance; declared-pH reachability
    raw_material.py         # What a raw material's name says it delivers (hydrates, solutions)
    dose_basis.py           # Salt/ester dose to elemental or vitamin-activity basis
    discover.py             # Hypothesis-driven rule discovery from data
    analysis.py             # Post-experiment insight extraction
    constraints.py          # Programmatic constraint enforcement
    llm.py                  # Multi-provider LLM abstraction
    matching.py             # Ingredient name matching
    molecular.py            # RDKit integration (optional)
    mcp_server.py           # MCP server (10 tools for AI agent integration)
    resolver/               # INCI -> SMILES -> molecular properties
      resolve.py            #   Three-tier resolution (seed -> cache -> PubChem)
      cache.py              #   Local cache management
      pubchem.py            #   PubChem API integration
      seed_ingredients.json #   Bundled ingredient data (2,400+ ingredients)
    scorers/                # Pluggable evaluation functions
      molecular.py          #   Physics-informed scorer (uses resolver)
      model.py              #   Trained ML model scorer
      lab.py                #   Lab feedback (cloud lab, manual entry)
      base.py               #   Scorer interface, composite
    benchmarks/             # FormulaBench datasets + features
    knowledge/data/         # YAML: 273 interaction rules, 42 HLB values,
                            #   44 acid-base species, 46 dose conversions
    cli/                    # CLI: discourse, observe, validate, ph, dose, run, memory, demo
  experiments/              # YAML experiment definitions
  tests/                    # 717 tests
  docs/                     # FormulaBench spec, roadmap
```

---

<a id="citation"></a>

## Citation

If you use OpenMix in research, please cite:

```bibtex
@software{krishnan2026openmix,
  author = {Krishnan, Vijay},
  title = {OpenMix: An Open-Source Framework for Computational Formulation Science},
  year = {2026},
  url = {https://github.com/madebygenie/openmix},
  version = {0.4.0},
  license = {Apache-2.0}
}
```

---

## Acknowledgments

OpenMix builds on the work of many researchers and open-source projects:

**Datasets:**
- Shampoo stability: [Chitre et al. 2024](https://doi.org/10.1038/s41597-024-03573-w), Nature Scientific Data (CC-BY-4.0)
- Drug-excipient compatibility: [Patel et al. 2023](https://doi.org/10.1016/j.ijpharm.2023.122839), Int. J. Pharmaceutics (DE-INTERACT)
- Mixture solubility: [Malikov et al. 2026](https://doi.org/10.1038/s41597-026-07047-z), Nature Scientific Data (CC-BY-4.0)
- Pharma solubility: [CheMixHub, Rajaonson et al. 2025](https://arxiv.org/abs/2506.12231)

**Key literature informing the physics engine:**
- Surfactant charge density model: [Jamadagni, Johnson & Larson, Langmuir 2023](https://pubs.acs.org/doi/10.1021/acs.langmuir.3c00359)
- Shampoo science review: [Thompson, Macromol. Chem. Phys. 2023](https://onlinelibrary.wiley.com/doi/10.1002/macp.202200420)
- Nonionic shielding: [Soontravanich et al. 2010](https://doi.org/10.1007/s11743-009-1149-z), J. Surfactants Detergents

**Tools:**
- [RDKit](https://www.rdkit.org/) for molecular property computation
- [PubChem](https://pubchem.ncbi.nlm.nih.gov/) for molecular identity resolution
- [Anthropic Claude](https://www.anthropic.com/) assisted in development

---

## License

Apache 2.0

---

<div align="center">

*The autoresearch pattern, applied to chemistry.*

*Define an experiment. Run it. Wake up to results.*

</div>
