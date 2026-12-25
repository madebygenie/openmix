# OpenMix Roadmap: Q4 2026

OpenMix 0.4 adds two deterministic tools: mixture pH by charge balance
(`openmix.mixture_ph`) and dose-basis conversion (`openmix.dose_basis`). Both
follow one rule: compute what can be computed from composition, say plainly
what cannot, and never fill a gap with a guess. This document sets out what
comes next, in order.

## Where 0.4 stops

The pH solver is honest about its limits, and those limits are the roadmap:

- **Solubility.** Three acids (salicylic, benzoic, sorbic) dissolve only to
  their intrinsic solubility. Every other species is assumed fully dissolved,
  and acids whose solubility is unknown are left out of the table entirely.
- **Cosolvents.** pKa values are for pure water. Glycols, glycerin and
  ethanol raise carboxylic-acid pKa; the solver warns but does not correct.
- **Activity.** In phosphate buffers the Davies equation passes 0.05 high
  between 0.13 and 0.2 mol/kg. Above 0.5 the verdict falls back to the higher
  of two models instead of a better one.
- **Complexation and temperature.** No metal-citrate or metal-phosphate
  binding, no cation hydrolysis, constants at 25 C only.

## 1. Water budget and solubility

**Problem.** A formula can dose more of an active than its water phase can
dissolve, or quote a concentration in "water" that is partly bound up in
hydrates and raw-material solutions. Both errors are arithmetic, and both are
invisible on an ingredient list.

**Scope.**

- *Water budget.* Free water after the water carried in by raw materials
  sold as solutions (glycolic acid 70%, sodium hydroxide 50%) and by hydrates,
  so concentrations are computed against the water actually present.
- *pH-dependent solubility.* Total solubility of a weak acid or base from its
  intrinsic solubility and pKa, solved together with the charge-balance pH:
  the pH sets how much dissolves, and what dissolves sets the pH. The solver
  already does this for three acids; the work is data and generality.
- *Salt solubility.* Solubility products for the common sparingly soluble
  salts (calcium and magnesium citrates and phosphates).
- *Cosolvents.* A log-linear cosolvent model for solubility, and a cited pKa
  shift for the common glycols, if published data support one. If they do
  not, the warning stays and the gap is documented.

**Data rule.** As in 0.4: every constant cited; where sources disagree, the
value that keeps the computed pH an upper bound (lower solubility, higher
pKa). A species with no reliable solubility stays out.

**Validation.** Published pH-solubility profiles for weak acids, cosolvent
solubility series, and saturated-solution pH values, each test stating its
tolerance and why.

**Deliverable.** `openmix.solubility`, and an observation in `observe()`
when a dose exceeds what dissolves at the computed pH.

## 2. An open benchmark: stated versus computed physical properties

**Problem.** Formulas state physical properties (a pH, a dissolved active, an
elemental dose on a label) that are not independent claims: they follow from
the composition. This benchmark asks whether a stated property is
consistent with the composition beside it. We have not surveyed existing
benchmarks for this task; that survey comes before the dataset is built.

**Task.** Given a formula and a property it states, classify the statement as
consistent, contradicted, or undecidable from the composition, and estimate
the property where it can be computed.

**Properties, first release.**

| Property | Computed by | Decidable when |
|---|---|---|
| pH | charge balance (`mixture_ph`) | everything but free acids is modelled, and no adjustment is q.s. |
| Dissolved fraction of an active | solubility (item 1) | the species has cited solubility data |
| Label dose on elemental or activity basis | `dose_basis` | the form is unambiguous |

**Data.** Synthetic formulas generated under a published protocol, textbook
and pharmacopoeial formulations, and formulations from the public literature.
No proprietary formulas. Each record carries its source and license.

**Ground truth.** Two tiers, labelled separately and never pooled: computed
(the deterministic tools, within their validated range) and measured (bench
measurements on a subset). A computed label is only as good as the model, so
the measured tier exists to bound the computed tier's error.

**Tracks.** Scored separately and never ranked together: *bare models*,
which answer from the text alone, and *models with tools*, which may call a
calculator, a solver or OpenMix itself. A model that calls the solver is
scored on how it uses the result, not credited with the solver's answer.

**Protocol.** Follows the FormulaBench conventions (`docs/formulabench-spec.md`):
fixed splits, a frozen evaluation script in `openmix.benchmarks`, and a
dataset card stating coverage and known blind spots (the name heuristic in
the base guard, the activity range, cosolvents).

## 3. Paper 2 (plan only)

**Working title:** *Do language models compute the physical properties they
state?*

**Status:** a plan. There are no results, and none should be inferred. The
study waits on bench measurements; nothing below is a finding.

**Question.** When a language model writes a formulation, does the pH it
states follow from the composition it writes?

**What is measured.** Two quantities, each with a confidence interval: the
share of model-stated pH values that lie above the charge-balance upper bound
of the model's own composition (stated pH unreachable as written), and the
share of those flags that measurement contradicts (measured pH at or above the
stated value). No hypothesis is stated yet: the threshold that would count as
an effect, and the result that would refute it, are fixed in the
preregistration, before any formula is generated.

**Design.**

1. *Preregistration* before any generation: models, prompts, sample size
   and its rationale, the classification rule, the analysis plan.
2. *Generation:* each model writes formulas with a stated pH under the
   preregistered prompts, across product types with and without an acid
   active, in the two tracks above: bare, and with tools.
3. *Computation:* `check_declared_ph` classifies each statement as
   consistent, unreachable, needs acid, adjusted, or undecidable.
   Undecidable and adjusted cases are reported, not dropped.
4. *Measurement:* a stratified subset is compounded and measured (calibrated
   glass electrode, 25 C, emulsions handled by a stated protocol). This
   estimates the solver's error on real mixtures and, critically, the
   false-finding rate of the unreachable rule.
5. *Baseline:* the same pipeline on human-written textbook formulas, so a
   model-specific effect is separated from a general one.

**Threats to validity.** Solver error (activity at high ionic strength,
cosolvents), the name heuristic in the base guard, prompt sensitivity and
sampling variance, and the gap between computed and measured pH. Each is
either measured (step 4) or reported as a limitation.

**Gating dependency.** Bench measurements. Until they exist, the study can
report how often stated pH contradicts the computed bound, but not whether
the bound is right on these mixtures, and it will not be written up before
that is known.

**Artifacts.** Prompts, generated formulas, computed classifications,
measurements and analysis code, all public.

## Order and versions

| Version | Ships |
|---|---|
| 0.4 | Mixture pH by charge balance, dose-basis conversion (this release) |
| 0.5 | Water budget and pH-dependent solubility |
| 0.6 | Stated-versus-computed benchmark, computed tier |
| later | Benchmark measured tier; Paper 2 once measurements exist |
