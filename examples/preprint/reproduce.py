#!/usr/bin/env python3
"""
Regenerate the predictions and tables in version 3 of the drug-excipient preprint.

Preprint: doi.org/10.26434/chemrxiv.15002117/v1 and /v2 (earlier versions)

    python examples/preprint/reproduce.py            # print the tables
    python examples/preprint/reproduce.py --write    # also save predictions.json
    python examples/preprint/figures.py OUT_DIR      # redraw the figures

Needs the rdkit and bench extras. drugs.json holds the structures, taken from
PubChem: the 100 study drugs as returned for the original run in April 2026, and
the 16 detection cases as returned in December 2026. The charge table needs the
shampoo dataset described in src/openmix/benchmarks/shampoo.py.

Versions 1 and 2 reported 92 predictions, from a run made before the ester
pattern was restricted to acyclic esters (16 fewer predictions) and before the
Michael acceptor rule was added (6 more). This script gives the current 82.

The output is predictions. No entry has been checked against an experiment, and
the file says so for each one.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from openmix.knowledge.constants import (
    ALKALINE_EXCIPIENTS,
    FUNCTIONAL_GROUP_RISKS,
    METAL_CONTAINING_EXCIPIENTS,
    PEROXIDE_CONTAINING_EXCIPIENTS,
    REDUCING_SUGAR_EXCIPIENTS,
    SURFACTANT_CHARGE_DENSITY,
    Z_DANGER_HIGH,
    Z_DANGER_LOW,
)
from openmix.molecular import detect_functional_groups

HERE = Path(__file__).parent

EXCIPIENTS = [
    "Lactose Monohydrate",
    "Microcrystalline Cellulose",
    "Magnesium Stearate",
    "Povidone",
    "Crospovidone",
    "Croscarmellose Sodium",
    "Colloidal Silicon Dioxide",
    "Calcium Carbonate",
    "Sodium Starch Glycolate",
    "Polysorbate 80",
]

EXCIPIENT_CLASSES = {
    "reducing_sugar": REDUCING_SUGAR_EXCIPIENTS,
    "peroxide": PEROXIDE_CONTAINING_EXCIPIENTS,
    "alkaline": ALKALINE_EXCIPIENTS,
    "metal": METAL_CONTAINING_EXCIPIENTS,
}

# The paper counts a rule the package no longer has: it cited no source, so it was
# removed after version 3 was written. It is kept here so the tables come out as
# published. The counts without it are printed too.
PAPER_RULES = {
    **FUNCTIONAL_GROUP_RISKS,
    "sulfonamide": [{
        "mechanism": "sulfonamide hydrolysis",
        "excipient_class": "alkaline",
        "confidence": 0.7,
    }],
}

Z_BINS = ["no anionic surfactant", "Z < 0.5", "0.5 to 2.0", "Z > 2.0"]


def detected_groups(smiles: str) -> list[str]:
    return [group for group, found in detect_functional_groups(smiles).items() if found]


def predict(drugs: list[dict]) -> list[dict]:
    """One entry per drug, excipient and mechanism the rules flag."""
    predictions = []
    for drug in drugs:
        for group in detected_groups(drug["smiles"]):
            for risk in PAPER_RULES.get(group, []):
                members = EXCIPIENT_CLASSES[risk["excipient_class"]]
                predictions += [
                    {
                        "drug": drug["name"],
                        "functional_group": group,
                        "excipient": excipient,
                        "mechanism": risk["mechanism"],
                        "confidence": risk["confidence"],
                        "checked_against_experiment": False,
                    }
                    for excipient in EXCIPIENTS
                    if excipient.upper() in members
                ]
    return predictions


def report_predictions(drugs: list[dict], predictions: list[dict]) -> None:
    with_group = [d["name"] for d in drugs if detected_groups(d["smiles"])]
    flagged = {p["drug"] for p in predictions}
    print(f"drugs: {len(drugs)}")
    print(f"drugs with a detected group: {len(with_group)}")
    print(f"drugs with a prediction: {len(flagged)}")
    print(f"predictions: {len(predictions)}")
    print(f"detected group, no prediction: {', '.join(sorted(set(with_group) - flagged))}")

    by_rule = defaultdict(list)
    for p in predictions:
        by_rule[p["functional_group"], p["mechanism"]].append(p["drug"])
    print("\nfunctional group | mechanism | predictions | drugs")
    for (group, mechanism), names in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
        print(f"{group} | {mechanism} | {len(names)} | {len(set(names))}")

    kept = [p for p in predictions if p["functional_group"] != "sulfonamide"]
    print(f"\nwithout the sulfonamide rule: {len(kept)} predictions, "
          f"{len({p['drug'] for p in kept})} drugs")


def report_detection_cases(cases: list[dict]) -> None:
    print(f"\nhard detection cases: {len(cases)}")
    for case in cases:
        print(f"{case['name']}: {', '.join(detected_groups(case['smiles'])) or 'none'}")


def z_bin(cationic: float, anionic: float) -> str:
    if anionic == 0:
        return Z_BINS[0]
    z = cationic / anionic
    if z < Z_DANGER_LOW:
        return Z_BINS[1]
    return Z_BINS[2] if z <= Z_DANGER_HIGH else Z_BINS[3]


def charge_ratio_counts() -> tuple[dict, dict]:
    """[stable, total] by charge-ratio bin: overall, and within each set of cationic ingredients."""
    from openmix.benchmarks import ShampooStability
    from openmix.benchmarks.shampoo import TRADE_TO_INCI

    overall = defaultdict(lambda: [0, 0])
    by_cationics = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for record in ShampooStability().records:
        cationic = anionic = 0.0
        sources = set()
        for trade_name, percent in record.ingredients.items():
            inci = TRADE_TO_INCI.get(trade_name, trade_name)
            density = SURFACTANT_CHARGE_DENSITY.get(inci.upper(), 0.0)
            if percent <= 0 or density == 0:
                continue
            if density > 0:
                cationic += density * percent
                sources.add(inci)
            else:
                anionic -= density * percent
        name = z_bin(cationic, anionic)
        for counts in (overall[name], by_cationics[" + ".join(sorted(sources))][name]):
            counts[0] += record.stable
            counts[1] += 1
    return dict(overall), {sources: dict(bins) for sources, bins in by_cationics.items()}


def report_charge_ratio() -> None:
    """Stability by charge ratio, then the same split within each cationic polymer."""
    from scipy.stats import fisher_exact

    overall, by_cationics = charge_ratio_counts()
    print("\ncharge ratio | stable | total")
    for name in Z_BINS:
        print(f"{name} | {overall[name][0]} | {overall[name][1]}")

    inside = overall[Z_BINS[2]]
    outside = [sum(overall[n][i] for n in Z_BINS if n != Z_BINS[2]) for i in (0, 1)]
    odds, p = fisher_exact([
        [outside[0], outside[1] - outside[0]],
        [inside[0], inside[1] - inside[0]],
    ])
    print(f"outside against inside 0.5 to 2.0: odds ratio {odds:.2f}, p = {p:.1e}")

    print("\nstable/total within each set of cationic ingredients")
    for sources, bins in sorted(by_cationics.items()):
        cells = ", ".join(f"{n}: {bins[n][0]}/{bins[n][1]}" for n in Z_BINS if n in bins)
        print(f"{sources} | {cells}")


def main() -> None:
    data = json.loads((HERE / "drugs.json").read_text(encoding="utf-8"))
    predictions = predict(data["study_drugs"])
    report_predictions(data["study_drugs"], predictions)
    report_detection_cases(data["detection_cases"])
    if "--write" in sys.argv[1:]:
        text = json.dumps(predictions, indent=1) + "\n"
        (HERE / "predictions.json").write_text(text, encoding="utf-8", newline="\n")
    report_charge_ratio()


if __name__ == "__main__":
    main()
