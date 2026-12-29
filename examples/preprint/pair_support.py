#!/usr/bin/env python3
"""
Print the published support for each predicted drug-excipient pair.

    python examples/preprint/pair_support.py

pair_support.csv holds one row for each of the 79 pairs in predictions.json.
Each pair was searched in Europe PMC and OpenAlex on 29 December 2026 with
pair_support_search.py, and the abstracts found were read to assign a level.
The level is a reading. It is not computed.

Levels. Four were fixed before the abstracts were read; findings_differ was
added for pairs whose studies do not agree.
  reaction_reported        a study of the pair reports the predicted reaction or its product
  interaction_reported     a study of the pair reports an incompatibility or interaction,
                           without identifying the predicted product
  no_chemical_interaction  a study of the pair reports no interaction or no chemical change
  findings_differ          the findings for the pair do not agree
  none_found               no study of the pair was found

Only a study that tested the drug with the excipient counts. Support for the
functional group class alone does not. Abstracts were read, not full texts.
Where a database held a title without an abstract, the abstract was read on the
publisher's page, and "read" in the file says where only a title was available.
A study that tested a pair without naming the excipient in its abstract would
be missed.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent

LEVELS = [
    ("reaction_reported", "predicted reaction or product reported"),
    ("interaction_reported", "interaction reported, product not identified"),
    ("findings_differ", "findings differ"),
    ("no_chemical_interaction", "tested, no chemical interaction reported"),
    ("none_found", "no study of the pair found"),
]


def load() -> tuple[list[dict], dict[tuple[str, str], dict]]:
    """The predictions and the support row for each predicted pair."""
    predictions = json.loads((HERE / "predictions.json").read_text(encoding="utf-8"))
    with (HERE / "pair_support.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["drug"], r["excipient"]): r for r in csv.DictReader(f)}
    pairs = {(p["drug"], p["excipient"]) for p in predictions}
    assert pairs == set(rows), "pair_support.csv does not match predictions.json"
    known = {key for key, _ in LEVELS}
    assert all(r["level"] in known for r in rows.values())
    return predictions, rows


def main() -> None:
    predictions, rows = load()
    pairs = set(rows)
    by_pair = Counter(r["level"] for r in rows.values())
    by_prediction = Counter(rows[(p["drug"], p["excipient"])]["level"] for p in predictions)
    print(f"Predictions: {len(predictions)}. Pairs: {len(pairs)}.")
    print(f"Pairs with a published study of the pair: {len(pairs) - by_pair['none_found']}")
    print()
    print(f"{'Level':48s} {'Pairs':>5s} {'Predictions':>12s}")
    for key, label in LEVELS:
        print(f"{label:48s} {by_pair[key]:5d} {by_prediction[key]:12d}")

    print()
    print("By rule (predictions):")
    rules = sorted({(p["mechanism"], p["functional_group"]) for p in predictions})
    header = "".join(f"{key.split('_')[0]:>12s}" for key, _ in LEVELS)
    print(f"{'':46s}{header}")
    for mechanism, group in rules:
        counts = Counter(
            rows[(p["drug"], p["excipient"])]["level"] for p in predictions if p["functional_group"] == group
        )
        name = f"{mechanism}, {group.replace('_', ' ')}"
        print(f"{name:46s}" + "".join(f"{counts[key]:12d}" for key, _ in LEVELS))

    print()
    print("Pairs with a study:")
    for key, label in LEVELS[:-1]:
        print(f"\n{label}")
        for (drug, excipient), r in sorted(rows.items()):
            if r["level"] == key:
                print(f"  {drug} + {excipient} [{r['read']}] {r['sources']}")
                print(f"      {r['basis']}")


if __name__ == "__main__":
    main()
