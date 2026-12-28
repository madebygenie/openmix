#!/usr/bin/env python3
"""
Drug-excipient compatibility: a model beside two lookup tables that hold no chemistry.

    python examples/run_drug_excipient_clean_eval.py

The DE-INTERACT file repeats rows, and its label mostly follows the drug or
the excipient, not the pair (see src/openmix/benchmarks/drug_excipient.py).
A random split of its rows therefore rewards recall. This script keeps one
record per pair, holds out whole drugs and whole excipients, and prints a
model's AUROC beside two lookup tables, each keyed on one ID. A model has
shown that it learned something about pairs only where it is above both
tables.

The model here is a random forest on the file's fingerprints. To score your
own, replace `model_scores`: it is given the training and test records of one
fold and returns one score per test record, higher for incompatible.

Needs the bench extra (scikit-learn) and data/raw/DEL.csv. Takes a minute or two.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from openmix.benchmarks import DrugExcipientCompatibility
from openmix.benchmarks.drug_excipient import DrugExcipientRecord
from openmix.benchmarks.pair_shortcuts import auroc

SEEDS = range(2)
N_FOLDS = 5
N_TREES = 200


def model_scores(
    train: list[DrugExcipientRecord],
    test: list[DrugExcipientRecord],
    seed: int,
) -> np.ndarray:
    """A random forest given both fingerprints. Replace this with the model to be scored."""
    x_train = np.array([r.feature_vector for r in train], dtype=np.int8)
    y_train = np.array([not r.compatible for r in train])
    x_test = np.array([r.feature_vector for r in test], dtype=np.int8)
    forest = RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=-1)
    forest.fit(x_train, y_train)
    return forest.predict_proba(x_test)[:, 1]


def main() -> int:
    ds = DrugExcipientCompatibility()
    pairs = ds.distinct_pairs()
    n_incompatible = sum(not r.compatible for r in pairs)
    print(f"{len(ds)} rows, {len(pairs)} distinct pairs with one label, {n_incompatible} incompatible")
    print(f"AUROC, mean +/- s.d. over {len(SEEDS)} seeds x {N_FOLDS} folds. 0.5 is chance.\n")

    tables = {
        (row.held_out, row.table): row
        for row in ds.shortcut_table(pairs, n_folds=N_FOLDS, seeds=SEEDS)
    }

    def cell(held_out: str, table: str) -> str:
        row = tables[(held_out, table)]
        if row.control:
            return "knows nothing"
        return f"{row.auroc_mean:.3f} +/- {row.auroc_sd:.3f}"

    print(f"  {'held out':<12}{'drug-ID table':<19}{'excipient-ID table':<22}model")
    for held_out in ("pairs", "drug", "excipient"):
        values = []
        for seed in SEEDS:
            for train, test in ds.folds(pairs, hold_out=held_out, n_folds=N_FOLDS, seed=seed):
                value = auroc([not r.compatible for r in test], model_scores(train, test, seed))
                if not np.isnan(value):
                    values.append(value)
        print(
            f"  {held_out:<12}{cell(held_out, 'drug'):<19}{cell(held_out, 'excipient'):<22}"
            f"{np.mean(values):.3f} +/- {np.std(values):.3f}",
            flush=True,
        )

    print("\nThe model has learned something about pairs only where it is above both tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
