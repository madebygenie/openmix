"""
Shortcut checks for benchmarks whose examples are pairs.

When each example is a pair (a drug and an excipient, a drug and a target,
two proteins) and the label is binary, two things can make a model look
better than it is:

1. The same pair sits on both sides of the split, because rows repeat.
2. The label follows one member of the pair. A predictor that looks at one
   member, and never at the pair, then scores well.

Neither needs chemistry to exploit, so neither needs chemistry to measure.
This module measures both with a lookup table keyed on one ID: for each ID
met in training, the share of its training examples that carry the positive
label, shrunk toward the training base rate by one pseudo-count. An ID not
met in training gets the base rate. The table holds no structure and sees
one member of the pair.

Report a model's score beside `shortcut_table`, on the same folds (`folds`).
A model has shown that it uses the pair only where it beats both tables on
IDs it has not seen.

    from openmix.benchmarks.pair_shortcuts import distinct_pairs, shortcut_table

    keep, conflicting = distinct_pairs(left_ids, right_ids, labels)
    for row in shortcut_table(left_ids, right_ids, labels, keep=keep):
        print(row)

Only numpy is needed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Hashable, Iterator, Sequence

import numpy as np

HELD_OUT = ("pairs", "left", "right")


@dataclass(frozen=True)
class ShortcutRow:
    """AUROC of one lookup table under one way of holding examples out."""

    held_out: str  # "pairs", or the name of the side the test folds have not seen
    table: str  # the name of the side whose ID the lookup table is keyed on
    auroc_mean: float
    auroc_sd: float
    n_folds: int  # folds that held both classes; the mean and s.d. are over these
    control: bool  # the table is keyed on the held-out IDs, so it knows nothing

    def __str__(self) -> str:
        note = "  (control: knows nothing, 0.5 expected)" if self.control else ""
        return (
            f"held out: {self.held_out:<10} table sees: {self.table:<10} "
            f"AUROC {self.auroc_mean:.3f} +/- {self.auroc_sd:.3f}{note}"
        )


def distinct_pairs(
    left: Sequence[Hashable],
    right: Sequence[Hashable],
    labels: Sequence[int],
) -> tuple[list[int], list[tuple[Hashable, Hashable]]]:
    """
    Index of the first example of each pair, in order of first appearance.

    A pair that carries both labels has no usable label and is left out; those
    pairs are returned second.
    """
    seen_labels: dict[tuple, set] = defaultdict(set)
    first: dict[tuple, int] = {}
    for i, (a, b, y) in enumerate(zip(left, right, labels)):
        seen_labels[(a, b)].add(int(y))
        first.setdefault((a, b), i)
    keep = [first[pair] for pair, ys in seen_labels.items() if len(ys) == 1]
    conflicting = [pair for pair, ys in seen_labels.items() if len(ys) == 2]
    return keep, conflicting


def group_folds(ids: Sequence[Hashable], n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """
    Fold index per example, with every example of a given ID in the same fold.

    IDs are ordered by their text form before the shuffle, so the folds do not
    depend on whether the IDs are numbers or text.
    """
    groups = sorted(set(ids), key=str)
    np.random.default_rng(seed).shuffle(groups)
    fold_of = {g: i % n_folds for i, g in enumerate(groups)}
    return np.array([fold_of[i] for i in ids], dtype=int)


def stratified_folds(labels: Sequence[int], n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per example, at random, with each class spread evenly over the folds."""
    y = np.asarray(labels).astype(int)
    fold = np.empty(y.size, dtype=int)
    rng = np.random.default_rng(seed)
    for value in np.unique(y):
        members = np.flatnonzero(y == value)
        rng.shuffle(members)
        fold[members] = np.arange(members.size) % n_folds
    return fold


def folds(
    left: Sequence[Hashable],
    right: Sequence[Hashable],
    labels: Sequence[int],
    held_out: str = "left",
    n_folds: int = 5,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Yield (train indices, test indices) for each fold.

    held_out="left" keeps every example of a left ID on one side, so the test
    fold holds left IDs the training folds have not seen; "right" does the
    same for right IDs; "pairs" splits examples at random, stratified by label.
    Pass one example per pair (`distinct_pairs`), or copies of a pair will sit
    on both sides under "pairs".
    """
    if held_out not in HELD_OUT:
        raise ValueError(f"held_out must be one of {HELD_OUT}, got {held_out!r}")
    if held_out == "pairs":
        fold = stratified_folds(labels, n_folds, seed)
    else:
        fold = group_folds(left if held_out == "left" else right, n_folds, seed)
    for k in range(n_folds):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def lookup_scores(
    train_ids: Sequence[Hashable],
    train_labels: Sequence[int],
    test_ids: Sequence[Hashable],
) -> np.ndarray:
    """
    Score test examples from a table of training label rates for one ID.

    The score of an ID is (positives + base rate) / (examples + 1) over its
    training examples: its positive rate, shrunk toward the training base rate
    by one pseudo-count. An ID not met in training scores the base rate.
    """
    if len(train_ids) == 0:
        raise ValueError("lookup_scores needs at least one training example")
    base = sum(int(y) for y in train_labels) / len(train_labels)
    seen: Counter = Counter()
    positive: Counter = Counter()
    for i, y in zip(train_ids, train_labels):
        seen[i] += 1
        positive[i] += int(y)
    return np.array([(positive[i] + base) / (seen[i] + 1) for i in test_ids], dtype=float)


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve, ties counted as half. NaN if only one class is present."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(counts)
    ranks = (last_rank - (counts - 1) / 2.0)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def shortcut_table(
    left: Sequence[Hashable],
    right: Sequence[Hashable],
    labels: Sequence[int],
    keep: Sequence[int] | None = None,
    n_folds: int = 5,
    seeds: Sequence[int] = range(5),
    names: tuple[str, str] = ("left", "right"),
) -> list[ShortcutRow]:
    """
    AUROC of the two lookup tables under the three ways of holding out.

    `keep` selects the examples to use, normally the first return value of
    `distinct_pairs`. `names` labels the two sides in the rows returned, for
    example ("drug", "excipient"). Each figure is the mean and standard
    deviation over len(seeds) x n_folds folds, leaving out folds that held
    one class.
    """
    index = np.arange(len(labels)) if keep is None else np.asarray(keep, dtype=int)
    ids = {"left": [left[i] for i in index], "right": [right[i] for i in index]}
    y = np.array([int(labels[i]) for i in index])
    name_of = {"pairs": "pairs", "left": names[0], "right": names[1]}
    rows = []
    for held_out in HELD_OUT:
        for table in ("left", "right"):
            values = []
            for seed in seeds:
                for train, test in folds(ids["left"], ids["right"], y, held_out, n_folds, seed):
                    scores = lookup_scores(
                        [ids[table][i] for i in train], y[train], [ids[table][i] for i in test]
                    )
                    value = auroc(y[test], scores)
                    if not np.isnan(value):
                        values.append(value)
            rows.append(ShortcutRow(
                held_out=name_of[held_out],
                table=name_of[table],
                auroc_mean=float(np.mean(values)) if values else float("nan"),
                auroc_sd=float(np.std(values)) if values else float("nan"),
                n_folds=len(values),
                control=held_out == table,
            ))
    return rows
