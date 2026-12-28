#!/usr/bin/env python3
"""
Audit of the public DE-INTERACT files as a benchmark for drug-excipient compatibility.

    python examples/preprint/audit_de_interact.py DEL.csv DEL_Augmented_Updated.csv

    python examples/preprint/audit_de_interact.py DEL.csv --models

Prints every figure given in the description of the benchmark loader,
src/openmix/benchmarks/drug_excipient.py. Needs the bench extra (numpy,
scikit-learn). Without --models it fits nothing except lookup tables keyed on
one ID and runs in a few seconds; --models adds the random-forest comparison
of section 8 and takes a few minutes.

The files are not redistributed here; neither repository carries a licence.

  DEL.csv                    4,248 rows, uploaded August 2021
    github.com/nghiencuuthuoc/Drug-Excipient-Interaction-Prediction
    sha256 2c542f9c5e7a6636e4c417567da7f71fff9479ab5710b818ed7bee023d4a332d
  DEL_Augmented_Updated.csv  7,145 rows, uploaded February 2024
    github.com/Swayamprakashpatel/DE_Interact.github.io
    sha256 06f84f8d0e76cc36c527027e97ffd527684230f8eaaa4ded94208f449b5ffd02

The article (doi:10.1016/j.ijpharm.2023.122839) reports 179 incompatible and
3,549 compatible combinations, and says the incompatible class was replicated
four times to balance the classes. DEL.csv holds the data after that step.

The split in section 2 is the one in the authors' training notebook,
SKP_Public_Sharing_of_DEIP_CID.ipynb, which is in both repositories. The
article describes the same 70/15/15 split and does not give its seed.

Each row is a drug PubChem CID, an excipient PubChem CID, 881 fingerprint bits
for the drug, 881 for the excipient, and a label. Sections 1 to 6 use only the
two IDs and the label. Sections 7 and 8 read the fingerprint bits.

A lookup table here means: for each ID seen in training, the share of its
training rows labelled incompatible, shrunk toward the training base rate by one
pseudo-count. An ID not seen in training gets the base rate. It predicts
"incompatible" at 0.5 or above. It holds no chemistry, and each table sees only
the drug's ID or only the excipient's ID, never both.

Section 8 was fixed before it was run: a random forest with scikit-learn's
defaults and 200 trees, given both fingerprints, the drug's alone, or the
excipient's alone, on the folds the lookup tables use. The reading was fixed
too: with drugs held out, if the forest given both fingerprints does not beat
the forest given the excipient's alone by more than the spread across folds,
the drug's structure has told it nothing about a drug it has not seen.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

KNOWN_SHA256 = {
    "2c542f9c5e7a6636e4c417567da7f71fff9479ab5710b818ed7bee023d4a332d": "DEL.csv (August 2021)",
    "06f84f8d0e76cc36c527027e97ffd527684230f8eaaa4ded94208f449b5ffd02": "DEL_Augmented_Updated.csv (February 2024)",
}

# PubChem titles and formulas as returned on 27 December 2026.
SAME_SUBSTANCE = [
    ("Lactose", [("104938", "alpha-Lactose monohydrate"), ("6134", "beta-Lactose")]),
    ("Povidone", [("6917", "N-vinyl-2-pyrrolidone, the monomer"), ("131751496", "Polyvidone")]),
    ("Dibasic calcium phosphate", [("24441", "Calcium hydrogen phosphate"),
                                   ("21862903", "Dicalcium phosphate-dihydrate")]),
]
NOT_THE_EXCIPIENT = [
    ("174", "Ethylene glycol, C2H6O2"),
    ("6917", "N-vinyl-2-pyrrolidone, C6H9NO"),
    ("11199", "Vinyl alcohol, C2H4O"),
    ("123706", "4-(1-Aminopropyl)-N,N,3-trimethylaniline, C12H20N2; "
               "PubChem lists '2-Hydroxypropyl cellulose' as a synonym"),
]
# Drugs whose reaction with lactose is reported in the preprint's references.
PUBLISHED_LACTOSE_CASES = [
    ("fluoxetine", ["3386", "62857"]),
    ("memantine", ["4054", "181458"]),
    ("nebivolol", ["71301"]),
    ("acyclovir", ["135398513", "2022"]),
]
LACTOSE_IDS = ["104938", "6134"]

SEEDS = range(5)
FOLDS = 5
BITS = 881  # PubChem fingerprint length; the drug's bits come first
MODEL_SEEDS = range(2)
N_TREES = 200
MODEL_INPUTS = [
    ("both fingerprints", slice(0, 2 * BITS)),
    ("drug's only", slice(0, BITS)),
    ("excipient's only", slice(BITS, 2 * BITS)),
]


def load(path: Path) -> tuple[list[tuple[str, str, int]], np.ndarray]:
    """Return (drug CID, excipient CID, 1 if incompatible) per row, and the fingerprint bits."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header[0] != "Drugs" or header[1] != "Excipients" or header[-1] != "Output Value":
            raise ValueError(f"unexpected columns in {path.name}: {header[:2]} ... {header[-1]}")
        if len(header) != 2 * BITS + 3:
            raise ValueError(f"expected {2 * BITS} fingerprint columns, found {len(header) - 3}")
        rows, bits = [], []
        for rec in reader:
            label = rec[-1].strip().lower()
            if label not in ("compatible", "imcompatible", "incompatible"):
                raise ValueError(f"unexpected label {rec[-1]!r}")
            rows.append((rec[0].strip(), rec[1].strip(), int(label != "compatible")))
            bits.append(rec[2:-1])
    return rows, np.array(bits, dtype=np.int8)


def distinct_pairs(rows):
    """Index of the first row of each pair. Pairs that carry both labels are left out."""
    labels, first = defaultdict(set), {}
    for i, (drug, exc, y) in enumerate(rows):
        labels[(drug, exc)].add(y)
        first.setdefault((drug, exc), i)
    keep = [first[k] for k, v in labels.items() if len(v) == 1]
    conflicting = sorted(k for k, v in labels.items() if len(v) == 2)
    return keep, conflicting


def lookup_scores(train, test, column):
    """Score test rows from a table of training incompatibility rates for one ID column."""
    base = sum(r[2] for r in train) / len(train)
    seen, bad = Counter(), Counter()
    for row in train:
        seen[row[column]] += 1
        bad[row[column]] += row[2]
    return np.array([(bad[r[column]] + base) / (seen[r[column]] + 1) for r in test])


def evaluate(train, test, column):
    y = np.array([r[2] for r in test])
    s = lookup_scores(train, test, column)
    acc = float(((s >= 0.5).astype(int) == y).mean())
    auc = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    return acc, auc


def group_folds(rows, column, seed):
    """Folds in which every row of a given drug (or excipient) falls in the same fold."""
    groups = sorted({r[column] for r in rows})
    np.random.default_rng(seed).shuffle(groups)
    fold_of = {g: i % FOLDS for i, g in enumerate(groups)}
    return np.array([fold_of[r[column]] for r in rows])


def row_folds(rows, seed):
    y = np.array([r[2] for r in rows])
    fold = np.empty(len(rows), dtype=int)
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for i, (_, test_idx) in enumerate(splitter.split(np.zeros(len(rows)), y)):
        fold[test_idx] = i
    return fold


def cross_validate(rows, column, held_out):
    """Mean and s.d. over 5 seeds x 5 folds. held_out: None (rows), 0 (drugs) or 1 (excipients)."""
    accs, aucs = [], []
    for seed in SEEDS:
        fold = row_folds(rows, seed) if held_out is None else group_folds(rows, held_out, seed)
        for k in range(FOLDS):
            train = [r for r, f in zip(rows, fold) if f != k]
            test = [r for r, f in zip(rows, fold) if f == k]
            acc, auc = evaluate(train, test, column)
            accs.append(acc)
            if not np.isnan(auc):
                aucs.append(auc)
    return np.mean(accs), np.std(accs), np.mean(aucs), np.std(aucs), len(aucs)


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/{b}"


def report_file(path: Path, models: bool) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, bits = load(path)
    print("=" * 96)
    print(f"{path.name}   sha256 {digest}")
    print(f"  recognised as: {KNOWN_SHA256.get(digest, 'NOT a file this script was written against')}")

    # ---- 1. rows and pairs
    n = len(rows)
    n_bad = sum(r[2] for r in rows)
    keep, conflicting = distinct_pairs(rows)
    clean = [rows[i] for i in keep]
    c_bad = sum(r[2] for r in clean)
    copies = Counter((d, e) for d, e, _ in rows)
    print("\n1. Rows and distinct pairs")
    print(f"  rows                       {n}: incompatible {pct(n_bad, n)}")
    print(f"  distinct drug-excipient pairs  {len(copies)}")
    print(f"  pairs carrying both labels {len(conflicting)}")
    print(f"  distinct pairs, one label  {len(clean)}: incompatible {pct(c_bad, len(clean))}")
    print(f"  drugs {len({r[0] for r in rows})}, excipients {len({r[1] for r in rows})}")
    for label, name in ((1, "incompatible"), (0, "compatible")):
        mult = Counter(copies[(d, e)] for d, e, y in clean if y == label)
        n_rows = sum(k * v for k, v in mult.items())
        spread = ", ".join(f"{k}x: {v}" for k, v in sorted(mult.items()))
        print(f"  {name:<12} {sum(mult.values())} pairs in {n_rows} rows; copies per pair -> pairs: {spread}")

    # ---- 2. the split in the authors' public notebook
    idx = np.arange(n)
    train_idx, rest_idx = train_test_split(idx, test_size=0.3, random_state=42)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=42)
    train = [rows[i] for i in train_idx]
    train_pairs = {(d, e) for d, e, _ in train}
    print("\n2. The split in the authors' notebook: train_test_split(test_size=0.3, random_state=42),")
    print("   then the 30% halved into validation and test with the same seed")
    print(f"  train {len(train_idx)}, validation {len(val_idx)}, test {len(test_idx)} rows")
    for name, part_idx in (("validation", val_idx), ("test", test_idx)):
        part = [rows[i] for i in part_idx]
        dup = [r for r in part if (r[0], r[1]) in train_pairs]
        bad = [r for r in part if r[2] == 1]
        dup_bad = [r for r in bad if (r[0], r[1]) in train_pairs]
        ok = [r for r in part if r[2] == 0]
        dup_ok = [r for r in ok if (r[0], r[1]) in train_pairs]
        print(f"  {name}: rows whose identical pair is also in train  {pct(len(dup), len(part))}")
        print(f"    incompatible rows {pct(len(dup_bad), len(bad))}; compatible rows {pct(len(dup_ok), len(ok))}")
        always = 1 - len(bad) / len(part)
        print(f"    accuracy: always 'compatible' {always:.3f}", end="")
        for column, label in ((1, "excipient-ID table"), (0, "drug-ID table")):
            acc, auc = evaluate(train, part, column)
            print(f" | {label} {acc:.3f} (AUROC {auc:.3f})", end="")
        print()

    # ---- 3. lookup tables under other splits
    print("\n3. Lookup tables, 5 seeds x 5 folds, mean +/- s.d. over folds")
    print(f"  {'data':<16}{'table sees':<15}{'held out':<13}{'accuracy':>15}{'AUROC':>17}{'always compat.':>16}")
    for data_name, data in (("all rows", rows), ("distinct pairs", clean)):
        always = 1 - sum(r[2] for r in data) / len(data)
        for column, sees in ((1, "excipient ID"), (0, "drug ID")):
            for held_out, held in ((None, "rows"), (0, "drugs"), (1, "excipients")):
                a, sa, u, su, _ = cross_validate(data, column, held_out)
                control = "  (control)" if held_out == column else ""
                print(f"  {data_name:<16}{sees:<15}{held:<13}{a:>8.3f} +/- {sa:.3f}{u:>10.3f} +/- {su:.3f}"
                      f"{always:>12.3f}{control}")
    print("  (control): the held-out IDs are the ones the table is keyed on, so it knows nothing; AUROC near 0.5 is expected")

    # ---- 4. one substance under more than one ID
    print("\n4. One substance entered under more than one PubChem ID (distinct pairs)")
    by_exc = defaultdict(dict)
    for d, e, y in clean:
        by_exc[e][d] = y
    for substance, ids in SAME_SUBSTANCE:
        print(f"  {substance}")
        for cid, title in ids:
            drugs = by_exc.get(cid, {})
            print(f"    CID {cid:<10} {title:<36} incompatible {pct(sum(drugs.values()), len(drugs))}")
        (a, _), (b, _) = ids
        shared = sorted(set(by_exc.get(a, {})) & set(by_exc.get(b, {})))
        opposite = [d for d in shared if by_exc[a][d] != by_exc[b][d]]
        print(f"    drugs paired with both IDs: {len(shared)}; with opposite labels: {len(opposite)}"
              f"{'  (drug CIDs ' + ', '.join(opposite) + ')' if opposite else ''}")

    print("\n   Published lactose reactions cited in the preprint, as labelled in this file")
    raw_labels = defaultdict(set)
    for d, e, y in rows:
        raw_labels[(d, e)].add("incompatible" if y else "compatible")
    for drug, cids in PUBLISHED_LACTOSE_CASES:
        found = [f"drug CID {c} + excipient CID {e}: {'/'.join(sorted(raw_labels[(c, e)]))}"
                 for c in cids for e in LACTOSE_IDS if (c, e) in raw_labels]
        print(f"    {drug:<11} {'; '.join(found) if found else 'no row with either lactose ID'}")

    # ---- 5. IDs that are not the excipient
    print("\n5. Frequent excipient IDs that resolve to something other than a tablet excipient (rows)")
    rows_by_exc = Counter(r[1] for r in rows)
    bad_by_exc = Counter(r[1] for r in rows if r[2])
    for cid, title in NOT_THE_EXCIPIENT:
        print(f"    CID {cid:<8} rows {rows_by_exc[cid]:<5} incompatible {bad_by_exc[cid]:<4} {title}")

    # ---- 6. how the labels are distributed over IDs
    exc_counts = defaultdict(lambda: [0, 0])
    drug_counts = defaultdict(lambda: [0, 0])
    for d, e, y in clean:
        exc_counts[e][y] += 1
        drug_counts[d][y] += 1
    never = [v for v in exc_counts.values() if v[1] == 0]
    always_bad = [v for v in exc_counts.values() if v[0] == 0]
    print("\n6. Where the incompatible pairs sit (distinct pairs)")
    print(f"  excipient IDs: {len(exc_counts)}; never incompatible {len(never)} "
          f"(covering {sum(v[0] for v in never)} pairs); only incompatible {len(always_bad)} "
          f"(covering {sum(v[1] for v in always_bad)} pairs); mixed {len(exc_counts) - len(never) - len(always_bad)}")
    with_bad = sorted((v[1] for v in drug_counts.values() if v[1]), reverse=True)
    print(f"  drugs: {len(drug_counts)}; with at least one incompatible pair {len(with_bad)}; "
          f"the 10 drugs with most hold {pct(sum(with_bad[:10]), c_bad)} of incompatible pairs")
    only_bad_drugs = sum(1 for v in drug_counts.values() if v[0] == 0)
    mixed_drugs = len(with_bad) - only_bad_drugs
    print(f"  drugs whose every pair is incompatible: {only_bad_drugs}; drugs with both labels: {mixed_drugs}; "
          f"drugs whose pairs all carry one label: {pct(len(drug_counts) - mixed_drugs, len(drug_counts))}")

    report_inputs(rows, bits, copies)
    if models:
        report_models(rows, bits, keep)
    print()


def report_inputs(rows, bits, copies) -> None:
    """Section 7: what a model that reads the fingerprints is actually given."""
    print("\n7. What a fingerprint model is given")
    by_pair = defaultdict(set)
    by_input = defaultdict(lambda: [0, 0])
    exc_bits = defaultdict(set)
    for (drug, exc, y), row in zip(rows, bits):
        key = row.tobytes()
        by_pair[(drug, exc)].add(key)
        by_input[key][y] += 1
        exc_bits[exc].add(row[BITS:].tobytes())
    repeated = [k for k, n in copies.items() if n > 1]
    identical = sum(1 for k in repeated if len(by_pair[k]) == 1)
    print(f"  pairs with more than one row {len(repeated)}; of those, every row bit-for-bit the same {identical}")
    both = [v for v in by_input.values() if v[0] and v[1]]
    ceiling = sum(max(v) for v in by_input.values()) / len(rows)
    print(f"  distinct inputs {len(by_input)} in {len(rows)} rows; inputs that carry both labels {len(both)} "
          f"(on {sum(sum(v) for v in both)} rows); highest accuracy any function of the input can reach {ceiling:.4f}")
    print(f"  excipient IDs {len(exc_bits)}; distinct excipient fingerprints "
          f"{len({b for v in exc_bits.values() for b in v})}")
    for substance, ids in SAME_SUBSTANCE:
        (a, _), (b, _) = ids
        fa = np.frombuffer(min(exc_bits[a]), dtype=np.int8)
        fb = np.frombuffer(min(exc_bits[b]), dtype=np.int8)
        print(f"    {substance}: CID {a} and CID {b} differ in {int((fa != fb).sum())} of {BITS} bits")
    lactose = min(exc_bits[LACTOSE_IDS[0]])
    same = sorted((k for k, v in exc_bits.items() if lactose in v), key=int)
    print(f"    excipient IDs with exactly lactose's fingerprint: {', '.join(same)}")


def report_models(rows, bits, keep) -> None:
    """Section 8: a random forest on the fingerprints, on the folds the lookup tables use."""
    print(f"\n8. Random forest ({N_TREES} trees, scikit-learn defaults), "
          f"{len(MODEL_SEEDS)} seeds x {FOLDS} folds, mean +/- s.d. over folds")
    print(f"  {'data':<16}{'held out':<13}{'forest is given':<20}{'accuracy':>15}{'AUROC':>17}")
    for data_name, index in (("all rows", np.arange(len(rows))), ("distinct pairs", np.array(keep))):
        data = [rows[i] for i in index]
        x_all = bits[index]
        y_all = np.array([r[2] for r in data])
        for held_out, held in ((None, "rows"), (0, "drugs"), (1, "excipients")):
            for input_name, columns in MODEL_INPUTS:
                accs, aucs = [], []
                for seed in MODEL_SEEDS:
                    fold = row_folds(data, seed) if held_out is None else group_folds(data, held_out, seed)
                    for k in range(FOLDS):
                        test = fold == k
                        forest = RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=4)
                        forest.fit(x_all[~test][:, columns], y_all[~test])
                        score = forest.predict_proba(x_all[test][:, columns])[:, 1]
                        accs.append(float(((score >= 0.5).astype(int) == y_all[test]).mean()))
                        if 0 < y_all[test].sum() < test.sum():
                            aucs.append(float(roc_auc_score(y_all[test], score)))
                print(f"  {data_name:<16}{held:<13}{input_name:<20}{np.mean(accs):>8.3f} +/- {np.std(accs):.3f}"
                      f"{np.mean(aucs):>10.3f} +/- {np.std(aucs):.3f}", flush=True)


def main() -> int:
    models = "--models" in sys.argv[1:]
    paths = [Path(p) for p in sys.argv[1:] if p != "--models"]
    if not paths:
        print(__doc__)
        return 1
    print(f"numpy {np.__version__}; scikit-learn {__import__('sklearn').__version__}\n")
    for path in paths:
        report_file(path, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
