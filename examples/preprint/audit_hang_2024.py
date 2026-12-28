#!/usr/bin/env python3
"""
The checks of the DE-INTERACT audit, run on the public data of Hang et al. (2024).

    python examples/preprint/audit_hang_2024.py dataset.csv [DEL.csv] [--models]

Hang et al., Int. J. Pharm. 2024, 653, 123884 (doi:10.1016/j.ijpharm.2024.123884)
collected 3,544 drug-excipient pairs from the DE-INTERACT article and from the
Handbook of Pharmaceutical Excipients, and released them with their code.

  dataset.csv   3,544 rows: API_CID, Excipient_CID, Outcome1, API_Smiles, Excipient_Smiles
    github.com/phuongnvp/drug_exp_compatibility, commit e8adae6eb2, GPL-3.0
    sha256 583f19c4ada9f9c2a71958e930e2591b414460892151eb5332e7898ca86f8cdb

The file is not redistributed here. Give DEL.csv (the first DE-INTERACT file,
see audit_de_interact.py) as a second argument to print section 2.

Sections 1 to 4 and 6 need numpy only. --models adds section 5 and needs
scikit-learn and RDKit; it takes a few minutes.

The plan below was fixed after looking at the file's columns and before any
label was counted. It was run once, and no setting was changed afterwards.

1. Rows, distinct pairs, repeated pairs, pairs that carry both labels.
2. Overlap with the first DE-INTERACT file, by drug CID and excipient CID.
3. How the labels are spread over drugs and over excipients.
4. The lookup tables under the authors' own split. Their code splits the rows at
   random 60/20/20 (train_test_split with test_size 0.4, then 0.5, no
   stratification, no seed); seeds 0 to 19 are used here. A table is fitted on
   the training rows. Its threshold is chosen on the validation rows as the one
   with the best F1 over 0 to 1 in steps of 0.001, the authors' first procedure.
   The test rows give accuracy, precision, recall, the mean of recall and
   specificity (the figure the article calls AUC), MCC and the AUROC.
   Rule: a table "reproduces the published score" only if its mean test accuracy
   is at least 0.95 and its mean of recall and specificity is at least 0.91,
   each within 0.02 of the published test-set values of 0.97 and 0.93.
5. AUROC on distinct pairs under pairs at random, drugs held out and excipients
   held out. Lookup tables: 5 seeds of 5 folds. Random forest (scikit-learn
   defaults, 200 trees) on Morgan fingerprints (radius 2, 2,048 bits) from the
   file's SMILES, given both molecules, the drug alone or the excipient alone:
   2 seeds of 5 folds, on the folds the tables use.
   Rule: with drugs held out, or with excipients held out, the forest given both
   molecules "uses the pair" only if its mean AUROC exceeds the best predictor
   given one ID or one molecule by more than its own s.d. across folds.
6. One substance under two IDs: CIDs that share a SMILES and carry opposite
   labels with the same partner, and the two lactose IDs.

Result, 27 December 2026. Rule 4 was not met: the drug-ID table reaches 0.941
accuracy and 0.889 mean of recall and specificity, the excipient-ID table 0.896
and 0.708, so neither reproduces the published score. Rule 5: the forest given
both molecules does not show that it uses the pair, with drugs held out (0.821
against 0.883 for the excipient's fingerprint alone) or with excipients held out
(0.924 against 0.968 for the drug's alone). These forests are not the authors'
model, which was not rerun.

A lookup table is the one in openmix.benchmarks.pair_shortcuts: for each ID met
in training, the share of its training rows labelled incompatible, shrunk toward
the training base rate by one pseudo-count. It holds no structure and sees one
member of the pair.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from openmix.benchmarks.pair_shortcuts import (
    HELD_OUT,
    auroc,
    distinct_pairs,
    folds,
    lookup_scores,
    shortcut_table,
)

SHA256 = "583f19c4ada9f9c2a71958e930e2591b414460892151eb5332e7898ca86f8cdb"
COLUMNS = ["API_CID", "Excipient_CID", "Outcome1", "API_Smiles", "Excipient_Smiles"]
# Test-set figures of the stacked model, section 3.6 of the article.
PUBLISHED_TEST = {"accuracy": 0.97, "precision": 0.80, "recall": 0.88, "mean_rs": 0.93, "mcc": 0.82}
RULE_ACCURACY, RULE_MEAN_RS = 0.95, 0.91
SPLIT_SEEDS = range(20)
SEEDS, FOLDS = range(5), 5
MODEL_SEEDS, N_TREES = range(2), 200
FP_RADIUS, FP_BITS = 2, 2048
LACTOSE_IDS = ["104938", "6134"]
NAMES = {"pairs": "pairs at random", "left": "drugs held out", "right": "excipients held out"}


def cid(text: str) -> str:
    text = text.strip()
    return text[:-2] if text.endswith(".0") else text


def load(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != COLUMNS:
            raise ValueError(f"unexpected columns in {path.name}: {header}")
        rows = [(cid(r[0]), cid(r[1]), int(r[2]), r[3].strip(), r[4].strip()) for r in reader]
    return rows


def load_de_interact(path: Path) -> dict[tuple[str, str], set[int]]:
    """Labels per (drug CID, excipient CID) in the first DE-INTERACT file; 1 is incompatible."""
    labels: dict[tuple[str, str], set[int]] = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header[0] != "Drugs" or header[1] != "Excipients" or header[-1] != "Output Value":
            raise ValueError(f"unexpected columns in {path.name}")
        for rec in reader:
            labels[(cid(rec[0]), cid(rec[1]))].add(int(rec[-1].strip().lower() != "compatible"))
    return labels


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"


def split_rows(n: int, seed: int):
    """The authors' split: 60/20/20 of the rows at random, unstratified."""
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(round(0.6 * n)), int(round(0.8 * n))
    return order[:a], order[a:b], order[b:]


def threshold_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int((pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    denom = float(np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {
        "accuracy": (tp + tn) / y.size,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall,
        "mean_rs": (recall + spec) / 2,
        "mcc": (tp * tn - fp * fn) / denom if denom else 0.0,
    }


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    best, best_t = -1.0, 0.5
    for t in np.arange(0, 1, 0.001):
        pred = scores >= t
        tp = int((pred & (y == 1)).sum())
        f1 = 2 * tp / (int(pred.sum()) + int((y == 1).sum())) if tp else 0.0
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def section_1_to_3(rows, de_path: Path | None):
    drug = [r[0] for r in rows]
    exc = [r[1] for r in rows]
    y = [r[2] for r in rows]
    n_pos = sum(y)
    print("1. Rows and distinct pairs")
    print(f"  rows {len(rows)}: label 1 {pct(n_pos, len(rows))}; the article gives 344 incompatible pairs")
    keep, conflicting = distinct_pairs(drug, exc, y)
    copies = Counter(zip(drug, exc))
    print(f"  distinct drug-excipient pairs {len(copies)}; pairs on more than one row "
          f"{sum(1 for c in copies.values() if c > 1)}; pairs carrying both labels {len(conflicting)}")
    kept_pos = sum(y[i] for i in keep)
    print(f"  distinct pairs, one label {len(keep)}: incompatible {pct(kept_pos, len(keep))}")
    print(f"  drug IDs {len(set(drug))} ({len({r[3] for r in rows})} SMILES), "
          f"excipient IDs {len(set(exc))} ({len({r[4] for r in rows})} SMILES)")

    print("\n2. Overlap with the first DE-INTERACT file")
    if de_path is None:
        print("  skipped: give DEL.csv as the second argument")
    else:
        de = load_de_interact(de_path)
        de_only = {k: next(iter(v)) for k, v in de.items() if len(v) == 1}
        print(f"  DE-INTERACT file: {len(de)} pairs, {sum(1 for v in de_only.values() if v == 0)} only compatible, "
              f"{sum(1 for v in de_only.values() if v == 1)} only incompatible, {len(de) - len(de_only)} both")
        for label, name in ((0, "compatible"), (1, "incompatible")):
            mine = [(drug[i], exc[i]) for i in keep if y[i] == label]
            same = sum(1 for k in mine if de_only.get(k) == label)
            opposite = sum(1 for k in mine if de_only.get(k) == 1 - label)
            both = sum(1 for k in mine if k in de and k not in de_only)
            absent = sum(1 for k in mine if k not in de)
            print(f"  {name:<13}{len(mine):>5} pairs: in the DE-INTERACT file with the same label {pct(same, len(mine))}, "
                  f"opposite label {opposite}, both labels there {both}, not in it {pct(absent, len(mine))}")
        here = {(drug[i], exc[i]) for i in range(len(rows))}
        for label, name in ((0, "compatible"), (1, "incompatible")):
            theirs = [k for k, v in de_only.items() if v == label]
            print(f"  DE-INTERACT's {len(theirs)} only-{name} pairs: {pct(sum(1 for k in theirs if k in here), len(theirs))} "
                  f"are in this file")

    print("\n3. How the labels are spread (distinct pairs)")
    for column, name in ((drug, "drugs"), (exc, "excipient IDs")):
        seen: dict[str, set[int]] = defaultdict(set)
        size: Counter = Counter()
        for i in keep:
            seen[column[i]].add(y[i])
            size[column[i]] += 1
        never = [k for k, v in seen.items() if v == {0}]
        always = [k for k, v in seen.items() if v == {1}]
        both = [k for k, v in seen.items() if len(v) == 2]
        print(f"  {name}: {len(seen)}; every pair carries one label {pct(len(never) + len(always), len(seen))} "
              f"(never incompatible {len(never)}, always {len(always)}); both labels {len(both)}")
        for group, members in (("never incompatible", never), ("always incompatible", always), ("both labels", both)):
            if members:
                sizes = sorted(size[m] for m in members)
                print(f"    {group:<20} median {int(np.median(sizes))} partners "
                      f"(quartiles {int(np.percentile(sizes, 25))} to {int(np.percentile(sizes, 75))}), "
                      f"{sum(1 for s in sizes if s == 1)} with one partner")
    return drug, exc, np.array(y), keep


def section_4(drug, exc, y):
    print(f"\n4. Lookup tables under the authors' split (rows at random 60/20/20, {len(SPLIT_SEEDS)} seeds), test rows")
    print(f"  {'predictor':<34}{'accuracy':>17}{'precision':>17}{'recall':>17}{'mean rec/spec':>17}{'MCC':>17}{'AUROC':>17}")
    p = PUBLISHED_TEST
    print(f"  {'stacked model, as published':<34}{p['accuracy']:>17.2f}{p['precision']:>17.2f}{p['recall']:>17.2f}"
          f"{p['mean_rs']:>17.2f}{p['mcc']:>17.2f}{'not reported':>17}")
    verdicts = []
    for ids, name in ((drug, "lookup table, drug's ID only"), (exc, "lookup table, excipient's ID only")):
        runs: dict[str, list[float]] = defaultdict(list)
        for seed in SPLIT_SEEDS:
            train, val, test = split_rows(y.size, seed)
            tr_ids = [ids[i] for i in train]
            t = best_f1_threshold(y[val], lookup_scores(tr_ids, y[train], [ids[i] for i in val]))
            scores = lookup_scores(tr_ids, y[train], [ids[i] for i in test])
            for key, value in threshold_metrics(y[test], scores >= t).items():
                runs[key].append(value)
            runs["auroc"].append(auroc(y[test], scores))
        cell = {k: f"{np.mean(v):.3f} +/- {np.std(v):.3f}" for k, v in runs.items()}
        print(f"  {name:<34}{cell['accuracy']:>17}{cell['precision']:>17}{cell['recall']:>17}"
              f"{cell['mean_rs']:>17}{cell['mcc']:>17}{cell['auroc']:>17}")
        ok = np.mean(runs["accuracy"]) >= RULE_ACCURACY and np.mean(runs["mean_rs"]) >= RULE_MEAN_RS
        verdicts.append(f"  rule ({RULE_ACCURACY} accuracy and {RULE_MEAN_RS} mean of recall and specificity): "
                        f"the {name.split(', ')[1]} table {'reproduces' if ok else 'does NOT reproduce'} the published score")
    always = [float((y[split_rows(y.size, s)[2]] == 0).mean()) for s in SPLIT_SEEDS]
    print(f"  {'always answer compatible':<34}{np.mean(always):>9.3f} +/- {np.std(always):.3f}")
    print("\n".join(verdicts))


def fingerprints(smiles: list[str]) -> tuple[dict[str, np.ndarray], int]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    out, failed = {}, 0
    for s in sorted(set(smiles)):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            failed += 1
            out[s] = np.zeros(FP_BITS, dtype=np.uint8)
        else:
            out[s] = generator.GetFingerprintAsNumPy(mol).astype(np.uint8)
    return out, failed


def section_5(rows, drug, exc, y, keep, models: bool):
    print(f"\n5. AUROC on the {len(keep)} distinct pairs, mean +/- s.d. over folds")
    d = [drug[i] for i in keep]
    e = [exc[i] for i in keep]
    yk = y[keep]
    results: dict[tuple[str, str], tuple[float, float]] = {}
    for row in shortcut_table(d, e, yk, n_folds=FOLDS, seeds=SEEDS, names=("drug", "excipient")):
        held = {"pairs": "pairs", "drug": "left", "excipient": "right"}[row.held_out]
        results[(f"{row.table}'s ID (lookup table)", held)] = (row.auroc_mean, row.auroc_sd)
    if models:
        from sklearn.ensemble import RandomForestClassifier

        fp_d, bad_d = fingerprints([r[3] for r in rows])
        fp_e, bad_e = fingerprints([r[4] for r in rows])
        print(f"  Morgan fingerprints: radius {FP_RADIUS}, {FP_BITS} bits; SMILES RDKit could not read: "
              f"{bad_d} drug, {bad_e} excipient (given an all-zero fingerprint)")
        xd = np.array([fp_d[rows[i][3]] for i in keep])
        xe = np.array([fp_e[rows[i][4]] for i in keep])
        inputs = [("drug's fingerprint (forest)", xd), ("excipient's fingerprint (forest)", xe),
                  ("both fingerprints (forest)", np.hstack([xd, xe]))]
        for name, x in inputs:
            for held in HELD_OUT:
                values = []
                for seed in MODEL_SEEDS:
                    for train, test in folds(d, e, yk, held, FOLDS, seed):
                        if not 0 < yk[test].sum() < test.size:
                            continue
                        forest = RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=4)
                        forest.fit(x[train], yk[train])
                        values.append(auroc(yk[test], forest.predict_proba(x[test])[:, 1]))
                results[(name, held)] = (float(np.mean(values)), float(np.std(values)))
            print(f"  fitted: {name}", flush=True)
    print(f"  {'the predictor is given':<36}" + "".join(f"{NAMES[h]:>24}" for h in HELD_OUT))
    order = ["drug's ID (lookup table)", "excipient's ID (lookup table)", "drug's fingerprint (forest)",
             "excipient's fingerprint (forest)", "both fingerprints (forest)"]
    for name in order:
        if (name, "pairs") in results:
            print(f"  {name:<36}" + "".join(
                f"{results[(name, h)][0]:>15.3f} +/- {results[(name, h)][1]:.3f}" for h in HELD_OUT))
    if models:
        for held in ("left", "right"):
            both_mean, both_sd = results[("both fingerprints (forest)", held)]
            others = {n: results[(n, held)][0] for n in order[:-1]}
            best = max(others, key=others.get)
            uses = both_mean - others[best] > both_sd
            print(f"  rule, {NAMES[held]}: both fingerprints {both_mean:.3f} +/- {both_sd:.3f}; best with one ID or one "
                  f"molecule is the {best} at {others[best]:.3f}: the forest {'USES' if uses else 'does not show it uses'} the pair")
    else:
        print("  forests skipped: add --models")


def section_6(rows, drug, exc, y):
    print("\n6. One substance under two IDs")
    for column, smi, partner, name in ((exc, 4, drug, "excipient"), (drug, 3, exc, "drug")):
        ids_of: dict[str, set[str]] = defaultdict(set)
        for i, r in enumerate(rows):
            ids_of[r[smi]].add(column[i])
        twins = {s: sorted(v, key=int) for s, v in ids_of.items() if len(v) > 1}
        label = {(column[i], partner[i]): y[i] for i in range(len(rows))}
        shared = opposite = 0
        for members in twins.values():
            partners = defaultdict(set)
            for i in range(len(rows)):
                if column[i] in members:
                    partners[partner[i]].add(column[i])
            for p, who in partners.items():
                if len(who) > 1:
                    shared += 1
                    opposite += len({int(label[(m, p)]) for m in who}) > 1
        print(f"  {name} SMILES entered under more than one CID: {len(twins)}; partners paired with more than one "
              f"of the IDs: {shared}; of those, with opposite labels: {opposite}")
    for lid in LACTOSE_IDS:
        idx = [i for i in range(len(rows)) if exc[i] == lid]
        print(f"  lactose, excipient CID {lid}: {len(idx)} rows, incompatible {int(sum(y[i] for i in idx))}")
    by_drug = defaultdict(dict)
    for i in range(len(rows)):
        if exc[i] in LACTOSE_IDS:
            by_drug[drug[i]][exc[i]] = int(y[i])
    two = {k: v for k, v in by_drug.items() if len(v) == 2}
    print(f"  drugs paired with both lactose IDs: {len(two)}; with opposite labels: "
          f"{sum(1 for v in two.values() if len(set(v.values())) == 2)}")


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--models"]
    if not args:
        print(__doc__)
        return 1
    path = Path(args[0])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"numpy {np.__version__}\n{path.name}   sha256 {digest}")
    print("  recognised as the file at commit e8adae6eb2" if digest == SHA256 else "  NOT the file this script was written for")
    rows = load(path)
    drug, exc, y, keep = section_1_to_3(rows, Path(args[1]) if len(args) > 1 else None)
    section_4(drug, exc, y)
    section_5(rows, drug, exc, y, keep, "--models" in sys.argv[1:])
    section_6(rows, drug, exc, y)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
