#!/usr/bin/env python3
"""
Where do the labels in the public DE-INTERACT file come from?

    python examples/preprint/label_sources.py DEL.csv

The article behind the file (doi:10.1016/j.ijpharm.2023.122839) says that
incompatible pairs were collected from research papers, and that the excipients
on the FDA label of a reference listed drug were taken as compatible with that
drug. This script checks how far that shows in the file. Standard library only.

Section 1 uses the file alone: how many excipients each drug is paired with,
by the labels the drug carries.

Sections 2 to 4 compare the file with FDA product labels. They read
label_sources_snapshot.json.gz, which label_sources_fetch.py wrote on
27 December 2026 from three public services: PubChem (names for each ID),
RxNorm (the US ingredient name of each drug) and the openFDA drug-label API
(the structured ingredient list of up to 12 labels per drug, brand-name
applications first). The snapshot holds IDs, names and ingredient lists. It
holds no pair and no label from DEL.csv, which is not redistributed here; see
audit_de_interact.py for where to get it and its checksum.

Everything below was fixed before the full run, after an eight-drug spot check
had been read by eye.

Data. One row per pair; pairs that carry both labels are left out. A drug
enters the test if it has an RxNorm ingredient name, openFDA returned at least
one label for it, and the file gives it at least 3 compatible excipients.

Matching an excipient to a label. The label's ingredient list is upper-cased
and punctuation is turned into spaces. Names inverted around a comma
("CELLULOSE, MICROCRYSTALLINE") are also read the other way round. An excipient
ID matches a label if any of its PubChem names (the title and up to 200
synonyms, without registry codes and without names of fewer than 4 letters)
occurs in that text as a whole phrase. Nothing is matched by hand in the strict
version. The lenient version adds HAND_MAP: the four IDs that
audit_de_interact.py already lists as a small molecule standing in for a
polymer.

Coverage. For a drug d and the labels of some drug: the largest share of d's
compatible excipients found on any one of those labels. Own coverage is d
against its own labels. Control coverage is d against the labels of each other
drug in the test, one value per other drug. Common excipients (magnesium
stearate, lactose) are on most labels, so control coverage is far from zero.
The test is the gap.

Reading. The claim "a compatible label mostly means the excipient is listed on
a label of that drug" is supported if, for more than half of the drugs, own
coverage is above the 95th percentile of that drug's control coverages. If the
labels had nothing to do with the file, about one drug in twenty would pass.
Otherwise the claim is not supported.

Reported with no threshold: the share of compatible pairs, and of incompatible
pairs, whose excipient is on any label of the same drug, beside the same share
for the labels of other drugs.

Result of the run this was written for: the claim is not supported by that
rule. 30.4% of drugs pass in the strict version and 37.7% in the lenient one.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("label_sources_snapshot.json.gz")
MIN_EXCIPIENTS = 3
MAX_WORDS = 8
PASS_SHARE = 0.5
REGISTRY = re.compile(
    r"^(UNII|DTXSID|DTXCID|CHEBI|CHEMBL|SCHEMBL|NSC|EINECS|EC |HSDB|MFCD|AKOS|BRN|CCRIS|BDBM|CAS|NCGC|"
    r"BRD|SMR|MLS|HMS|KBIO|SPECTRUM|TOX21|CCG|ZINC|STK|BSPBIO|PRESTWICK|OPREA|IDI1|DIVK|NINDS|LOPAC|"
    r"BPBIO|SPBIO|MAYBRIDGE|EU-|GTPL|REFCHEM|WLN|FT-|CS-|HY-|SR-|AC-|AB\d|Q\d|DB\d|INS |E \d|FEMA|AI3|"
    r"RTECS|EPA )", re.I)

# PubChem ID -> the excipient the file uses it for; NOT_THE_EXCIPIENT in audit_de_interact.py.
HAND_MAP = {
    "174": ["POLYETHYLENE GLYCOL", "POLYETHYLENE GLYCOLS", "MACROGOL"],
    "6917": ["POVIDONE", "POVIDONES", "POLYVINYLPYRROLIDONE"],
    "11199": ["POLYVINYL ALCOHOL"],
    "123706": ["HYDROXYPROPYL CELLULOSE"],
}


def norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()


def excipient_names(entry: dict) -> set[str]:
    names = set()
    for raw in [entry.get("title", "")] + entry.get("synonyms", [])[:200]:
        raw = raw.strip()
        if not raw or REGISTRY.match(raw):
            continue
        n = norm(raw)
        if sum(ch.isalpha() for ch in n) < 4 or len(n.split()) > MAX_WORDS:
            continue
        names.add(n)
    return names


def label_phrases(ingredients: str) -> set[str]:
    """Every run of 1 to MAX_WORDS words in a label's ingredient text, comma inversions included."""
    upper = ingredients.upper()
    extra = []
    inverted = r"((?:[A-Z0-9\-\.]+ ){0,2}[A-Z0-9\-\.]+), ((?:[A-Z0-9\-\.]+)(?: [A-Z0-9\-\.]+)?)"
    for m in re.finditer(inverted, upper):
        before, after = m.group(1).split(), m.group(2).split()
        for k in range(1, len(before) + 1):
            for j in range(1, len(after) + 1):
                extra.append(" ".join(after[:j] + before[-k:]))
    phrases = set()
    for part in upper.split(" | ") + extra:
        words = norm(part).split()
        for i in range(len(words)):
            for j in range(i + 1, min(i + MAX_WORDS, len(words)) + 1):
                phrases.add(" ".join(words[i:j]))
    return phrases


def load_pairs(path: Path) -> dict[tuple[str, str], int]:
    """Distinct (drug ID, excipient ID) pairs with one label; 1 is incompatible."""
    labels = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for rec in reader:
            label = int(rec[-1].strip().lower() != "compatible")
            labels[(rec[0].strip(), rec[1].strip())].add(label)
    return {k: next(iter(v)) for k, v in labels.items() if len(v) == 1}


def percentile(values, q: float) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def coverage(excipients: set[str], label_sets: list[set[str]]) -> float:
    return max(len(excipients & m) for m in label_sets) / len(excipients)


def list_shapes(pairs: dict[tuple[str, str], int]) -> None:
    by_drug, by_exc = defaultdict(dict), defaultdict(dict)
    for (d, e), y in pairs.items():
        by_drug[d][e] = y
        by_exc[e][d] = y
    print("\n1. How many excipients each drug is paired with, by the labels the drug carries")
    groups = (("never incompatible", lambda v: not any(v)),
              ("always incompatible", lambda v: all(v)),
              ("both labels", lambda v: any(v) and not all(v)))
    for name, keep in groups:
        sizes = [len(v) for v in by_drug.values() if keep(v.values())]
        print(f"   {name:<20} drugs {len(sizes):4d}   excipients per drug: median "
              f"{statistics.median(sizes):g}, quartiles {percentile(sizes, 0.25):g} to "
              f"{percentile(sizes, 0.75):g}, largest {max(sizes)}; "
              f"paired with one excipient only: {sum(s == 1 for s in sizes)}")
    only_bad = [len(v) for v in by_exc.values() if all(v.values())]
    in_good = {e for e, v in by_exc.items() if not all(v.values())}
    in_bad = {e for e, v in by_exc.items() if any(v.values())}
    print(f"   excipient IDs in compatible pairs {len(in_good)}, in incompatible pairs {len(in_bad)}, "
          f"in both {len(in_good & in_bad)}")
    print(f"   excipient IDs that are only ever incompatible: {len(only_bad)}; "
          f"of those, paired with one drug: {sum(n == 1 for n in only_bad)}")
    d_good = {d for d, v in by_drug.items() if not all(v.values())}
    d_bad = {d for d, v in by_drug.items() if any(v.values())}
    print(f"   drug IDs in compatible pairs {len(d_good)}, in incompatible pairs {len(d_bad)}, "
          f"in both {len(d_good & d_bad)}")


def run(tag: str, pairs, names_by_exc, labels, titles) -> float:
    name_to_exc = defaultdict(set)
    for exc, names in names_by_exc.items():
        for n in names:
            name_to_exc[n].add(exc)

    matched = {}  # drug -> one set of excipient IDs per label
    for drug, entry in labels.items():
        sets = []
        for lab in entry["labels"]:
            found = set()
            for phrase in label_phrases(lab["ingredients"]):
                found |= name_to_exc.get(phrase, set())
            sets.append(found)
        if sets:
            matched[drug] = sets
    on_any_label = {d: set().union(*s) for d, s in matched.items()}
    matchable = set().union(*on_any_label.values()) if on_any_label else set()

    compat, incompat = defaultdict(set), defaultdict(set)
    for (d, e), y in pairs.items():
        (incompat if y else compat)[d].add(e)

    test = sorted((d for d in matched if len(compat[d]) >= MIN_EXCIPIENTS), key=int)
    exc_in_file = {e for (_, e) in pairs}
    print(f"\n{tag}")
    print(f"   excipient IDs in the file {len(exc_in_file)}; found on at least one label of any drug "
          f"{len(matchable & exc_in_file)}")
    print(f"   drugs in the test {len(test)} (a label came back and the file gives 3 or more "
          f"compatible excipients)")

    own, p95, med, rank = {}, {}, {}, []
    for d in test:
        own[d] = coverage(compat[d], matched[d])
        controls = [coverage(compat[d], matched[o]) for o in test if o != d]
        p95[d], med[d] = percentile(controls, 0.95), statistics.median(controls)
        rank.append(sum(c < own[d] for c in controls) / len(controls))
    n = len(test)
    passed = sum(own[d] > p95[d] for d in test)
    print(f"   own coverage: median {statistics.median(own.values()):.3f}, quartiles "
          f"{percentile(own.values(), 0.25):.3f} to {percentile(own.values(), 0.75):.3f}")
    print(f"   control coverage: median of each drug's median {statistics.median(med.values()):.3f}; "
          f"median of each drug's 95th percentile {statistics.median(p95.values()):.3f}")
    print(f"   PRIMARY: drugs whose own coverage is above the 95th percentile of their controls: "
          f"{passed}/{n} ({100 * passed / n:.1f}%); about 5% expected if the labels were unrelated")
    print(f"   mean share of controls that own coverage beats: {100 * statistics.mean(rank):.1f}%")
    print(f"   drugs with every compatible excipient on one label: "
          f"{sum(v == 1.0 for v in own.values())}/{n}; with 80% or more: "
          f"{sum(v >= 0.8 for v in own.values())}/{n}; with half or more: "
          f"{sum(v >= 0.5 for v in own.values())}/{n}")

    subgroups = (("never incompatible", [d for d in test if not incompat[d]]),
                 ("both labels", [d for d in test if incompat[d]]),
                 ("labels from a brand application (NDA)", [d for d in test if labels[d]["query"] == "nda"]),
                 ("labels from any application", [d for d in test if labels[d]["query"] == "any"]))
    for name, group in subgroups:
        if group:
            ok = sum(own[d] > p95[d] for d in group)
            print(f"     {name:<40} drugs {len(group):4d}  median own coverage "
                  f"{statistics.median(own[d] for d in group):.3f}  above control 95th percentile "
                  f"{ok}/{len(group)} ({100 * ok / len(group):.1f}%)")

    # The same test with the denominator limited to excipients this matcher finds on some label.
    own_m, pass_m = [], []
    for d in test:
        c = compat[d] & matchable
        if len(c) < MIN_EXCIPIENTS:
            continue
        o = coverage(c, matched[d])
        controls = [coverage(c, matched[x]) for x in test if x != d]
        own_m.append(o)
        pass_m.append(o > percentile(controls, 0.95))
    print(f"   counting only excipients found on some label: drugs {len(own_m)}, median own coverage "
          f"{statistics.median(own_m):.3f}, above control 95th percentile {sum(pass_m)}/{len(pass_m)} "
          f"({100 * sum(pass_m) / len(pass_m):.1f}%)")

    drugs_with_labels = sorted(matched, key=int)
    for name, side in (("compatible", compat), ("incompatible", incompat)):
        total = hits = 0
        control_share = []
        for d in drugs_with_labels:
            others = [o for o in drugs_with_labels if o != d]
            for e in side[d]:
                total += 1
                hits += e in on_any_label[d]
                control_share.append(sum(e in on_any_label[o] for o in others) / len(others))
        if total:
            print(f"   {name} pairs of drugs with a label: {total}; excipient on a label of the same "
                  f"drug {hits} ({100 * hits / total:.1f}%); on the labels of another drug, on average "
                  f"{100 * statistics.mean(control_share):.1f}%")

    print("   lowest own coverage (own / control 95th percentile / compatible excipients / labels / "
          "route of the first label):")
    for d in sorted(test, key=lambda d: (own[d], int(d)))[:8]:
        route = ", ".join(labels[d]["labels"][0].get("route") or ["not given"]).lower()
        print(f"     CID {d:>10s} {titles[d]:<26.26s} {own[d]:.2f} / {p95[d]:.2f} / "
              f"{len(compat[d]):2d} / {len(matched[d]):2d} / {route}")
    return passed / n


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    data = Path(sys.argv[1])
    pairs = load_pairs(data)
    with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as fh:
        snap = json.load(fh)

    drugs = sorted({d for d, _ in pairs}, key=int)
    excipients = sorted({e for _, e in pairs}, key=int)
    bad = sum(pairs.values())
    print(f"{data.name}: {len(pairs)} distinct pairs with one label ({bad} incompatible), "
          f"{len(drugs)} drugs, {len(excipients)} excipient IDs")
    list_shapes(pairs)

    missing = [c for c in drugs if c not in snap["drugs"]] + [c for c in excipients if c not in snap["excipients"]]
    if missing:
        print(f"\nThe snapshot has no entry for {len(missing)} IDs in this file, so sections 2 to 4 "
              f"cover the first file only (DEL.csv). First missing: {missing[:5]}")
        return 1

    named = [d for d in drugs if snap["drugs"][d]["rxnorm"]]
    usable = {d: snap["drugs"][d] for d in named if snap["drugs"][d]["labels"]}
    compat_pairs = [(d, e) for (d, e), y in pairs.items() if y == 0]
    print(f"\n2. Names and labels (snapshot retrieved {snap['retrieved']})")
    print(f"   drugs with an RxNorm ingredient name {len(named)}/{len(drugs)}; with at least one label "
          f"{len(usable)}")
    print(f"     labels from a brand application (NDA) "
          f"{sum(v['query'] == 'nda' for v in usable.values())}, from any application "
          f"{sum(v['query'] == 'any' for v in usable.values())}")
    print(f"   labels kept {sum(len(v['labels']) for v in usable.values())} (at most 12 per drug)")
    print(f"   compatible pairs {len(compat_pairs)}; of drugs with a label "
          f"{sum(d in usable for d, _ in compat_pairs)}")

    titles = {d: (snap["drugs"][d]["title"] or "?") for d in drugs}
    strict = {e: excipient_names(snap["excipients"][e]) for e in excipients}
    print(f"   excipient IDs with at least one usable PubChem name "
          f"{sum(bool(v) for v in strict.values())}/{len(excipients)}")

    share_strict = run("3. STRICT: PubChem names only", pairs, strict, usable, titles)
    lenient = {e: set(v) | {norm(x) for x in HAND_MAP.get(e, [])} for e, v in strict.items()}
    share_lenient = run("4. LENIENT: PubChem names plus the four polymer stand-ins",
                        pairs, lenient, usable, titles)

    print("\nReading, by the rule fixed before the run (more than half of the drugs must pass):")
    for name, share in (("strict", share_strict), ("lenient", share_lenient)):
        verdict = "supported" if share > PASS_SHARE else "not supported"
        print(f"   {name:<8} {100 * share:.1f}% of drugs pass: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
