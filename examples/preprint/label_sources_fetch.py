#!/usr/bin/env python3
"""
Build the snapshot that label_sources.py reads.

    python examples/preprint/label_sources_fetch.py DEL.csv CACHE_DIR [--max-requests N]

Three public services, no key, standard library only. Only compound IDs and
drug names are sent.

  1. PubChem PUG REST: the title and up to 200 synonyms of every ID in the file.
  2. NLM RxNav: the RxNorm ingredient name of each drug, tried on up to ten of
     its PubChem names. PubChem titles are not always US names (salbutamol is
     albuterol), so labels are looked up by the RxNorm name.
  3. openFDA drug-label API: for each drug with an RxNorm name, the labels whose
     generic name contains that name and whose application number starts with
     NDA (the brand-name applications, which is where a reference listed drug
     sits). If there is none, a second request without the application filter.
     At most 12 labels are kept per drug, in the order openFDA returns them.
     From each label only identifiers and the structured ingredient list
     (spl_product_data_elements) are kept; no label text.

These rules were fixed before the first full run. Each stage writes a JSON file
in CACHE_DIR and skips what is already there. openFDA allows 1,000 requests a
day without a key, so stage 3 stops at --max-requests (default 900) and can be
finished by a later run. When all three stages are complete the snapshot is
written beside this script.

openFDA is updated weekly, so a snapshot built on another day will differ a
little from the committed one, which was built on 27 December 2026.
"""

from __future__ import annotations

import csv
import datetime
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("label_sources_snapshot.json.gz")
UA = {"User-Agent": "openmix-label-source-check/0.1", "Accept-Encoding": "gzip"}
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
RXNAV = "https://rxnav.nlm.nih.gov/REST/"
OPENFDA = "https://api.fda.gov/drug/label.json"
SYNONYMS_KEPT = 200
LABELS_PER_DRUG = 12
OPENFDA_PAUSE = 1.2
REGISTRY = re.compile(
    r"^(UNII|DTXSID|DTXCID|CHEBI|CHEMBL|SCHEMBL|NSC|EINECS|EC |HSDB|MFCD|AKOS|BRN|CCRIS|BDBM|CAS|NCGC|"
    r"BRD|SMR|MLS|HMS|KBIO|SPECTRUM|TOX21|CCG|ZINC|STK|BSPBIO|PRESTWICK|OPREA|IDI1|DIVK|NINDS|LOPAC|"
    r"BPBIO|SPBIO|MAYBRIDGE|EU-|GTPL|REFCHEM|WLN|FT-|CS-|HY-|SR-|AC-|AB\d|Q\d|DB\d)", re.I)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
    return raw


def get_json(url: str, tries: int = 4):
    """The decoded response, or None if the service has no such record or keeps failing."""
    for attempt in range(tries):
        try:
            return json.loads(fetch(url).decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(2 + 2 * attempt)
        except (urllib.error.URLError, TimeoutError, ValueError):
            time.sleep(2 + 2 * attempt)
    return None


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ids_in(path: Path) -> tuple[list[str], list[str]]:
    drugs, excipients = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for rec in reader:
            drugs.add(rec[0].strip())
            excipients.add(rec[1].strip())
    return sorted(drugs, key=int), sorted(excipients, key=int)


def pubchem_names(cids: list[str], out: Path) -> dict:
    have = load(out)
    todo = [c for c in cids if c not in have]
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        base = PUBCHEM + ",".join(chunk)
        t = get_json(base + "/property/Title/JSON") or {}
        s = get_json(base + "/synonyms/JSON") or {}
        titles = {str(p["CID"]): p.get("Title", "")
                  for p in t.get("PropertyTable", {}).get("Properties", [])}
        synonyms = {str(p["CID"]): p.get("Synonym", [])
                    for p in s.get("InformationList", {}).get("Information", [])}
        for c in chunk:
            have[c] = {"title": titles.get(c, ""), "synonyms": synonyms.get(c, [])[:SYNONYMS_KEPT]}
        out.write_text(json.dumps(have), encoding="utf-8")
        print(f"  pubchem {min(i + 40, len(todo))}/{len(todo)}", flush=True)
        time.sleep(0.5)
    return have


def candidate_names(entry: dict) -> list[str]:
    names, seen = [], set()
    for n in [entry.get("title", "")] + entry.get("synonyms", []):
        n = n.strip()
        if not n or n.lower() in seen or not 4 <= len(n) <= 45 or REGISTRY.match(n):
            continue
        if re.fullmatch(r"[\d\-]+", n) or sum(ch.isalpha() for ch in n) < 4:
            continue
        seen.add(n.lower())
        names.append(n)
        if len(names) == 10:
            break
    return names


def rxnorm_ingredient(name: str):
    """(ingredient name, rxcui) if RxNorm resolves the name to exactly one ingredient."""
    j = get_json(RXNAV + "rxcui.json?search=2&name=" + urllib.parse.quote(name))
    time.sleep(0.08)
    ids = (j or {}).get("idGroup", {}).get("rxnormId") or []
    if not ids:
        return None
    p = (get_json(RXNAV + f"rxcui/{ids[0]}/properties.json") or {}).get("properties") or {}
    time.sleep(0.08)
    if p.get("tty") == "IN":
        return p["name"], p["rxcui"]
    rel = get_json(RXNAV + f"rxcui/{ids[0]}/related.json?tty=IN") or {}
    time.sleep(0.08)
    groups = rel.get("relatedGroup", {}).get("conceptGroup", [])
    props = [c for g in groups for c in g.get("conceptProperties", [])]
    return (props[0]["name"], props[0]["rxcui"]) if len(props) == 1 else None


def rxnorm_names(drugs: list[str], names: dict, out: Path) -> dict:
    have = load(out)
    for n, cid in enumerate(drugs, 1):
        if cid in have:
            continue
        have[cid] = None
        for name in candidate_names(names.get(cid, {})):
            found = rxnorm_ingredient(name)
            if found:
                have[cid] = {"name": found[0], "rxcui": found[1], "via": name}
                break
        if n % 25 == 0 or n == len(drugs):
            out.write_text(json.dumps(have), encoding="utf-8")
            print(f"  rxnorm {n}/{len(drugs)}", flush=True)
    out.write_text(json.dumps(have), encoding="utf-8")
    return have


class Budget:
    def __init__(self, limit: int):
        self.limit, self.used = limit, 0

    def spend(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


def openfda(search: str, budget: Budget):
    """(results, total); ([], 0) for no match; None if the request could not be made."""
    url = f"{OPENFDA}?search={search}&limit={LABELS_PER_DRUG}"
    for attempt in range(4):
        if not budget.spend():
            return None
        try:
            data = json.loads(fetch(url).decode("utf-8"))
            time.sleep(OPENFDA_PAUSE)
            return data.get("results", []), data.get("meta", {}).get("results", {}).get("total", 0)
        except urllib.error.HTTPError as e:
            time.sleep(OPENFDA_PAUSE)
            if e.code == 404:
                return [], 0
            time.sleep((30 if e.code == 429 else 5) * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError):
            time.sleep(5 * (attempt + 1))
    return None


def keep(result: dict) -> dict:
    o = result.get("openfda", {})
    return {
        "set_id": result.get("set_id"),
        "effective_time": result.get("effective_time"),
        "application_number": o.get("application_number", []),
        "route": o.get("route", []),
        "ingredients": " | ".join(result.get("spl_product_data_elements", [])),
    }


def fda_labels(rx: dict, out: Path, limit: int) -> tuple[dict, bool]:
    have = load(out)
    budget = Budget(limit)
    todo = [c for c in sorted(rx, key=int) if rx[c] and c not in have]
    complete = True
    for n, cid in enumerate(todo, 1):
        name = urllib.parse.quote(f'"{rx[cid]["name"]}"')
        kind = "nda"
        got = openfda(f"openfda.generic_name:{name}+AND+openfda.application_number:NDA*", budget)
        if got is not None and not got[0]:
            kind = "any"
            got = openfda(f"openfda.generic_name:{name}", budget)
        if got is None:
            print(f"  stopped at the request limit after {n - 1} drugs; run again later", flush=True)
            complete = False
            break
        results, total = got
        have[cid] = {"query": kind if results else None, "total": total,
                     "labels": [keep(r) for r in results]}
        if n % 20 == 0 or n == len(todo):
            out.write_text(json.dumps(have), encoding="utf-8")
            print(f"  openfda {n}/{len(todo)}  requests {budget.used}", flush=True)
    out.write_text(json.dumps(have), encoding="utf-8")
    return have, complete


def snapshot(drugs, excipients, names, rx, labels, retrieved: str) -> dict:
    return {
        "retrieved": retrieved,
        "sources": {"names": PUBCHEM, "ingredient_names": RXNAV, "labels": OPENFDA},
        "drugs": {
            d: {
                "title": names.get(d, {}).get("title", ""),
                "rxnorm": (rx.get(d) or {}).get("name"),
                "query": labels.get(d, {}).get("query"),
                "labels": [{k: lab.get(k) for k in ("set_id", "effective_time", "application_number",
                                                     "route", "ingredients")}
                           for lab in labels.get(d, {}).get("labels", [])],
            } for d in drugs
        },
        "excipients": {e: {"title": names.get(e, {}).get("title", ""),
                           "synonyms": names.get(e, {}).get("synonyms", [])[:SYNONYMS_KEPT]}
                       for e in excipients},
    }


def write_snapshot(snap: dict, path: Path) -> None:
    raw = json.dumps(snap, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw)


def main() -> int:
    args = sys.argv[1:]
    limit = 900
    if "--max-requests" in args:
        i = args.index("--max-requests")
        limit = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        print(__doc__)
        return 2
    data, cache = Path(args[0]), Path(args[1])
    cache.mkdir(parents=True, exist_ok=True)
    drugs, excipients = ids_in(data)
    print(f"{data.name}: {len(drugs)} drug IDs, {len(excipients)} excipient IDs")
    names = pubchem_names(sorted(set(drugs) | set(excipients), key=int), cache / "pubchem.json")
    rx = rxnorm_names(drugs, names, cache / "rxnorm.json")
    print(f"drugs with an RxNorm ingredient name: {sum(v is not None for v in rx.values())}/{len(drugs)}")
    labels, complete = fda_labels(rx, cache / "labels.json", limit)
    print(f"drugs with at least one label: {sum(1 for v in labels.values() if v['labels'])}")
    if not complete:
        return 1
    write_snapshot(snapshot(drugs, excipients, names, rx, labels,
                            datetime.date.today().isoformat()), SNAPSHOT)
    print(f"wrote {SNAPSHOT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
