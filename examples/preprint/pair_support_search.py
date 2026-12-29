#!/usr/bin/env python3
"""
Search Europe PMC and OpenAlex for published studies of each predicted pair.

    python examples/preprint/pair_support_search.py OUT_DIR

Writes one JSON file of hits per drug. The hits were read to fill
pair_support.csv; this script only collects them. Results change as the two
databases grow, so a later run can return more than the run of 29 December
2026 did. OpenAlex meters requests without a key; set OPENALEX_API_KEY to use
your own. A failed request stops the run, so a count of zero is a real zero.

Six queries per drug:
  pair      Europe PMC, title or abstract: drug, excipient and a reaction word
  wide      Europe PMC, title or abstract: drug and excipient
  title     Europe PMC, full text: drug in the title, excipient anywhere, and a
            compatibility word in the title or "excipient" in the abstract
  reaction  Europe PMC, full text: drug in the title, excipient and a reaction
            word anywhere
  both      OpenAlex, title or abstract: drug and excipient
  study     OpenAlex, title or abstract: drug, a compatibility word and "excipient"
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OPENALEX = "https://api.openalex.org/works"
HEADERS = {"User-Agent": "openmix-pair-support/1.0"}

DRUG_NAMES = {
    "Dexamphetamine": ["dexamphetamine", "dextroamphetamine", "amphetamine", "dexamfetamine"],
    "Acyclovir": ["acyclovir", "aciclovir"],
    "Glyburide": ["glyburide", "glibenclamide"],
    "Furosemide": ["furosemide", "frusemide"],
    "Mycophenolate": ["mycophenolate", "mycophenolic acid"],
}
EXCIPIENT_TERMS = {
    "Lactose Monohydrate": ["lactose"],
    "Magnesium Stearate": ["magnesium stearate"],
    "Calcium Carbonate": ["calcium carbonate"],
    "Povidone": ["povidone", "polyvinylpyrrolidone"],
    "Crospovidone": ["crospovidone"],
    "Polysorbate 80": ["polysorbate"],
}
REACTION_TERMS = {
    "Lactose Monohydrate": ["Maillard", "adduct", "Amadori", "browning", "incompatib*", "compatib*"],
    "Magnesium Stearate": ["hydrolysis", "hydrolytic", "degradation", "incompatib*", "compatib*"],
    "Calcium Carbonate": ["hydrolysis", "hydrolytic", "degradation", "incompatib*", "compatib*"],
    "Povidone": ["oxidation", "oxidative", "peroxide", "degradation", "incompatib*", "compatib*"],
    "Crospovidone": ["oxidation", "oxidative", "peroxide", "degradation", "incompatib*", "compatib*"],
    "Polysorbate 80": ["oxidation", "oxidative", "peroxide", "degradation", "incompatib*", "compatib*"],
}


def quoted(term: str) -> str:
    return term if term.endswith("*") else f'"{term}"'


def in_title_or_abstract(terms: list[str]) -> str:
    return "(" + " OR ".join(f"TITLE:{quoted(t)} OR ABSTRACT:{quoted(t)}" for t in terms) + ")"


def anywhere(terms: list[str]) -> str:
    return "(" + " OR ".join(quoted(t) for t in terms) + ")"


def get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except OSError as error:
            failure = error
            time.sleep(3 * (attempt + 1))
    sys.exit(f"Request failed after three attempts ({failure}): {url.split('?')[0]}")


def europe_pmc(query: str) -> dict:
    params = {"query": query, "format": "json", "pageSize": 40, "resultType": "core"}
    data = get_json(EUROPE_PMC + "?" + urllib.parse.urlencode(params))
    hits = [
        {
            "pmid": h.get("pmid"),
            "doi": h.get("doi"),
            "title": h.get("title"),
            "year": h.get("pubYear"),
            "journal": (h.get("journalInfo") or {}).get("journal", {}).get("title"),
            "abstract": h.get("abstractText"),
        }
        for h in data.get("resultList", {}).get("result", [])
    ]
    return {"query": query, "count": data.get("hitCount", 0), "hits": hits}


def openalex(query: str) -> dict:
    params = {
        "filter": f"title_and_abstract.search:{query}",
        "per-page": 100,
        "select": "doi,title,publication_year,primary_location,abstract_inverted_index,ids",
    }
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    data = get_json(OPENALEX + "?" + urllib.parse.urlencode(params))
    hits = []
    for work in data.get("results", []):
        index = work.get("abstract_inverted_index") or {}
        words = sorted((position, word) for word, positions in index.items() for position in positions)
        hits.append(
            {
                "pmid": (work.get("ids") or {}).get("pmid"),
                "doi": work.get("doi"),
                "title": work.get("title"),
                "year": work.get("publication_year"),
                "journal": ((work.get("primary_location") or {}).get("source") or {}).get("display_name"),
                "abstract": " ".join(word for _, word in words),
            }
        )
    return {"query": query, "count": data.get("meta", {}).get("count", 0), "hits": hits}


def queries(drug: str, excipients: list[str]) -> dict[str, dict]:
    names = DRUG_NAMES.get(drug, [drug.lower()])
    excipient_terms = sorted({t for e in excipients for t in EXCIPIENT_TERMS[e]})
    reaction_terms = sorted({t for e in excipients for t in REACTION_TERMS[e]})
    in_title = "(" + " OR ".join(f'TITLE:"{n}"' for n in names) + ")"
    drug_any = "(" + " OR ".join(f'"{n}"' for n in names) + ")"
    return {
        "pair": europe_pmc(
            f"{in_title_or_abstract(names)} AND {in_title_or_abstract(excipient_terms)} "
            f"AND {in_title_or_abstract(reaction_terms)}"
        ),
        "wide": europe_pmc(f"{in_title_or_abstract(names)} AND {in_title_or_abstract(excipient_terms)}"),
        "title": europe_pmc(
            f"{in_title} AND {anywhere(excipient_terms)} "
            "AND (TITLE:compatib* OR TITLE:incompatib* OR TITLE:excipient* OR ABSTRACT:excipient*)"
        ),
        "reaction": europe_pmc(f"{in_title} AND {anywhere(excipient_terms)} AND {anywhere(reaction_terms)}"),
        "both": openalex(f"{drug_any} AND {anywhere(excipient_terms)}"),
        "study": openalex(
            f'{drug_any} AND ("compatibility" OR "incompatibility" OR "Maillard" OR "drug-excipient") '
            'AND ("excipient" OR "excipients")'
        ),
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    predictions = json.loads((HERE / "predictions.json").read_text(encoding="utf-8"))
    excipients = defaultdict(set)
    for p in predictions:
        excipients[p["drug"]].add(p["excipient"])
    for drug in sorted(excipients):
        results = queries(drug, sorted(excipients[drug]))
        (out / f"{drug}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"{drug:18s}" + "".join(f"{name} {r['count']:<5d}" for name, r in results.items()), flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
