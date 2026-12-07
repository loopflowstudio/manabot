#!/usr/bin/env python3
"""Rebuild managym/cards/src/collation/<set>.json from a pinned MTGJSON v5 snapshot.

A collation is one set's Play Booster table: the cards its packs can hold and
the weighted sheets and pack layouts that draw them. Printings collapse to
oracle ids, foil flags are dropped, and weights are GCD-reduced. Each file
holds two boosters: `paper` and `arena` (the string "paper" when identical).

    uv run python scripts/cards/refresh_collation.py            # all sets
    uv run python scripts/cards/refresh_collation.py --set fin  # one set

MTGJSON is data to check, not authority: a departure from it goes in
`OVERRIDES` with the 17Lands metric that motivated it
(scripts/cards/validate_collation.py).
"""

import argparse
from collections import Counter, defaultdict
from functools import reduce
import gzip
import hashlib
import json
from math import gcd
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/mtgjson"
OUT = ROOT / "managym/cards/src/collation"
ORACLE_IDS = ROOT / "managym/cards/src/oracle_ids.tsv"
MTGJSON_VERSION = "5.3.0+20261205"
MTGJSON_DATE = "2026-12-05"
URL = "https://mtgjson.com/api/v5/{}.json.gz"

# set -> (paper booster, Arena booster) names in MTGJSON.
BOOSTERS = {
    "fdn": ("play", "play-arena"),
    "fin": ("play", "play-arena"),
    "fra": ("play", "play-arena"),
    "hob": ("play", "play-arena"),
    "tla": ("play", "play-arena"),
    "vow": ("draft", "arena"),
}

# (set, "paper"|"arena", sheet) -> {flag: value}, each with its evidence.
# MTGJSON flags `balanceColors` only on VOW's commons, but in every Arena
# Premier Draft the unopened packs' commons cover all five colors
# (tests/fixtures/collation/17lands_p1p1_sample.json, 10,000 packs per set).
# Without the flag the five-color share of opened packs was fdn 27%, fin 20%,
# fra 28%, hob 41%, tla 37% against 17Lands 100%, 100%, 99.4%, 100%, 100%.
# `fra` and `hob` have one MTGJSON booster for both products, so it stays one.
OVERRIDES: dict[tuple[str, str, str], dict] = {
    (code, label, "common"): {"balance_colors": True}
    for code, label in [
        ("fdn", "arena"),
        ("fin", "arena"),
        ("tla", "arena"),
        ("fra", "paper"),
        ("fra", "arena"),
        ("hob", "paper"),
        ("hob", "arena"),
    ]
}
USED_OVERRIDES: set[tuple[str, str, str]] = set()


def fetch(code: str) -> tuple[dict, str]:
    path = CACHE / MTGJSON_VERSION / f"{code.upper()}.json.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # curl: framework Python lacks a CA bundle (managym/cards/AGENTS.md).
        subprocess.run(
            ["curl", "-sfL", "-o", str(path), URL.format(code.upper())], check=True
        )
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw))["data"], hashlib.sha256(raw).hexdigest()


def admitted_oracle_ids() -> set[str]:
    rows = ORACLE_IDS.read_text(encoding="utf-8").splitlines()
    return {row.split("\t")[1] for row in rows if not row.startswith("#")}


def reduce_weights(entries: list[list[int]], column: int) -> list[list[int]]:
    divisor = reduce(gcd, (entry[column] for entry in entries))
    for entry in entries:
        entry[column] //= divisor
    return entries


def build_set(code: str, admitted: set[str]) -> dict:
    data, digest = fetch(code)
    files = {code.upper(): digest}
    printings = {card["uuid"]: card for card in data["cards"]}
    for aux in data["booster"][BOOSTERS[code][0]]["sourceSetCodes"]:
        if aux.upper() == code.upper():
            continue
        aux_data, aux_digest = fetch(aux)
        files[aux.upper()] = aux_digest
        printings.update({card["uuid"]: card for card in aux_data["cards"]})

    by_name = {name: data["booster"][name] for name in BOOSTERS[code]}
    # Booster-scoped rarity: a showcase printing outside the booster can
    # carry another rarity, so weigh only printings a sheet draws.
    rarity_weight: dict[str, Counter] = defaultdict(Counter)
    oracle: dict[str, dict] = {}
    for booster in by_name.values():
        for sheet in booster["sheets"].values():
            for uuid, weight in sheet["cards"].items():
                card = printings[uuid]
                oid = card["identifiers"]["scryfallOracleId"]
                rarity_weight[oid][card["rarity"]] += weight
                oracle.setdefault(oid, card)
    order = sorted(oracle)
    index = {oid: i for i, oid in enumerate(order)}
    cards = [
        {
            "oracle_id": oid,
            "name": oracle[oid]["name"].split(" // ")[0],
            "rarity": rarity_weight[oid].most_common(1)[0][0],
            "colors": "".join(sorted(oracle[oid].get("colors", []))),
            "is_basic": "Basic" in oracle[oid].get("supertypes", []),
            "is_land": "Land" in oracle[oid]["types"],
        }
        for oid in order
    ]

    boosters = {}
    for label, name in zip(("paper", "arena"), BOOSTERS[code]):
        boosters[label] = build_booster(code, label, by_name[name], printings, index)
    if signature(boosters["arena"]) == signature(boosters["paper"]):
        boosters["arena"] = "paper"
    for label, booster in boosters.items():
        if isinstance(booster, str):
            continue
        booster["mtgjson"] = BOOSTERS[code][label == "arena"]

    return {
        "schema_version": 1,
        "set": code,
        "source": {
            "mtgjson_version": MTGJSON_VERSION,
            "mtgjson_date": MTGJSON_DATE,
            "files": dict(sorted(files.items())),
        },
        "cards": cards,
        "boosters": boosters,
    }


def signature(booster: dict) -> str:
    """The booster with sheet names replaced by their contents."""
    sheets = booster["sheets"]
    return json.dumps(
        [
            [variant["weight"], [[sheets[name], n] for name, n in variant["draws"]]]
            for variant in booster["variants"]
        ],
        sort_keys=True,
    )


def build_booster(code, label, booster, printings, index) -> dict:
    sheets = {}
    for name, sheet in sorted(booster["sheets"].items()):
        merged: Counter = Counter()
        for uuid, weight in sheet["cards"].items():
            oid = printings[uuid]["identifiers"]["scryfallOracleId"]
            merged[index[oid]] += weight
        entries = reduce_weights(sorted([i, w] for i, w in merged.items()), 1)
        sheets[name] = {
            "balance_colors": bool(sheet.get("balanceColors")),
            "fixed": bool(sheet.get("fixed")),
            "allow_duplicates": bool(sheet.get("allowDuplicates")),
            "cards": entries,
        }
        if (code, label, name) in OVERRIDES:
            USED_OVERRIDES.add((code, label, name))
            sheets[name].update(OVERRIDES[(code, label, name)])
    # Identical sheets (foil land vs land) share one table; each draw stays
    # independent, so variants list draws rather than merging counts.
    canonical: dict[str, str] = {}
    seen: dict[str, str] = {}
    for name, sheet in sheets.items():
        canonical[name] = seen.setdefault(json.dumps(sheet, sort_keys=True), name)
    sheets = {name: sheet for name, sheet in sheets.items() if canonical[name] == name}
    variants: Counter = Counter()
    for variant in booster["boosters"]:
        draws = tuple(
            sorted(
                (canonical[name], count) for name, count in variant["contents"].items()
            )
        )
        variants[draws] += variant["weight"]
    rows = reduce_weights(
        [[weight, draws] for draws, weight in sorted(variants.items())], 0
    )
    return {
        "variants": [
            {"weight": weight, "draws": [list(draw) for draw in draws]}
            for weight, draws in rows
        ],
        "sheets": sheets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", action="append", dest="sets")
    args = parser.parse_args()
    admitted = admitted_oracle_ids()
    OUT.mkdir(parents=True, exist_ok=True)
    for code in args.sets or sorted(BOOSTERS):
        collation = build_set(code, admitted)
        missing = [c for c in collation["cards"] if c["oracle_id"] not in admitted]
        (OUT / f"{code}.json").write_text(
            json.dumps(collation, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        total = len(collation["cards"])
        print(f"{code}: {total - len(missing)}/{total} cards admitted")
        unmatched = sorted(
            key for key in OVERRIDES if key[0] == code and key not in USED_OVERRIDES
        )
        if unmatched:
            raise SystemExit(f"OVERRIDES entries match no sheet: {unmatched}")


if __name__ == "__main__":
    main()
