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
(scripts/cards/validate_collation.py). Overrides set `balance_colors`, adjust
individual `card_weights`, or rescale `rarity_weights` before printings merge by
Oracle ID; `source_scales` first multiplies the weights of one source set's
rarity, for a bonus set that shares sheets with the host.
Each source must report the pinned `MTGJSON_VERSION`.
"""

import argparse
from collections import Counter, defaultdict
from functools import reduce
import gzip
import hashlib
import json
from math import gcd, lcm
from pathlib import Path
import subprocess

if __package__:
    from .printing_records import read_printings
else:
    from printing_records import read_printings

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/mtgjson"
OUT = ROOT / "managym/cards/src/collation"
MTGJSON_VERSION = "5.3.0+20261211"
URL = "https://mtgjson.com/api/v5/{}.json.gz"

# set -> (paper booster, Arena booster) names in MTGJSON.
BOOSTERS = {
    "ecl": ("play", "play-arena"),
    "eoe": ("play", "play-arena"),
    "dft": ("play", "play-arena"),
    "fdn": ("play", "play-arena"),
    "fin": ("play", "play-arena"),
    "fra": ("play", "play-arena"),
    "hob": ("play", "play-arena"),
    "msh": ("play", "play-arena"),
    "sos": ("play", "play-arena"),
    "spm": ("play", "arena"),
    "tdm": ("play", "play-arena"),
    "tla": ("play", "play-arena"),
    "tmt": ("play", "play-arena"),
    "vow": ("draft", "arena"),
}

# Arena released Marvel's Spider-Man as Through the Omenpaths: the same Oracle
# cards under other names, so its Arena booster is in that set's MTGJSON file.
ARENA_SET = {"spm": "om1"}

# FIN's main-set mythic upgrade is 1:8.4 on Arena.
# https://magic.wizards.com/en/mtgarena/drop-rates
FIN_RARE_MYTHIC = {"rare": 37, "mythic": 5}
FIN_CID_WEIGHT = {"Cid, Timeless Artificer": "Chocobo Racetrack"}

# (set, "paper"|"arena", sheet) -> {option: value}, each with its evidence.
# MTGJSON flags `balanceColors` only on VOW's commons, but in every Arena
# Premier Draft the unopened packs' commons cover all five colors
# (tests/fixtures/collation/17lands_p1p1_sample.json, 10,000 packs per set).
# Without the flag the five-color share of opened packs was dft 21%, fdn 27%, fin 20%,
# fra 28%, hob 41%, tla 37% against 17Lands 100%, 100%, 99.4%, 100%, 100%.
# `fra` and `hob` have one MTGJSON booster for both products, so it stays one.
OVERRIDES: dict[tuple[str, str, str], dict] = {
    (code, label, "common"): {"balance_colors": True}
    for code, label in [
        ("dft", "arena"),
        ("ecl", "arena"),
        ("eoe", "arena"),
        ("fdn", "arena"),
        ("fin", "arena"),
        ("tla", "arena"),
        ("fra", "paper"),
        ("fra", "arena"),
        ("hob", "paper"),
        ("hob", "arena"),
        # Without it 26% of opened msh packs had all five colors in their
        # commons; all 68,632 unopened MSH packs did.
        ("msh", "arena"),
        ("sos", "arena"),
        ("tdm", "arena"),
    ]
} | {
    # Stellar Sights share the wildcard and foil sheets with EOE. In 10,000
    # EOE Arena packs the 30 rare ones were 0.122 per pack against MTGJSON's
    # 0.110; its mythic ones matched (0.028). 9:8 on their weight closes it.
    ("eoe", "arena", "wildcard"): {"source_scales": {("EOS", "rare"): (9, 8)}},
    ("eoe", "arena", "foilReplacement"): {"source_scales": {("EOS", "rare"): (9, 8)}},
    ("tmt", "arena", "commonNoLegend"): {
        "balance_colors": True,
        # In 10,000 TMT unopened packs Escape Tunnel appeared 964 times, at the
        # 9.2% rate of the other nonbasic lands, not the 13% of a common.
        "card_weights": {"Escape Tunnel": None},
    },
    # Those packs held 0.44 basics and 0.092 of each nonbasic land per pack:
    # six nonbasics (Escape Tunnel included) at the basics' equal weight.
    ("tmt", "arena", "land"): {
        "card_weights": {
            "Escape Tunnel": "Swamp",
            **dict.fromkeys(
                (
                    "Illegitimate Business",
                    "Foot Headquarters",
                    "TCRI Building",
                    "Dimension X",
                    "Mutant Town",
                ),
                "Swamp",
            ),
        },
    },
    # The 17 legendary Turtles were 0.0605 per uncommon, 0.0259 per rare and
    # 0.0129 per mythic against 0.1378 per common, in 10,000 packs.
    ("tmt", "arena", "legendaryTurtle"): {
        "rarity_weights": {"common": 254, "uncommon": 90, "rare": 38, "mythic": 19},
    },
    # What the other sheets leave of the 14 cards (9.47 commons, 3.141
    # uncommons, 0.910 rares, 0.478 mythics per pack) falls to the wildcard.
    # Escape Tunnel, the land sheet's nonbasic land, was 0.0964 per pack there.
    ("tmt", "arena", "foilReplacement"): {"card_weights": {"Escape Tunnel": None}},
    ("tmt", "arena", "wildcard"): {
        "card_weights": {"Escape Tunnel": None},
        "rarity_weights": {"common": 260, "uncommon": 635, "rare": 82, "mythic": 23},
    },
    # Mythics were 0.478 of those packs against rares 0.910 (per-card 0.0355
    # vs 0.0147), so the main R/M slot weighs mythics 35 to rares 65.
    ("tmt", "arena", "rareMythic"): {"rarity_weights": {"rare": 65, "mythic": 35}},
    ("tmt", "paper", "commonNoLegend"): {"balance_colors": True},
    # In 420,711 unopened FIN Premier Draft packs (https://www.17lands.com/public_datasets),
    # 140,538 Through the Ages cards were 72.57% U / 18.28% R / 9.15% M.
    # Stadium appeared 6,014 times, at the same rate as the other uncommons.
    ("fin", "arena", "throughTheAges"): {
        "card_weights": {"Strixhaven Stadium": "Fatal Push"},
        "rarity_weights": {"uncommon": 87, "rare": 22, "mythic": 11},
    },
    # Those 420,711 packs had 62,986 mythics in 528,959 main-set R/M cards.
    # Wildcard and foil replacement jointly fit C/U/RM mixes of 2:7:2 and
    # 561:364:75. The same R/M split applies across all three main-set sheets.
    # Cid appeared 0.0365 times per pack, in line with the other uncommons.
    ("fin", "arena", "rareMythic"): {"rarity_weights": FIN_RARE_MYTHIC},
    ("fin", "arena", "wildcard"): {
        "card_weights": FIN_CID_WEIGHT,
        "rarity_weights": {"common": 42, "uncommon": 147, **FIN_RARE_MYTHIC},
    },
    ("fin", "arena", "foilReplacement"): {
        "card_weights": FIN_CID_WEIGHT,
        "rarity_weights": {
            "common": 7854,
            "uncommon": 5096,
            **{rarity: 25 * weight for rarity, weight in FIN_RARE_MYTHIC.items()},
        },
    },
    ("fin", "arena", "uncommon"): {"card_weights": FIN_CID_WEIGHT},
    # None of the 420,711 packs contained Wastes. The five basics and ten towns
    # fit equal weights (chi-squared 9.06 vs 349.31 with MTGJSON's basic weights).
    ("fin", "arena", "land"): {
        "card_weights": {
            "Wastes": None,
            **dict.fromkeys(
                ("Plains", "Island", "Swamp", "Mountain", "Forest"),
                "Baron, Airship Kingdom",
            ),
        },
    },
    # Paper wildcard: https://magic.wizards.com/en/news/feature/collecting-avatar-the-last-airbender
    # https://github.com/Senryoku/Draftmancer/blob/2c5e5ba865e9d1ef16b2eae78a940f548ad86fa8/src/BoosterFactory.ts#L3910
    # In 24,022 non-TLE Arena packs (https://www.17lands.com/public_datasets),
    # the two slots' joint rarity counts fit the paper wildcard and a different
    # foil replacement mix (chi-squared 0.20 vs 545.5 for MTGJSON's weights).
    ("tla", "arena", "wildcard"): {
        "rarity_weights": {"common": 42, "uncommon": 750, "rare_or_mythic": 208},
    },
    ("tla", "arena", "foilReplacement"): {
        "rarity_weights": {"common": 580, "uncommon": 280, "rare_or_mythic": 140},
    },
    # In 65,865 MSH unopened packs without a Source Material card
    # (https://www.17lands.com/public_datasets), the two slots' joint rarity
    # counts fit these mixes (chi-squared 0.01 on 2 degrees of freedom vs 319
    # for MTGJSON's weights and 26 with the paper wildcard held fixed).
    ("msh", "arena", "wildcard"): {
        "rarity_weights": {"common": 124, "uncommon": 663, "rare_or_mythic": 213},
    },
    ("msh", "arena", "foilReplacement"): {
        "rarity_weights": {"common": 605, "uncommon": 312, "rare_or_mythic": 83},
    },
    # Arena swaps Special Guest Library of Leng (spg 158) for Library of
    # Alexandria (158a), which MTGJSON's Arena sheet omits: in 10,000 SOS packs
    # it appeared 19 times, a tenth of the sheet's 169, and Leng never.
    ("sos", "arena", "specialGuest"): {
        "card_weights": {"Library of Alexandria": "Sylvan Library"},
    },
}

# (set, "paper"|"arena") -> {sheet: (weight of variants drawing it, weight of
# the rest)}. TMT's 20 Source Material cards were 0.035 of cards per pack in
# 10,000 unopened Arena packs, not MTGJSON's 1 in 11.
VARIANT_SHARES: dict[tuple[str, str], dict[str, tuple[int, int]]] = {
    ("tmt", "arena"): {"sourceMaterial": (7, 193)},
}

RARE_MYTHIC = {"rare", "mythic"}
SUPPORTED_RARITIES = {"common", "uncommon"} | RARE_MYTHIC


def fetch(code: str) -> tuple[dict, str]:
    path = CACHE / MTGJSON_VERSION / f"{code.upper()}.json.gz"
    cached = path.exists()
    if cached:
        raw = path.read_bytes()
    else:
        # curl: framework Python lacks a CA bundle (managym/cards/AGENTS.md).
        raw = subprocess.check_output(["curl", "-fsSL", URL.format(code.upper())])
    payload = json.loads(gzip.decompress(raw))
    version = payload["meta"]["version"]
    if version != MTGJSON_VERSION:
        raise SystemExit(
            f"{code.upper()}: MTGJSON snapshot {version} does not match pinned "
            f"{MTGJSON_VERSION} ({path if cached else URL.format(code.upper())}); "
            "use a matching cached snapshot or deliberately bump MTGJSON_VERSION"
        )
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return payload, hashlib.sha256(raw).hexdigest()


def admitted_oracle_ids() -> set[str]:
    return {row.oracle_id for row in read_printings().values()}


def reduce_weights(entries: list[list[int]], column: int) -> list[list[int]]:
    divisor = reduce(gcd, (entry[column] for entry in entries))
    for entry in entries:
        entry[column] //= divisor
    return entries


def arena_names(booster: dict, printings: dict) -> dict[str, str]:
    """Oracle ID to the front-face name printed on the Arena booster's card."""
    names: dict[str, str] = {}
    for sheet in booster["sheets"].values():
        for uuid in sheet["cards"]:
            card = printings[uuid]
            oid = card["identifiers"]["scryfallOracleId"]
            printed = card.get("printedName") or card.get("flavorName") or card["name"]
            name = printed.split(" // ")[0]
            if names.setdefault(oid, name) != name:
                raise ValueError(
                    f"{card['name']}: Arena printings are named both "
                    f"{names[oid]!r} and {name!r}"
                )
    return names


def build_set(code: str) -> dict:
    labels = ("paper", "arena")
    arena_set = ARENA_SET.get(code, code)
    payloads: dict[str, dict] = {}
    files: dict[str, str] = {}
    printings: dict[str, dict] = {}

    def load(set_code: str) -> dict:
        key = set_code.upper()
        if key not in payloads:
            payloads[key], files[key] = fetch(set_code)
            printings.update(
                {card["uuid"]: card for card in payloads[key]["data"]["cards"]}
            )
        return payloads[key]

    boosters_in = {}
    for label, set_code, name in zip(labels, (code, arena_set), BOOSTERS[code]):
        available = load(set_code)["data"]["booster"]
        if absent := sorted({name} - available.keys()):
            raise SystemExit(
                f"{code}: MTGJSON has no {', '.join(absent)} booster (it has "
                f"{', '.join(sorted(available))}). Without an Arena booster, point "
                'both products in BOOSTERS at the paper one, e.g. ("play", "play"), '
                "and record Arena departures in OVERRIDES / VARIANT_SHARES, citing "
                "Draftmancer src/BoosterFactory.ts or the MTG Arena drop rates; check "
                "them against 17Lands with scripts/cards/validate_collation.py."
            )
        booster = available[name]
        for aux in booster["sourceSetCodes"]:
            load(aux)
        boosters_in[label] = booster

    sheet_keys = {
        (code, label, sheet)
        for label, booster in boosters_in.items()
        for sheet in booster["sheets"]
    }
    unmatched = sorted(key for key in OVERRIDES.keys() - sheet_keys if key[0] == code)
    if unmatched:
        raise SystemExit(f"OVERRIDES entries match no sheet: {unmatched}")
    # Booster-scoped rarity: a showcase printing outside the booster can
    # carry another rarity, so weigh only printings a sheet draws.
    rarity_weight: dict[str, Counter] = defaultdict(Counter)
    oracle: dict[str, dict] = {}
    for booster in boosters_in.values():
        for sheet in booster["sheets"].values():
            for uuid, weight in sheet["cards"].items():
                card = printings[uuid]
                oid = card["identifiers"]["scryfallOracleId"]
                rarity_weight[oid][card["rarity"]] += weight
                oracle.setdefault(oid, card)
    # A `card_weights` override may add a card that no MTGJSON sheet draws.
    drawn = {card["name"] for card in oracle.values()}
    added = {
        name
        for (set_code, _, _), options in OVERRIDES.items()
        if set_code == code
        for name, reference in options.get("card_weights", {}).items()
        if reference is not None and name not in drawn
    }
    for card in printings.values():
        if card["name"] in added:
            oid = card["identifiers"]["scryfallOracleId"]
            rarity_weight[oid][card["rarity"]] += 1
            oracle.setdefault(oid, card)
    order = sorted(oracle)
    index = {oid: i for i, oid in enumerate(order)}
    cards = [
        {
            "oracle_id": oid,
            "name": oracle[oid]["name"].split(" // ")[0],
            # A tie goes to the rarity counted first: the paper printing's.
            "rarity": rarity_weight[oid].most_common(1)[0][0],
            "colors": "".join(sorted(oracle[oid].get("colors", []))),
            "is_basic": "Basic" in oracle[oid].get("supertypes", []),
            "is_land": "Land" in oracle[oid]["types"],
        }
        for oid in order
    ]
    if arena_set != code:
        names = arena_names(boosters_in["arena"], printings)
        for card in cards:
            name = names.get(card["oracle_id"], card["name"])
            if name != card["name"]:
                card["arena_name"] = name

    boosters = {}
    for label, name in zip(labels, BOOSTERS[code]):
        boosters[label] = build_booster(
            code, label, boosters_in[label], printings, index
        )
        boosters[label]["mtgjson"] = name
    if signature(boosters["arena"]) == signature(boosters["paper"]):
        boosters["arena"] = "paper"

    meta = payloads[code.upper()]["meta"]
    return {
        "schema_version": 1,
        "set": code,
        **({"arena_set": arena_set} if arena_set != code else {}),
        "source": {
            "mtgjson_version": meta["version"],
            "mtgjson_date": meta["date"],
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


def adjust_card_weights(cards, printings, index, card_weights, key) -> dict[str, int]:
    by_name: dict[str, list[str]] = defaultdict(list)
    for uuid in cards:
        by_name[printings[uuid]["name"]].append(uuid)

    adjusted = cards.copy()
    for name, reference in card_weights.items():
        targets = by_name.get(name, [])
        peers = by_name.get(reference, [])
        if reference is not None and not peers:
            raise ValueError(f"{key}: reference card {reference!r} is not on the sheet")
        if not targets and peers:
            rarity = printings[peers[0]]["rarity"]
            targets = [
                uuid
                for uuid, card in printings.items()
                if card["name"] == name
                and card["rarity"] == rarity
                and card["identifiers"].get("scryfallOracleId") in index
            ][:1]
        if not targets:
            raise ValueError(f"{key}: no matching printing for card {name!r}")
        for uuid in targets:
            adjusted.pop(uuid, None)
        if peers:
            adjusted[targets[0]] = sum(cards[uuid] for uuid in peers)
    return adjusted


def rescale_rarity(cards, printings, rarity_weights, key) -> dict[str, int]:
    combine_rares = "rare_or_mythic" in rarity_weights
    buckets = {}
    totals: Counter = Counter()
    for uuid, weight in cards.items():
        rarity = printings[uuid]["rarity"]
        if rarity not in SUPPORTED_RARITIES:
            raise ValueError(
                f"{key}: printing {uuid} has unsupported rarity {rarity!r}"
            )
        bucket = "rare_or_mythic" if combine_rares and rarity in RARE_MYTHIC else rarity
        buckets[uuid] = bucket
        totals[bucket] += weight
    if rarity_weights.keys() != totals.keys() or any(
        type(weight) is not int or weight <= 0 for weight in rarity_weights.values()
    ):
        raise ValueError(
            f"{key}: expected positive integer weights for {sorted(totals)}"
        )
    scale = lcm(*totals.values())
    factors = {
        bucket: weight * (scale // totals[bucket])
        for bucket, weight in rarity_weights.items()
    }
    return {uuid: weight * factors[buckets[uuid]] for uuid, weight in cards.items()}


def scale_source(cards, printings, source_scales, key) -> dict[str, int]:
    """Multiply the weights of each (source set, rarity) by its fraction."""
    common = lcm(*(den for _, den in source_scales.values()))
    scaled = {}
    matched = set()
    for uuid, weight in cards.items():
        source = (printings[uuid]["setCode"], printings[uuid]["rarity"])
        num, den = source_scales.get(source, (1, 1))
        matched.add(source)
        scaled[uuid] = weight * num * (common // den)
    if unmatched := sorted(source_scales.keys() - matched):
        raise ValueError(f"{key}: source_scales match no printing: {unmatched}")
    return scaled


def build_sheet(
    sheet,
    printings,
    index,
    key,
    *,
    balance_colors=None,
    card_weights=None,
    rarity_weights=None,
    source_scales=None,
) -> dict:
    cards = sheet["cards"]
    if source_scales is not None:
        cards = scale_source(cards, printings, source_scales, key)
    if card_weights is not None:
        cards = adjust_card_weights(cards, printings, index, card_weights, key)
    if rarity_weights is not None:
        cards = rescale_rarity(cards, printings, rarity_weights, key)
    merged: Counter = Counter()
    for uuid, weight in cards.items():
        oid = printings[uuid]["identifiers"]["scryfallOracleId"]
        merged[index[oid]] += weight
    entries = reduce_weights(sorted([i, w] for i, w in merged.items()), 1)
    if sum(w for _, w in entries) >= 2**64:
        raise ValueError(f"{key}: sheet weight exceeds u64")
    if balance_colors is None:
        balance_colors = bool(sheet.get("balanceColors"))
    return {
        "balance_colors": balance_colors,
        "fixed": bool(sheet.get("fixed")),
        "allow_duplicates": bool(sheet.get("allowDuplicates")),
        "cards": entries,
    }


def build_booster(code, label, booster, printings, index) -> dict:
    sheets = {}
    for name, sheet in sorted(booster["sheets"].items()):
        key = (code, label, name)
        sheets[name] = build_sheet(
            sheet, printings, index, key, **OVERRIDES.get(key, {})
        )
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
    for sheet, (with_share, without_share) in VARIANT_SHARES.get(
        (code, label), {}
    ).items():
        with_total = sum(w for d, w in variants.items() if sheet in dict(d))
        without_total = sum(w for d, w in variants.items() if sheet not in dict(d))
        for draws in variants:
            variants[draws] *= (
                with_share * without_total
                if sheet in dict(draws)
                else without_share * with_total
            )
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
    parser.add_argument(
        "--set", type=str.lower, choices=sorted(BOOSTERS), action="append", dest="sets"
    )
    args = parser.parse_args()
    if unmatched := sorted(key for key in OVERRIDES if key[0] not in BOOSTERS):
        raise SystemExit(f"OVERRIDES entries match no set: {unmatched}")
    admitted = admitted_oracle_ids()
    OUT.mkdir(parents=True, exist_ok=True)
    for code in args.sets or sorted(BOOSTERS):
        collation = build_set(code)
        missing = [c for c in collation["cards"] if c["oracle_id"] not in admitted]
        (OUT / f"{code}.json").write_text(
            json.dumps(collation, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        total = len(collation["cards"])
        print(f"{code}: {total - len(missing)}/{total} cards admitted")


if __name__ == "__main__":
    main()
