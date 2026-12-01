"""Count the December 1, 2026 inventory from frozen bulk, cube and catalog exports.

Run with `uv run --no-project python audit.py INPUT_DIR OUTPUT_DIR`.
Input filenames and export provenance are in ../inventory.md.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from managym import ContentPool, PoolDefinition

AS_OF = "2026-12-01"
SURVIVORS = "fdn dft tdm fin eoe spm tla ecl tmt sos msh hob fra trk".split()
ROTATING = set("woe lci mkm otj big blb dsk".split())
CUBES = {"elemental": "elemental", "auto": "crucible", "sealed": "gaelaria"}
NONDECK = {
    "art_series",
    "double_faced_token",
    "emblem",
    "planar",
    "scheme",
    "token",
    "vanguard",
}


class Catalog(TypedDict):
    pool: ContentPool
    sets: dict[str, list[PoolDefinition]]


class Face(TypedDict):
    name: str
    type_line: str
    oracle_text: NotRequired[str]


class BulkCard(Face):
    oracle_id: NotRequired[str]
    layout: str
    keywords: list[str]
    legalities: dict[str, str]
    set: str
    card_faces: NotRequired[list[Face]]


class Printing(TypedDict):
    id: str
    oracle_id: NotRequired[str]
    released_at: str
    set: str
    set_name: str
    games: list[str]


class CubeCard(TypedDict):
    name: str
    type_line: str
    layout: str
    keywords: list[str]
    faces: list[Face]
    stage1_sets: list[str]
    standard: bool
    arena: bool
    definition: str | None


class CubeData(TypedDict):
    oracle: dict[str, CubeCard]
    cubes: dict[str, dict[str, int]]


def oracle_cards(path: Path) -> dict[str, BulkCard]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        cards: Iterator[BulkCard] = map(json.loads, source)
        return {
            card["oracle_id"]: card
            for card in cards
            if card.get("oracle_id") and card["layout"] not in NONDECK
        }


def printings(path: Path) -> Iterator[Printing]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def faces(card: BulkCard) -> list[Face]:
    if "card_faces" in card:
        return card["card_faces"]
    return [card]


def audit(data: Path, output: Path) -> None:
    catalog: Catalog = json.loads((data / "catalog.json").read_bytes())
    deck = {
        row["registry_name"]: row
        for row in catalog["pool"]["definitions"]
        if row["eligibility"] == "eligible"
    }
    oracle = oracle_cards(data / "oracle.jsonl.gz")
    names = {card["name"]: oid for oid, card in oracle.items()}
    face_names: dict[str, set[str]] = defaultdict(set)
    for oracle_id, card in oracle.items():
        for face in faces(card):
            face_names[face["name"]].add(oracle_id)

    paper: dict[str, dict[str, str]] = defaultdict(dict)
    arena: dict[str, tuple[str, str, str]] = {}
    arena_sets: dict[str, tuple[str, str]] = {}
    printing_ids: dict[str, str] = {}
    for row in printings(data / "default.jsonl.gz"):
        oid = row.get("oracle_id")
        if oid is None or oid not in oracle:
            continue
        printing_ids[row["id"]] = oid
        released = row["released_at"]
        if released > AS_OF:
            continue
        code = row["set"]
        games = row["games"]
        if "paper" in games:
            paper[oid][code] = min(paper[oid].get(code, released), released)
        if "arena" in games:
            entry = (released, code, row["set_name"])
            arena[oid] = min(arena.get(oid, entry), entry)
            set_entry = (released, row["set_name"])
            arena_sets[code] = min(arena_sets.get(code, set_entry), set_entry)

    engine: dict[str, str] = {}
    for name, definition in deck.items():
        printing_id = definition["scryfall_id"]
        oid = printing_ids.get(printing_id) if printing_id else None
        if oid is None:
            oid = names.get(name)
        if oid is None and len(face_names.get(name, ())) == 1:
            (oid,) = face_names[name]
        key = definition["key"]
        assert oid is not None and key is not None, name
        assert oid not in engine, (name, engine[oid], key)
        engine[oid] = key
    print("catalog", len(engine))

    nonbasic = {
        oid
        for oid, card in oracle.items()
        if not card["type_line"].startswith("Basic ")
    }
    legal = {
        oid
        for oid in nonbasic & paper.keys()
        if oracle[oid]["legalities"].get("standard") == "legal"
    }
    rotating_pool = {oid for oid in legal if ROTATING & paper[oid].keys()}
    by_sets = {code: {oid for oid in legal if code in paper[oid]} for code in SURVIVORS}
    premier = set().union(*by_sets.values())
    other = legal - rotating_pool - premier
    old_only = rotating_pool - premier
    stage1 = legal - old_only
    arena_paper = arena.keys() & paper.keys() & nonbasic
    print("unknown non-rotating", len(other))
    print(
        "legal",
        len(legal),
        len(legal & engine.keys()),
        "rotate",
        len(old_only),
        "stage1",
        len(stage1),
        len(stage1 & engine.keys()),
    )
    print(
        "arena",
        len(arena_paper),
        "outside standard",
        len(arena_paper - legal),
        "outside stage 1",
        len(arena_paper - stage1),
    )
    for code, identities in by_sets.items():
        installed = {
            row["key"]
            for row in catalog["sets"][code]
            if row["eligibility"] == "eligible"
        }
        print(
            code,
            len(identities),
            len(identities & engine.keys()),
            sum(engine.get(oid) in installed for oid in identities),
        )

    cubes: dict[str, dict[str, int]] = {}
    for code in CUBES:
        counted: Counter[str] = Counter()
        for name in (data / f"{code}.txt").read_text(encoding="utf-8").splitlines():
            oid = names.get(name)
            if oid is None:
                (oid,) = face_names[name]
            counted[oid] += 1
        cubes[code] = dict(counted)
        cube = counted.keys()
        print(
            code,
            sum(counted.values()),
            len(cube),
            len(cube - engine.keys()),
            "Stage 1 closes",
            len((cube & stage1) - engine.keys()),
            "Arena",
            len(cube & arena_paper),
            "neither Standard nor Arena, missing",
            len(cube - legal - arena_paper - engine.keys()),
        )

    cube_union = set().union(*cubes.values())
    buckets: dict[str, Counter[str]] = defaultdict(Counter)
    for oid in arena_paper:
        _, code, _ = arena[oid]
        if oid in engine:
            column = "main"
        elif oid in stage1:
            column = "stage1"
        elif oid in cube_union:
            column = "stage2"
        else:
            column = "stage3"
        buckets[code][column] += 1
    output.mkdir(parents=True, exist_ok=True)
    with (output / "arena.tsv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, dialect="excel-tab", lineterminator="\n")
        for code in sorted(
            buckets, key=lambda code: (arena_sets[code][0], code), reverse=True
        ):
            counts = buckets[code]
            released, name = arena_sets[code]
            writer.writerow(
                [
                    code.upper(),
                    name,
                    released,
                    sum(counts.values()),
                    *(counts[key] for key in ("main", "stage1", "stage2", "stage3")),
                ]
            )
    print("arena buckets", dict(sum(buckets.values(), Counter())), "sets", len(buckets))

    snapshot: CubeData = {
        "oracle": {
            oid: {
                "name": oracle[oid]["name"],
                "type_line": oracle[oid]["type_line"],
                "layout": oracle[oid]["layout"],
                "keywords": oracle[oid]["keywords"],
                "faces": faces(oracle[oid]),
                "stage1_sets": [code for code in SURVIVORS if code in paper[oid]]
                if oid in stage1
                else [],
                "standard": oid in legal,
                "arena": oid in arena_paper,
                "definition": engine.get(oid),
            }
            for oid in sorted(cube_union)
        },
        "cubes": cubes,
    }
    (output / "cube-data.json").write_text(json.dumps(snapshot, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.inputs, args.output)


if __name__ == "__main__":
    main()
