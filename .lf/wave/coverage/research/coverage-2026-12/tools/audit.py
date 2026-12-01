"""Count the December 1, 2026 inventory from frozen bulk, cube and catalog exports.

Run with `uv run --no-project python audit.py INPUT_DIR OUTPUT_DIR`.
Input filenames and export provenance are in ../inventory.md.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from managym import ContentPool, PoolDefinition

AS_OF = "2026-12-01"
STANDARD_ORDER = "fdn tla fra hob msh sos spm tmt ecl trk eoe dft fin tdm".split()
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


@dataclass
class SetCoverage:
    identities: set[str]
    admitted: int
    indexed: int


@dataclass
class Inventory:
    admitted: set[str]
    standard: set[str]
    survivors: set[str]
    sets: dict[str, SetCoverage]
    arena: set[str]
    cube_data: CubeData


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
    return card.get("card_faces", [card])


def write_arena(
    path: Path,
    arena: dict[str, tuple[str, str]],
    arena_sets: dict[str, tuple[str, str]],
    inventory: Inventory,
) -> None:
    buckets: dict[str, Counter[str]] = defaultdict(Counter)
    for oid in inventory.arena:
        _, code = arena[oid]
        if oid in inventory.admitted:
            column = "main"
        elif oid in inventory.survivors:
            column = "stage1"
        elif oid in inventory.cube_data["oracle"]:
            column = "stage2"
        else:
            column = "stage3"
        buckets[code][column] += 1
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, dialect="excel-tab", lineterminator="\n")
        writer.writerow(
            (
                "set",
                "set_name",
                "first_tagged_release",
                "oracle_ids",
                "main",
                "stage_1_adds",
                "stage_2_adds",
                "stage_3_remaining",
            )
        )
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


def audit(data: Path, output: Path) -> Inventory:
    catalog: Catalog = json.loads((data / "catalog.json").read_bytes())
    oracle = oracle_cards(data / "oracle.jsonl.gz")
    face_names: dict[str, set[str]] = defaultdict(set)
    for oracle_id, card in oracle.items():
        for face in faces(card):
            face_names[face["name"]].add(oracle_id)

    # An exact Oracle name takes precedence over a unique face alias.
    names = {name: next(iter(ids)) for name, ids in face_names.items() if len(ids) == 1}
    names.update((card["name"], oid) for oid, card in oracle.items())

    paper: dict[str, set[str]] = defaultdict(set)
    arena: dict[str, tuple[str, str]] = {}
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
            paper[oid].add(code)
        if "arena" in games:
            entry = (released, code)
            arena[oid] = min(arena.get(oid, entry), entry)
            set_entry = (released, row["set_name"])
            arena_sets[code] = min(arena_sets.get(code, set_entry), set_entry)

    engine: dict[str, str] = {}
    for definition in catalog["pool"]["definitions"]:
        if definition["eligibility"] != "eligible":
            continue
        name = definition["registry_name"]
        printing_id = definition["scryfall_id"]
        oid = printing_ids.get(printing_id) if printing_id else None
        if oid is None:
            oid = names.get(name)
        key = definition["key"]
        assert oid is not None and key is not None, name
        assert oid not in engine, (name, engine[oid], key)
        engine[oid] = key
    admitted = set(engine)
    print("catalog", len(admitted))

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
    rotating_pool = {oid for oid in legal if ROTATING & paper[oid]}
    by_sets = {
        code: {oid for oid in legal if code in paper[oid]} for code in STANDARD_ORDER
    }
    premier = set().union(*by_sets.values())
    other = legal - rotating_pool - premier
    old_only = rotating_pool - premier
    stage1 = legal - old_only
    arena_paper = arena.keys() & paper.keys() & nonbasic
    print("unknown non-rotating", len(other))
    print(
        "legal",
        len(legal),
        len(legal & admitted),
        "rotate",
        len(old_only),
        "stage1",
        len(stage1),
        len(stage1 & admitted),
    )
    print(
        "arena",
        len(arena_paper),
        "outside standard",
        len(arena_paper - legal),
        "outside stage 1",
        len(arena_paper - stage1),
    )
    set_coverage: dict[str, SetCoverage] = {}
    for code, identities in by_sets.items():
        installed = {
            row["key"]
            for row in catalog["sets"][code]
            if row["eligibility"] == "eligible"
        }
        present = identities & admitted
        indexed = sum(engine[oid] in installed for oid in present)
        set_coverage[code] = SetCoverage(identities, len(present), indexed)
        print(code, len(identities), len(present), indexed)

    cubes: dict[str, dict[str, int]] = {}
    for code in CUBES:
        entries = (data / f"{code}.txt").read_text(encoding="utf-8").splitlines()
        counted = Counter(names[name] for name in entries)
        cubes[code] = dict(counted)
        cube = counted.keys()
        print(
            code,
            sum(counted.values()),
            len(cube),
            len(cube - admitted),
            "Stage 1 closes",
            len((cube & stage1) - admitted),
            "Arena",
            len(cube & arena_paper),
            "neither Standard nor Arena, missing",
            len(cube - legal - arena_paper - admitted),
        )

    snapshot: CubeData = {
        "oracle": {
            oid: {
                "name": oracle[oid]["name"],
                "type_line": oracle[oid]["type_line"],
                "layout": oracle[oid]["layout"],
                "keywords": oracle[oid]["keywords"],
                "faces": faces(oracle[oid]),
                "stage1_sets": [code for code in STANDARD_ORDER if code in paper[oid]]
                if oid in stage1
                else [],
                "standard": oid in legal,
                "arena": oid in arena_paper,
                "definition": engine.get(oid),
            }
            for oid in sorted(set().union(*cubes.values()))
        },
        "cubes": cubes,
    }
    inventory = Inventory(admitted, legal, stage1, set_coverage, arena_paper, snapshot)
    output.mkdir(parents=True, exist_ok=True)
    write_arena(output / "arena.tsv", arena, arena_sets, inventory)
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inventory = audit(args.inputs, args.output)
    (args.output / "cube-data.json").write_text(
        json.dumps(inventory.cube_data, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
