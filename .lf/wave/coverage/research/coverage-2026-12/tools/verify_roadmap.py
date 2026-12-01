"""Check the December roadmap against the original exports and committed ledgers.

Run with `uv run --no-project python verify_roadmap.py INPUT_DIR`. See
../inventory.md for the input filenames and hashes. Outputs are temporary.
"""

import argparse
from collections import Counter
import csv
import hashlib
import itertools
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from audit import CUBES, Inventory, audit
from cube_ledgers import ROOT, CubeRow, read_ledger, write_ledgers

WAVE = ROOT.parents[1]
CUBES_DIR = ROOT / "cubes"
INPUT_HASHES = {
    "oracle.jsonl.gz": "48dc6bc64b6cd74f8bf9a9987f9e20cdbf3a463dbc0643dde822f680f60b8abc",
    "default.jsonl.gz": "147eb7bd2b20c6d339a91ffa8bafd3b650cd24d53b001b8afdb564b402a95d84",
    "elemental.txt": "a8db25f10af645ade2daeaaae46ad824b99030e281234ce55cdf5928fe717e99",
    "auto.txt": "1ff63dd89a5ade3ae4b90115765b804f566340c809b2e1abc1497bfed7a059e7",
    "sealed.txt": "c6b082bd32e3adc40405f291b89619e4db066c030597ee26bf87c533fbb38375",
}
# The ledgers are also inputs: these hashes pin the reviewers' original decisions.
LEDGER_HASHES = {
    "elemental": "87db6d2311c6f0b342bbdfbaf637911ced06ab90ea486af9027c172421cc0d00",
    "crucible": "8946a275e8445d6a75a1dbb1642f7ae6e885403510f4b921ac47c00610b29f4d",
    "gaelaria": "2b595514e24bf910900fe4370022e9d050830c27399bbf7d7cea05782a1c9e27",
}


def tier_counts(rows: list[CubeRow]) -> tuple[str, ...]:
    tiers = Counter(row["tier"] for row in rows)
    return (
        str(tiers["composition"]),
        str(tiers["shared-machinery"]),
        str(tiers["single-mechanic"]),
        str(len(rows)),
    )


def verify_cubes(output: Path, inventory: Inventory, roadmap: str) -> None:
    memberships: dict[str, set[str]] = {}
    union: dict[str, CubeRow] = {}
    for source, cube in CUBES.items():
        filename = f"{cube}.jsonl"
        frozen = CUBES_DIR / filename
        original = frozen.read_bytes()
        assert hashlib.sha256(original).hexdigest() == LEDGER_HASHES[cube], filename
        assert (output / filename).read_bytes() == original, filename
        rows = read_ledger(frozen)
        indexed = {row["oracle_id"]: row for row in rows}
        assert len(indexed) == len(rows), cube
        assert {
            oid: row["copies"] for oid, row in indexed.items()
        } == inventory.cube_data["cubes"][source], cube
        memberships[cube] = set(indexed)
        docs = (CUBES_DIR / f"{cube}.md").read_text(encoding="utf-8")
        for oid, row in indexed.items():
            first = union.setdefault(oid, row)
            assert row == {**first, "copies": row["copies"]}, oid
            if row["definition"]:
                continue
            assert row["tier"] in {
                "composition",
                "shared-machinery",
                "single-mechanic",
            }, oid
            assert row["dependencies"] and row["obligation"], oid
            if row["tier"] == "single-mechanic" and row["coverage_owner"] == cube:
                assert f"| {row['name']} |" in docs, oid

        missing = [row for row in rows if not row["definition"]]
        net = [row for row in rows if row["coverage_owner"] == cube]
        totals = (
            sum(row["copies"] for row in rows),
            len(rows),
            len(missing),
            sum(row["coverage_owner"] == "standard" for row in rows),
            len(net),
        )
        label = f"[{cube.title()}](cubes/{cube}.md)"
        assert (
            f"| {label} | " + " | ".join(map(str, totals)) + " |"
            in roadmap.splitlines()
        ), cube
        assert re.findall(
            r"^\| (?:December snapshot|\w+ PRs) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$",
            docs,
            re.M,
        ) == [tier_counts(missing), tier_counts(net)], cube
        actual_batches = Counter(row["primary_batch"] for row in net)
        doc_batches = {
            batch: int(count)
            for batch, count in re.findall(r"^\| `([\w-]+)` \| (\d+) \|", docs, re.M)
        }
        assert actual_batches == doc_batches, (cube, actual_batches, doc_batches)
        print(cube, totals, dict(actual_batches))

    assert [len(a & b) for a, b in itertools.combinations(memberships.values(), 2)] == [
        13,
        52,
        54,
    ]
    assert len(union) == 1049
    missing_union = [row for row in union.values() if not row["definition"]]
    assert len(missing_union) == 834
    assert sum(row["coverage_owner"] == "standard" for row in missing_union) == 131
    assert sum(row["coverage_owner"] != "standard" for row in missing_union) == 703
    assert (
        sum(
            row["arena_paper"] and row["coverage_owner"] != "standard"
            for row in missing_union
        )
        == 576
    )
    assert sum(row["tier"] == "single-mechanic" for row in missing_union) == 21
    print(
        "Cube union, overlaps, Standard routes, one-off list and Arena overlap reconcile."
    )


def verify_standard_and_arena(output: Path, inventory: Inventory, roadmap: str) -> None:
    arena = ROOT / "arena.tsv"
    assert (output / arena.name).read_bytes() == arena.read_bytes(), arena
    with arena.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, dialect="excel-tab"))
    for column, expected in {
        "oracle_ids": 15765,
        "main": 1123,
        "stage_1_adds": 2840,
        "stage_2_adds": 576,
        "stage_3_remaining": 11226,
    }.items():
        assert sum(int(row[column]) for row in rows) == expected, column

    assert len(inventory.admitted) == 1137
    assert len(inventory.standard) == 5454
    assert len(inventory.standard & inventory.admitted) == 983
    assert len(inventory.standard - inventory.survivors) == 1642
    assert len(inventory.survivors) == 3812
    assert len(inventory.survivors & inventory.admitted) == 972
    assert inventory.survivors == set().union(
        *(s.identities for s in inventory.sets.values())
    )
    assert len(inventory.arena) == 15765
    assert len(inventory.arena - inventory.standard) == 10311
    assert len(inventory.arena - inventory.survivors) == 11953

    table = re.findall(r"^\| ([A-Z]{3}) \| (\d+) / (\d+) \| (\d+) \|$", roadmap, re.M)
    assert sorted(code.lower() for code, *_ in table) == sorted(inventory.sets)
    for code, hits, total, missing in table:
        coverage = inventory.sets[code.lower()]
        assert coverage.admitted == coverage.indexed == int(hits), code
        assert (
            len(coverage.identities) == int(total) == coverage.admitted + int(missing)
        ), code
    print("Standard and Arena totals reconcile.")


def verify_links(roadmap: str) -> None:
    paths = [
        *ROOT.rglob("*.md"),
        WAVE / "GOAL.md",
        WAVE / "MEMORY.md",
        *(
            ROOT.parent / "standard-2026-11" / name
            for name in ("README.md", "milestone.md")
        ),
    ]
    for path in paths:
        body = path.read_text(encoding="utf-8")
        if path == WAVE / "MEMORY.md":
            body = body.split("## Standard direction", 1)[0]
        links = re.findall(r"\]\(([^)\n]+)\)|^\[[^\]\n]+\]: (\S+)", body, re.M)
        for inline, reference in links:
            link = inline or reference
            if "://" in link:
                continue
            relative, _, anchor = link.partition("#")
            target = path.parent / relative if relative else path
            assert target.exists(), (path, link)
            if anchor:
                headings = re.findall(
                    r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M
                )
                slugs = {
                    re.sub(r"[^\w -]", "", heading.lower()).strip().replace(" ", "-")
                    for heading in headings
                }
                assert anchor in slugs, (path, link)

    task_ids = re.findall(r"loopflow://manabot/task/MTG-(60[0-8]|59[7-9])", roadmap)
    assert set(map(int, task_ids)) == set(range(597, 609)) - {606}
    excluded = re.compile(r"template clustering|per.card verification level|slow reference", re.I)
    for path in [*ROOT.rglob("*.md"), *CUBES_DIR.glob("*.jsonl"), ROOT / "arena.tsv"]:
        assert not excluded.search(path.read_text(encoding="utf-8")), path
    print("Local links, follow-up Task references and scope exclusions checked.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    inputs = parser.parse_args().inputs
    for name, expected in INPUT_HASHES.items():
        with (inputs / name).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected, name
    roadmap = (ROOT / "roadmap.md").read_text(encoding="utf-8")
    with TemporaryDirectory(prefix="coverage-2026-12-") as directory:
        output = Path(directory)
        inventory = audit(inputs, output)
        write_ledgers(inventory.cube_data, output)
        verify_standard_and_arena(output, inventory, roadmap)
        verify_cubes(output, inventory, roadmap)
    verify_links(roadmap)


if __name__ == "__main__":
    main()
