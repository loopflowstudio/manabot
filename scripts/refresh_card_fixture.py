#!/usr/bin/env python3
"""Refresh the printing-ID Scryfall snapshot for the native world catalog.

Rebuild the extension after catalog changes. By default, fetch printings from
Scryfall; use --bulk with a local Default Cards .jsonl.gz to refresh offline.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import managym
from managym.cards.tests.cards.check_scryfall import SNAPSHOT, printing_rows, printings

if __package__:
    from .cards.printing_records import SET_CODE, write_printing_rows
else:
    from cards.printing_records import SET_CODE, write_printing_rows

REPO = Path(__file__).resolve().parent.parent
FACE_FIELDS = (
    "name",
    "type_line",
    "mana_cost",
    "colors",
    "color_indicator",
    "power",
    "toughness",
    "loyalty",
    "defense",
    "oracle_text",
)


def snapshot_face(face: dict) -> dict:
    return {field: face[field] for field in FACE_FIELDS if field in face}


def snapshot_printing(card: dict) -> dict:
    snapshot = {
        "id": card["id"],
        "set": card["set"],
        "layout": card["layout"],
        **snapshot_face(card),
        "keywords": card["keywords"],
    }
    if "card_faces" in card:
        snapshot["card_faces"] = [snapshot_face(face) for face in card["card_faces"]]
    return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--bulk", type=Path, help="local Scryfall Default Cards .jsonl.gz"
    )
    args = parser.parse_args(argv)
    rows = printing_rows(managym.content_pool(managym.WORLD_SETUP)["definitions"])
    ids = {row["scryfall_id"] for row in rows}
    try:
        cards = printings(ids, args.bulk)
    except (OSError, ValueError, EOFError, KeyError, TypeError) as error:
        print(f"{args.bulk}: cannot read bulk printings: {error}", file=sys.stderr)
        return 1
    missing = sorted(
        (row["key"] or row["registry_name"], row["scryfall_id"])
        for row in rows
        if row["scryfall_id"] not in cards
    )
    if missing:
        for label, printing_id in missing:
            print(f"{label}: missing Scryfall printing {printing_id}", file=sys.stderr)
        return 1

    records: dict[str, dict[str, str]] = defaultdict(dict)
    for printing_id in sorted(ids):
        card = snapshot_printing(cards[printing_id])
        set_code = card["set"]
        if not isinstance(set_code, str) or not SET_CODE.fullmatch(set_code):
            print(f"{printing_id}: invalid Scryfall set {set_code!r}", file=sys.stderr)
            return 1
        records[set_code][printing_id] = json.dumps(
            card, ensure_ascii=False, separators=(",", ":")
        )

    directory = REPO / SNAPSHOT
    directory.mkdir(parents=True, exist_ok=True)
    paths = set()
    for set_code, shard in sorted(records.items()):
        path = directory / f"{set_code}.jsonl"
        paths.add(path)
        write_printing_rows(path, shard, lambda line: json.loads(line)["id"])
    for stale in sorted(set(directory.glob("*.jsonl")) - paths):
        stale.unlink()
    print(f"wrote {SNAPSHOT} ({len(ids)} printings across {len(paths)} sets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
