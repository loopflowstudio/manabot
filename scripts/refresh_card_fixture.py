#!/usr/bin/env python3
"""Refresh the printing-ID Scryfall snapshot for the native world catalog.

Rebuild the extension after catalog changes. By default, fetch printings from
Scryfall; use --bulk with a local Default Cards .jsonl.gz to refresh offline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import managym
from managym.cards.tests.cards.check_scryfall import build_entries, printings

REPO = Path(__file__).resolve().parent.parent
FIXTURE = Path("managym/tests/fixtures/scryfall_cards.json")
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


def snapshot_printing(card: dict) -> dict:
    snapshot = {field: card[field] for field in ("id", "set", "layout")}
    snapshot.update({field: card[field] for field in FACE_FIELDS if field in card})
    snapshot["keywords"] = card["keywords"]
    if "card_faces" in card:
        snapshot["card_faces"] = [
            {field: face[field] for field in FACE_FIELDS if field in face}
            for face in card["card_faces"]
        ]
    return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--bulk", type=Path, help="local Scryfall Default Cards .jsonl.gz"
    )
    args = parser.parse_args(argv)
    entries = build_entries(
        managym.content_pool(managym.WORLD_SETUP)["definitions"],
        json.loads(managym.card_definitions_json()),
    )
    ids = {entry.row["scryfall_id"] for entry in entries}
    try:
        cards = printings(ids, args.bulk)
    except (OSError, ValueError, EOFError, KeyError, TypeError) as error:
        print(f"{args.bulk}: cannot read bulk printings: {error}", file=sys.stderr)
        return 1
    if ids - cards.keys():
        for entry in entries:
            if (printing_id := entry.row["scryfall_id"]) not in cards:
                print(
                    f"{entry.label}: missing Scryfall printing {printing_id}",
                    file=sys.stderr,
                )
        return 1

    snapshot = {id_: snapshot_printing(cards[id_]) for id_ in sorted(ids)}
    (REPO / FIXTURE).write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {FIXTURE} ({len(snapshot)} printings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
