#!/usr/bin/env python3
"""Refresh the Scryfall conformance fixture for printed faces and meld results.

Usage: uv run scripts/refresh_card_fixture.py

Reads printed names from the native world pool (`managym.content_pool`),
resolves them against Scryfall's Oracle Cards bulk data (one download using
https://scryfall.com/docs/api/bulk-data), and
rewrites managym/tests/fixtures/scryfall_cards.json. The cargo conformance test
(managym/tests/conformance_tests.rs) checks the snapshot for printed card faces
and meld results. Rebuild the extension after card changes so the pool is current.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import re
import sys
import urllib.request

from managym import content_pool

REPO = Path(__file__).resolve().parent.parent
WORLD_POOL = "world"
FIXTURE = REPO / "managym" / "tests" / "fixtures" / "scryfall_cards.json"

USER_AGENT = "manabot-research/0.1 (jackstah@gmail.com)"
BULK_INDEX = "https://api.scryfall.com/bulk-data"

# Fields we snapshot per card. They are compared against registrations by the
# cargo conformance test (managym/tests/conformance_tests.rs).
FIELDS = [
    "name",
    "mana_cost",
    "type_line",
    "power",
    "toughness",
    "keywords",
    "oracle_text",
    "colors",
]


def registered_names() -> list[str]:
    """Printed faces have unique registry names. The pool orders them by name."""
    return [
        row["registry_name"]
        for row in content_pool(WORLD_POOL)["definitions"]
        if not row["fixture"] and row["kind"] in ("card", "back_face", "meld_result")
    ]


def http_get(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
        return data


def face_keywords(card_keywords: list[str], text: str) -> list[str]:
    """The card's keywords that this face prints.

    Scryfall lists keywords on the whole card. An ability such as Photon's
    hexproof belongs only to the face that prints it, in a keyword line: a
    line that is a comma-separated run of keywords. A keyword granted in a
    sentence ("Enchanted creature has flying, lifelink, ...") is not the
    face's own.
    """
    if not card_keywords:
        return []
    any_keyword = "|".join(re.escape(keyword) for keyword in card_keywords)
    return [
        keyword
        for keyword in card_keywords
        if re.search(
            rf"^(?:(?:{any_keyword})\b[^,\n]*, )*{re.escape(keyword)}(?=\b|$)",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
    ]


def oracle_cards() -> dict[str, dict]:
    """Download the Oracle-Cards bulk file and index by exact card name."""
    index = json.loads(http_get(BULK_INDEX))
    entry = next(item for item in index["data"] if item["type"] == "oracle_cards")
    size_mb = entry.get("size", entry.get("compressed_size", 0)) / 1e6
    print(
        f"downloading oracle_cards bulk data ({size_mb:.0f} MB, updated {entry.get('updated_at')})..."
    )
    if "download_uri" in entry:
        cards = json.loads(http_get(entry["download_uri"]))
    else:
        # Scryfall now publishes bulk files as gzipped JSON Lines only.
        data = http_get(entry["jsonl_download_uri"])
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        cards = [json.loads(line) for line in data.splitlines() if line.strip()]
    print(f"bulk data: {len(cards)} oracle cards")
    by_name: dict[str, dict] = {}
    for card in cards:
        if card.get("layout") in (
            "token",
            "double_faced_token",
            "emblem",
            "art_series",
            "front_card",
        ):
            continue
        if card.get("layout") in ("adventure", "prepare"):
            # These layouts register one physical card under its front name.
            # A face's null field (prepare faces print no colors) leaves
            # the card's value in place.
            front = {k: v for k, v in card["card_faces"][0].items() if v is not None}
            by_name.setdefault(front["name"], card | front)
        if card.get("layout") in ("modal_dfc", "transform"):
            for face in card["card_faces"]:
                keywords = face_keywords(
                    card.get("keywords", []), face.get("oracle_text", "")
                )
                by_name.setdefault(face["name"], card | face | {"keywords": keywords})
        by_name.setdefault(card["name"], card)
    return by_name


def main() -> int:
    names = registered_names()
    by_name = oracle_cards()
    print(f"{len(names)} registered printed names")

    cards: dict[str, dict] = {}
    missing: list[str] = []
    for name in names:
        card = by_name.get(name)
        if card is None:
            missing.append(name)
            print(f"  {name}: NOT FOUND on Scryfall")
            continue
        cards[name] = {field: card.get(field) for field in FIELDS}
        if "loyalty" in card:
            cards[name]["loyalty"] = card["loyalty"]

    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(dict(sorted(cards.items())), indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {FIXTURE} ({len(cards)} cards)")
    if missing:
        print("\nNOT on Scryfall (register invented cards as rules fixtures):")
        for name in missing:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
