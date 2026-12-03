"""Resolve selected GRE identities from cached public card catalogs."""

import csv
import gzip
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen

from manabot.infra.files import atomic_output
from managym.arena_card_table import ArenaCard, arena_cards

SCRYFALL_BULK = "https://api.scryfall.com/bulk-data/default-cards"
LANDS_CARDS = "https://data.17landscapes.com/analysis_data/cards/cards.csv"
# Arena uses shared grpIds for these GRE objects, independent of their source.
GRE_OBJECTS = {2: ArenaCard(name="Emblem"), 5: ArenaCard(name="Trigger holder")}


def download(url: str, path: Path, *, accept: str) -> None:
    request = Request(
        url, headers={"User-Agent": "Manabot/0.3 (manabot.gg)", "Accept": accept}
    )
    with urlopen(request, timeout=60) as response, atomic_output(path) as output:
        copyfileobj(response, output, length=1024 * 1024)


def resolve_cards(cache_dir: Path, ids: set[int]) -> dict[int, ArenaCard]:
    if not ids:
        return {}
    lists = cache_dir / "cards"
    bulk = lists / "default-cards.jsonl.gz"
    if not bulk.is_file():
        request = Request(
            SCRYFALL_BULK,
            headers={
                "User-Agent": "Manabot/0.3 (manabot.gg)",
                "Accept": "application/json",
            },
        )
        with urlopen(request, timeout=30) as response:
            uri = json.load(response)["jsonl_download_uri"]
        download(uri, bulk, accept="application/gzip")
    lands = lists / "cards.csv"
    if not lands.is_file():
        download(LANDS_CARDS, lands, accept="text/csv")

    bundled = arena_cards()
    faces = {grp: bundled[grp] for grp in ids & bundled.keys()}
    with lands.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            grp = int(row["id"])
            if grp in ids:
                faces[grp] = ArenaCard(name=row["name"], type_line=row["types"] or None)
    # An Arena-only printing can still use a Scryfall face with the same name.
    # Keep the CSV's Arena name and prefer art from an Arena printing.
    names = {face.name for face in faces.values()}
    alternate: dict[str, tuple[bool, bool, str]] = {}
    with gzip.open(bulk, "rb") as source:
        for line in source:
            card = json.loads(line)
            grp = card.get("arena_id")
            if grp in ids:
                faces[grp] = ArenaCard(
                    name=card["name"],
                    type_line=card.get("type_line"),
                    cost=card.get("mana_cost"),
                    colors=card.get("colors"),
                    keywords=card.get("keywords"),
                    oracle_text=card.get("oracle_text") or "",
                    scryfall_id=card["id"],
                )
            name = card["name"]
            if (
                name in names
                and (images := card.get("image_uris"))
                and images.get("normal")
            ):
                rank = (grp is None, card.get("promo", False), card["id"])
                alternate[name] = min(rank, alternate.get(name, rank))
    for grp, face in faces.items():
        if face.scryfall_id is None and (printing := alternate.get(face.name)):
            faces[grp] = face.model_copy(update={"scryfall_id": printing[2]})
    faces.update(
        {grp: GRE_OBJECTS[grp] for grp in (ids - faces.keys()) & GRE_OBJECTS.keys()}
    )
    if missing := ids - faces.keys():
        raise ValueError(f"card metadata missing for Arena IDs {sorted(missing)}")
    return faces
