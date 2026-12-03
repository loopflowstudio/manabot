"""Bind a broadcast card name to the corpus's stable GRE printing identity."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit

from pydantic import TypeAdapter

from manabot.pro_games.schema import Card, Deck, DeckEntry
from manabot.pro_games.sources import http

CARD_TABLE = TypeAdapter(dict[int, Card])
type CardTable = dict[int, Card]
type DeckNames = tuple[dict[str, int], dict[str, int]]
SCRYFALL = "https://api.scryfall.com/cards/"


def read_cards(path: Path) -> CardTable:
    cards = CARD_TABLE.validate_json(path.read_bytes())
    if 0 in cards:
        raise ValueError("zero is not a corpus card id")
    return cards


def deck_names(url: str, cache: Path) -> DeckNames | None:
    """Read an MTGTop8 export. Other decklist links are references for review."""
    source = urlsplit(url)
    if source.hostname not in {"mtgtop8.com", "www.mtgtop8.com"}:
        return None
    ids = parse_qs(source.query).get("d", ())
    if not ids or not ids[0].isdigit():
        raise ValueError(f"expected a MTGTop8 deck URL with a numeric deck id: {url}")
    exported = http(f"https://www.mtgtop8.com/mtgo?d={ids[0]}", cache).decode()
    main: dict[str, int] = {}
    sideboard: dict[str, int] = {}
    section = main
    for line in exported.splitlines():
        if line.strip() == "Sideboard":
            section = sideboard
        elif line.strip():
            count, name = line.strip().split(" ", 1)
            section[name] = section.get(name, 0) + int(count)
    if not main or any(count < 1 for count in (*main.values(), *sideboard.values())):
        raise ValueError(f"invalid MTGTop8 export: {ids[0]}")
    return main, sideboard


def deck_from_names(names: DeckNames, ids: dict[str, int]) -> Deck:
    main, side = names
    return Deck(
        main=tuple(DeckEntry(card=ids[n], count=c) for n, c in main.items()),
        sideboard=tuple(DeckEntry(card=ids[n], count=c) for n, c in side.items()),
    )


def scryfall_card(name: str, cache: Path) -> tuple[int | None, Card]:
    def fetch(endpoint: str, query: dict[str, str]) -> dict[str, object]:
        url = SCRYFALL + endpoint + "?" + urlencode(query)
        return cast(dict[str, object], json.loads(http(url, cache, interval=0.25)))

    row = fetch("named", {"exact": name})
    canonical_name = str(row["name"])
    # A paper token's other face may match the name. Prefer a standalone token.
    if row.get("layout") == "double_faced_token":
        tokens = fetch("search", {"q": f'!"{name}" t:token', "unique": "prints"})
        row = next(
            (
                card
                for card in cast(list[dict[str, object]], tokens["data"])
                if card["name"] == name
            ),
            row,
        )
        canonical_name = str(row["name"])
    if not row.get("arena_id"):
        try:
            prints = fetch(
                "search", {"q": f'!"{canonical_name}" game:arena', "unique": "prints"}
            )
        except HTTPError as error:
            if error.code != 404:
                raise
        else:
            row = next(
                (
                    card
                    for card in cast(list[dict[str, object]], prints["data"])
                    if card.get("arena_id") and card["name"] == canonical_name
                ),
                row,
            )
    stats = {
        key: int(value)
        for key in ("power", "toughness")
        if isinstance(value := row.get(key), str) and value.lstrip("-").isdigit()
    }
    arena_id = row.get("arena_id")
    if arena_id is not None and (type(arena_id) is not int or arena_id < 1):
        raise ValueError(f"invalid Scryfall Arena id for {canonical_name}: {arena_id}")
    return arena_id, Card.model_validate(
        {
            "name": row["name"],
            "scryfall_id": row["id"],
            "scryfall_uri": row["scryfall_uri"],
            "type_line": row.get("type_line"),
            "cost": row.get("mana_cost") or None,
            **stats,
        }
    )


def resolve_cards(
    names: Iterable[str], table: CardTable, cache: Path
) -> dict[str, int]:
    """Extend the table in place, preserving previously assigned identities."""
    by_name = {
        alias.casefold(): identity
        for identity, card in table.items()
        for alias in (card.name, card.name.split(" // ")[0])
    }
    ids: dict[str, int] = {}
    for name in sorted(set(names), key=str.casefold):
        identity = by_name.get(name.casefold())
        if identity is None:
            arena_id, card = scryfall_card(name, cache)
            identity = by_name.get(card.name.casefold())
            if identity is None:
                identity = arena_id or min(0, min(table, default=0)) - 1
                if identity in table and table[identity].name != card.name:
                    raise ValueError(f"duplicate printing identity {identity}")
                table[identity] = card
                by_name[card.name.casefold()] = identity
            by_name[name.casefold()] = identity
        ids[name] = identity
    return ids
