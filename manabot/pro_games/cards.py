"""Bind a broadcast card name to the corpus's stable GRE printing identity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import json
from pathlib import Path
import re
from typing import cast
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit

from pydantic import TypeAdapter

from manabot.pro_games.schema import Card
from manabot.pro_games.sources import http

CARD_TABLE = TypeAdapter(dict[int, Card])
type CardTable = dict[int, Card]
PRINTING = re.compile(r"([a-z0-9]+)/([^/\s]*[0-9][^/\s]*)", re.IGNORECASE)
SCRYFALL = "https://api.scryfall.com/cards/"


def read_cards(path: Path) -> CardTable:
    cards = CARD_TABLE.validate_json(path.read_bytes())
    if 0 in cards:
        raise ValueError("zero is not a corpus card id")
    for identity, card in cards.items():
        if identity > 0 and not (card.scryfall_id or card.arena_source):
            raise ValueError(f"Arena card {identity} has no printing provenance")
    return cards


def printing_key(card: Card) -> str:
    if card.arena_source is not None:
        return card.arena_source.printing
    if card.scryfall_uri is None:
        return card.name
    _, _, card_path = urlsplit(card.scryfall_uri).path.partition("/card/")
    return unquote("/".join(card_path.split("/")[:2])).casefold()


def scryfall_card(reference: str, cache: Path) -> tuple[int | None, Card]:
    def fetch(endpoint: str, query: dict[str, str] | None = None) -> dict[str, object]:
        url = SCRYFALL + endpoint
        if query:
            url += "?" + urlencode(query)
        return cast(dict[str, object], json.loads(http(url, cache, interval=0.25)))

    if printing := PRINTING.fullmatch(reference):
        set_code, number = printing.groups()
        row = fetch(f"{set_code.lower()}/{quote(number, safe='')}")
    else:
        row = fetch("named", {"exact": reference})
        # A paper token's other face may match the name. Prefer a standalone token.
        if row.get("layout") == "double_faced_token":
            tokens = fetch(
                "search", {"q": f'!"{reference}" t:token', "unique": "prints"}
            )
            row = next(
                (
                    card
                    for card in cast(list[dict[str, object]], tokens["data"])
                    if card["name"] == reference
                ),
                row,
            )
        if not row.get("arena_id"):
            name = str(row["name"])
            try:
                prints = fetch(
                    "search", {"q": f'!"{name}" game:arena', "unique": "prints"}
                )
            except HTTPError as error:
                if error.code != 404:
                    raise
            else:
                row = next(
                    (
                        card
                        for card in cast(list[dict[str, object]], prints["data"])
                        if card.get("arena_id") and card["name"] == name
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
        raise ValueError(f"invalid Scryfall Arena id for {reference}: {arena_id}")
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
    references: Iterable[str], table: CardTable, cache: Path | None = None
) -> dict[str, int]:
    """Bind references offline, or extend the table in place when given a cache."""
    indexed: dict[str, set[int]] = defaultdict(set)

    def index(card: Card, identity: int) -> None:
        name = card.name.casefold()
        # MTGTop8 can spell a split card as Commit/Memory.
        faces = name.split(" // ")
        for alias in {name, faces[0], "/".join(faces), printing_key(card).casefold()}:
            if alias:
                indexed[alias].add(identity)

    by_printing = {
        card.scryfall_id: identity
        for identity, card in table.items()
        if card.scryfall_id is not None
    }
    for identity, card in table.items():
        index(card, identity)

    # Admit explicit printings first so bare names see every supplied candidate.
    ordered = sorted(
        set(references),
        key=lambda ref: (PRINTING.fullmatch(ref) is None, ref.casefold(), ref),
    )
    ids: dict[str, int] = {}
    for reference in ordered:
        key = reference.casefold()
        matches = indexed[key]
        if not matches and cache is not None:
            arena_id, card = scryfall_card(reference, cache)
            printing_id = card.scryfall_id
            assert printing_id is not None
            identity = by_printing.get(printing_id)
            if identity is None:
                identity = arena_id or min(0, min(table, default=0)) - 1
                if identity in table:
                    raise ValueError(f"duplicate printing identity {identity}")
                table[identity] = card
                by_printing[printing_id] = identity
                index(card, identity)
        if not matches:
            raise ValueError(f"unknown card reference {reference!r}")
        if len(matches) > 1:
            choices = ", ".join(
                sorted(printing_key(table[identity]) for identity in matches)
            )
            raise ValueError(
                f"ambiguous card reference {reference!r}; use one of {choices}"
            )
        ids[reference] = next(iter(matches))
    return ids
