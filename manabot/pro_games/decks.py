"""Registered decklists stored once per source link."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import TypeAdapter

from manabot.pro_games.cards import CardTable, resolve_cards
from manabot.pro_games.schema import Deck, DeckEntry, Player
from manabot.pro_games.sources import http

type DeckLists = dict[str, Deck]
type DeckNames = tuple[dict[str, int], dict[str, int]]
DECK_LISTS = TypeAdapter(DeckLists)


def read_decks(path: Path, cards: CardTable) -> DeckLists:
    decks = DECK_LISTS.validate_json(path.read_bytes())
    for url, deck in decks.items():
        if (
            missing := {entry.card for entry in (*deck.main, *deck.sideboard)}
            - cards.keys()
        ):
            raise ValueError(f"{url}: missing deck card ids: {sorted(missing)}")
    return decks


def deck_for(player: Player, decks: DeckLists) -> Deck | None:
    return decks.get(player.decklist) if player.decklist else None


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


def collect_decks(
    players: Iterable[Player], decks: DeckLists, cards: CardTable, cache: Path
) -> DeckLists:
    """Read registered lists missing from the corpus."""
    result = decks.copy()
    for player in players:
        url = player.decklist
        if url and url not in result and (names := deck_names(url, cache)):
            ids = resolve_cards(set(names[0]) | names[1].keys(), cards, cache)
            result[url] = deck_from_names(names, ids)
    return result
