"""Bounded, viewer-specific Arena log projection from retained native facts.

This is an offline analysis interchange, not an Arena replay or 17Lands server
submission. It carries own deck/hand, publicly visible zone objects, turns and
results. No mulligan prompt exists in these worlds; none is fabricated. The
pinned client consequently reports its unavailable mulligan count (-1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

import managym
from managym.arena_log import (
    ARENA_ZONES,
    ArenaGame,
    ArenaObject,
    ArenaPlayer,
    ArenaResultReason,
    ArenaSeat,
    ArenaState,
    ArenaZone,
    write_log,
)
from managym.card_capture import CapturedCards, CardSnapshot, Seat, Zone
from managym.recording import GameRecord
from managym.replay import walk

SEATS: tuple[ArenaSeat, ArenaSeat] = (1, 2)
PUBLIC_ZONES = {"Battlefield", "Graveyard", "Stack", "Exile", "Command"}


class ArenaPrinting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    """Retained Scryfall printing response supplies the actual Arena ID.

    The native content-bound key is an explicit authored binding to a printing;
    names verify that binding but are never the join key.
    """

    card: str
    scryfall: dict[str, JsonValue]

    @model_validator(mode="after")
    def verified(self) -> ArenaPrinting:
        data = self.scryfall
        if (
            data.get("object") != "card"
            or type(data.get("arena_id")) is not int
            or data["arena_id"] <= 0
            or not isinstance(data.get("name"), str)
            or data.get("uri") != f"https://api.scryfall.com/cards/{data.get('id')}"
            or not data.get("set")
            or not data.get("collector_number")
        ):
            raise ValueError(
                "mapping requires a retained Scryfall Arena printing response"
            )
        return self


class CardMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    printings: tuple[ArenaPrinting, ...]

    @model_validator(mode="after")
    def unique(self) -> CardMapping:
        if len({p.card for p in self.printings}) != len(self.printings):
            raise ValueError("duplicate native card mapping")
        return self


def export_capture(
    captured: CapturedCards,
    viewer: Seat,
    mapping: CardMapping,
    *,
    match_id: str,
    winner: int | None,
    reason: str | None = None,
) -> str:
    """Project verified native facts; retained evaluation consumers share this writer."""
    if viewer not in (0, 1):
        raise ValueError("viewer must be 0 or 1")
    printings = {p.card: p.scryfall for p in mapping.printings}
    content = captured.capture.content_digest

    def arena_id(card: CardSnapshot) -> int:
        key = f"{content}:{card.definition}"
        if key not in printings:
            return 0
        if card.name not in str(printings[key]["name"]).split(" // "):
            raise ValueError(f"verified Arena printing differs: {key} ({card.name})")
        return int(printings[key]["arena_id"])

    if len(captured.capture.moves) + 2 <= 5:
        raise ValueError("game too short for pinned client's retained-history subset")
    initial = captured.capture.initial
    viewer_seat = SEATS[viewer]
    players = tuple(
        ArenaPlayer(
            seat=seat,
            deck_cards=tuple(
                arena_id(c) for c in initial if c.owner == index and c.origin == "deck"
            )
            if seat == viewer_seat
            else (),
            sideboard_cards=tuple(
                arena_id(c)
                for c in initial
                if c.owner == index and c.origin == "outside"
            )
            if seat == viewer_seat
            else (),
        )
        for index, seat in enumerate(SEATS)
    )
    cards = {c.copy_id: c for c in initial}
    instances: dict[tuple[int, int], int] = {}

    def state(turn: int, opening: bool = False) -> ArenaState:
        by_zone: dict[tuple[int, Zone | None], list[CardSnapshot]] = {}
        for card in cards.values():
            by_zone.setdefault((card.owner + 1, card.zone), []).append(card)
        zones: list[ArenaZone] = []
        for seat in SEATS:
            for zone in ARENA_ZONES:
                zone_cards = by_zone.get((seat, zone), [])
                objects: dict[int, ArenaObject] = {}
                if zone in PUBLIC_ZONES or seat == viewer_seat and zone == "Hand":
                    for card in zone_cards:
                        instance = instances.setdefault(
                            (card.copy_id, card.incarnation), len(instances) + 1
                        )
                        objects[card.copy_id] = ArenaObject(
                            instance, arena_id(card), seat
                        )
                order = (
                    captured.capture.opening[viewer]
                    if opening and zone == "Hand" and seat == viewer_seat
                    else objects
                )
                zones.append(
                    ArenaZone(
                        zone, seat, tuple(objects[c] for c in order), len(zone_cards)
                    )
                )
        return ArenaState(
            turn,
            tuple(zones),
            active_seat=1 if opening else None,
            phase="Phase_Beginning" if opening else None,
            step="Step_Upkeep" if opening else None,
        )

    states = [state(1, opening=True)]
    for move in captured.capture.moves:
        cards[move.card.copy_id] = move.card
        states.append(state(move.turn))
    states.append(state(captured.turn))
    return write_log(
        ArenaGame(
            match_id=match_id,
            players=(players[0], players[1]),
            viewer_seats=(viewer_seat,),
            starting_seat=1,
            winner_seat=None if winner is None else SEATS[winner],
            result="draw" if winner is None else "win_loss",
            states=tuple(states),
            reason=(
                ArenaResultReason.CONCEDE
                if reason == "concession"
                else ArenaResultReason.GAME
            ),
        )
    )


def coverage() -> dict[str, int]:
    """Current-world definition coverage, including unmapped faces and tokens."""
    ids = json.loads(Path(__file__).with_name("arena_ids.json").read_text())
    definitions = managym.content_pool("world")["definitions"]
    mapped = sum(
        bool(ids.get(row["scryfall_id"], {}).get("arena_id"))
        for row in definitions
        if row["scryfall_id"]
    )
    return {
        "definitions": len(definitions),
        "mapped": mapped,
        "unmapped": len(definitions) - mapped,
    }


def _world_mapping() -> CardMapping:
    ids = json.loads(Path(__file__).with_name("arena_ids.json").read_text())
    pool = managym.content_pool("world")
    return CardMapping(
        printings=tuple(
            ArenaPrinting(
                card=f"{pool['content_digest']}:{row['card_def_id']}",
                scryfall={
                    "object": "card",
                    "id": row["scryfall_id"],
                    "uri": f"https://api.scryfall.com/cards/{row['scryfall_id']}",
                    **ids[row["scryfall_id"]],
                },
            )
            for row in pool["definitions"]
            if ids.get(row["scryfall_id"], {}).get("arena_id")
        )
    )


def export_log(
    record: GameRecord, viewer: Seat = 0, *, mapping: CardMapping | None = None
) -> str:
    """Export a completed, verified game without a model or training package."""
    replay = walk(record, capture_cards=True)
    for _ in replay:
        pass
    if replay.stop is None or replay.stop.status != "complete":
        raise ValueError(f"export requires a completed verified game: {replay.stop}")
    cards = replay.cards()
    return export_capture(
        cards,
        viewer,
        mapping or _world_mapping(),
        match_id=record.sha256,
        winner=replay.stop.winner,
        reason=record.games[0].end.reason if record.games[0].end else None,
    )
