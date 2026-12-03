"""Write full-state GRE logs from observed positions without running the engine.

Callers supply their own card identities, visibility and result. Zones hold
visible objects and can count hidden cards. The writer assigns stable GRE
zone IDs from their kind and seat. Seat numbers are one-based.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
import json
from typing import Literal

from pydantic import JsonValue

from managym.card_capture import Zone

type ArenaSeat = Literal[1, 2]
type ArenaResult = Literal["win_loss", "draw"]


class ArenaResultReason(StrEnum):
    GAME = "ResultReason_Game"
    CONCEDE = "ResultReason_Concede"


ARENA_RESULT_REASONS: Mapping[str | None, ArenaResultReason] = {
    "concession": ArenaResultReason.CONCEDE,
    "lethal_damage": ArenaResultReason.GAME,
}


type ArenaPhase = Literal[
    "Phase_Beginning", "Phase_Main1", "Phase_Combat", "Phase_Main2", "Phase_Ending"
]
type ArenaStep = Literal[
    "Step_Untap",
    "Step_Upkeep",
    "Step_Draw",
    "Step_BeginCombat",
    "Step_DeclareAttack",
    "Step_DeclareBlock",
    "Step_CombatDamage",
    "Step_EndCombat",
    "Step_End",
    "Step_Cleanup",
]

ARENA_ZONES: tuple[Zone, ...] = (
    "Hand",
    "Library",
    "Battlefield",
    "Graveyard",
    "Stack",
    "Exile",
    "Command",
)


@dataclass(frozen=True)
class ArenaPlayer:
    seat: ArenaSeat
    name: str | None = None
    deck_cards: tuple[int, ...] = ()
    sideboard_cards: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArenaObject:
    instance_id: int
    grp_id: int
    owner_seat: ArenaSeat
    controller_seat: ArenaSeat | None = None
    tapped: bool | None = None
    overlay_grp_id: int | None = None
    card_types: tuple[str, ...] = ()
    is_token: bool = False
    power: int | None = None
    toughness: int | None = None
    attacking: bool = False


@dataclass(frozen=True)
class ArenaZone:
    kind: Zone
    owner_seat: ArenaSeat
    objects: tuple[ArenaObject, ...]
    object_count: int | None


@dataclass(frozen=True)
class ArenaState:
    turn: int
    zones: tuple[ArenaZone, ...]
    active_seat: ArenaSeat | None = None
    phase: ArenaPhase | None = None
    step: ArenaStep | None = None
    timestamp: datetime | None = None
    life: dict[ArenaSeat, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ArenaGame:
    match_id: str
    players: tuple[ArenaPlayer, ArenaPlayer]
    viewer_seats: tuple[ArenaSeat, ...]
    starting_seat: ArenaSeat
    winner_seat: ArenaSeat | None
    result: ArenaResult
    states: tuple[ArenaState, ...]
    reason: ArenaResultReason = ArenaResultReason.GAME
    game_number: int = 1


def object_row(card: ArenaObject, zone_id: int) -> dict[str, JsonValue]:
    row: dict[str, JsonValue] = {
        "type": "GameObjectType_Token" if card.is_token else "GameObjectType_Card",
        "instanceId": card.instance_id,
        "overlayGrpId": card.grp_id
        if card.overlay_grp_id is None
        else card.overlay_grp_id,
        "ownerSeatId": card.owner_seat,
        "zoneId": zone_id,
    }
    if card.controller_seat is not None:
        row["controllerSeatId"] = card.controller_seat
    if card.tapped is not None:
        row["isTapped"] = card.tapped
    if card.overlay_grp_id is not None:
        row["grpId"] = card.grp_id
    if card.card_types:
        row["cardTypes"] = [f"CardType_{kind}" for kind in card.card_types]
    if card.power is not None:
        row["power"] = card.power
    if card.toughness is not None:
        row["toughness"] = card.toughness
    if card.attacking:
        row["attackState"] = "AttackState_Attacking"
    return row


def state_message(
    state: ArenaState, game: ArenaGame, number: int
) -> dict[str, JsonValue]:
    turn: dict[str, JsonValue] = {"turnNumber": state.turn}
    if state.active_seat is not None:
        turn["activePlayer"] = state.active_seat
    if state.phase is not None:
        turn["phase"] = state.phase
    if state.step is not None:
        turn["step"] = state.step
    objects: list[JsonValue] = []
    zones: list[JsonValue] = []
    for zone in state.zones:
        zone_id = zone.owner_seat * 10 + ARENA_ZONES.index(zone.kind) + 1
        row = {
            "zoneId": zone_id,
            "type": "ZoneType_" + zone.kind,
            "ownerSeatId": zone.owner_seat,
            "objectInstanceIds": [card.instance_id for card in zone.objects],
        }
        if zone.object_count is not None:
            row["objectCount"] = zone.object_count
        zones.append(row)
        objects.extend(object_row(card, zone_id) for card in zone.objects)
    return {
        "type": "GREMessageType_GameStateMessage",
        "systemSeatIds": list(game.viewer_seats),
        "gameStateMessage": {
            "type": "GameStateType_Full",
            "gameStateId": number,
            "gameInfo": {"matchID": game.match_id, "gameNumber": game.game_number},
            "turnInfo": turn,
            "players": [
                {"systemSeatNumber": seat, "lifeTotal": life}
                for seat, life in state.life.items()
            ],
            "gameObjects": objects,
            "zones": zones,
        },
    }


def format_line(
    envelope: Mapping[str, JsonValue],
    *,
    timestamp: datetime | None = None,
    label: str = "",
) -> str:
    """Frame one GRE envelope or labeled business event, without a newline.

    A timezone-aware timestamp is written in UTC. A naive client timestamp
    preserves the supplied wall-clock time.
    """
    prefix = ""
    if timestamp is not None:
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc)
        prefix = timestamp.strftime("%Y-%m-%d %H:%M:%S ")
    event = f"{label} " if label else ""
    return (
        "[UnityCrossThreadLogger]"
        + prefix
        + event
        + json.dumps(dict(envelope), separators=(",", ":"))
    )


def write_log(game: ArenaGame) -> str:
    """Serialize one offline game in file order, with UTC timestamps when known."""
    lines = [
        "# Manabot arena-card-log-v1; synthetic offline projection; never submit to 17Lands"
    ]

    def gre(message: dict[str, JsonValue], timestamp: datetime | None = None) -> None:
        lines.append(
            format_line(
                {"greToClientEvent": {"greToClientMessages": [message]}},
                timestamp=timestamp,
            )
        )

    viewer = next(
        player for player in game.players if player.seat == game.viewer_seats[0]
    )
    names: list[JsonValue] = [
        {"systemSeatId": p.seat, "playerName": p.name, "userId": str(p.seat)}
        for p in game.players
        if p.name is not None
    ]
    if names:
        lines.append(
            format_line(
                {
                    "matchGameRoomStateChangedEvent": {
                        "gameRoomInfo": {
                            "gameRoomConfig": {
                                "matchId": game.match_id,
                                "reservedPlayers": names,
                            }
                        }
                    }
                }
            )
        )
    gre(
        {
            "type": "GREMessageType_ConnectResp",
            "systemSeatIds": list(game.viewer_seats),
            "connectResp": {
                "deckMessage": {
                    "deckCards": list(viewer.deck_cards),
                    "sideboardCards": list(viewer.sideboard_cards),
                }
            },
        }
    )
    for number, state in enumerate(game.states, 1):
        gre(state_message(state, game, number), state.timestamp)
    result = "ResultType_Draw" if game.result == "draw" else "ResultType_WinLoss"
    lines.append(
        format_line(
            {
                "StartingTeamId": game.starting_seat,
                "WinningTeamId": game.winner_seat,
                "WinningType": result,
                "WinningReason": game.reason,
                "GameNumber": game.game_number,
            },
            label="LogBusinessEvents",
        )
    )
    lines.append(
        format_line(
            {
                "matchGameRoomStateChangedEvent": {
                    "gameRoomInfo": {
                        "finalMatchResult": {
                            "resultList": [
                                {
                                    "scope": "MatchScope_Game",
                                    "winningTeamId": game.winner_seat,
                                    "result": result,
                                    "reason": game.reason,
                                }
                            ],
                        }
                    }
                },
            }
        )
    )
    return "\n".join(lines) + "\n"
