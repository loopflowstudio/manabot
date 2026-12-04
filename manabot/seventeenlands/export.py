"""Frame public GRE histories as offline Arena logs.

17Lands supplies game messages from both directions, one viewer's deck build,
and a separate game summary. The log keeps the payloads in their original order.
"""

from datetime import datetime
import gzip
import json
from pathlib import Path

from pydantic import JsonValue

from manabot.infra.files import atomic_output
from manabot.seventeenlands.client import DeckBuild, GameSummary, History, JsonObject
from managym.arena_card_table import ArenaCard


def card_ids(deck: DeckBuild, history: History) -> set[int]:
    """Collect visible card faces and deck IDs. Ability IDs use a separate catalog."""
    ids = {card for group in deck.groups for card in group.cards}
    for message in history.events:
        state = message.get("gameStateMessage")
        if not isinstance(state, dict):
            continue
        objects = state.get("gameObjects", [])
        if not isinstance(objects, list):
            raise ValueError("GRE gameObjects must be an array")
        for obj in objects:
            if not isinstance(obj, dict):
                raise ValueError("GRE gameObjects must contain objects")
            if obj.get("type") == "GameObjectType_Ability":
                keys = ("objectSourceGrpId",)
            elif obj.get("type") == "GameObjectType_TriggerHolder":
                # The holder's source can name an ability sharing a card's numeric ID.
                keys = ("grpId", "overlayGrpId")
            else:
                keys = ("grpId", "overlayGrpId", "objectSourceGrpId")
            for key in keys:
                value = obj.get(key)
                if type(value) is int:
                    ids.add(value)
    return {card for card in ids if card > 0}


def arena_log(
    history: History,
    deck: DeckBuild,
    summary: GameSummary,
    *,
    player: str,
    event_time: datetime,
) -> str:
    """Keep each recorded message intact, stripping public-chat content if present."""
    viewer, opponent = history.seat_id, history.opponent_seat_id
    if viewer == opponent or not history.events:
        raise ValueError("17Lands history requires two seats and at least one message")
    lines: list[str] = []

    def emit(blob: JsonObject, when: datetime, label: str = "") -> None:
        prefix = when.strftime("%m/%d/%Y %H:%M:%S")
        lines.append(
            f"[UnityCrossThreadLogger]{prefix} {label}"
            + json.dumps(blob, separators=(",", ":"))
        )

    def gre(message: JsonObject, when: datetime) -> None:
        emit({"greToClientEvent": {"greToClientMessages": [message]}}, when)

    def timestamp(message: JsonObject) -> datetime:
        saved = message.get("_timestamp")
        return datetime.fromisoformat(saved) if isinstance(saved, str) else event_time

    first = timestamp(history.events[0])
    emit(
        {
            "matchGameRoomStateChangedEvent": {
                "gameRoomInfo": {
                    "gameRoomConfig": {
                        "matchId": summary.match_id,
                        "eventId": summary.event_name,
                        "reservedPlayers": [
                            {
                                "systemSeatId": viewer,
                                "playerName": player,
                                "userId": "viewer",
                            },
                            {
                                "systemSeatId": opponent,
                                "playerName": "Opponent",
                                "userId": "opponent",
                            },
                        ],
                    }
                }
            }
        },
        first,
    )
    groups: dict[str, list[JsonValue]] = {
        group.name: list(group.cards) for group in deck.groups
    }
    gre(
        {
            "type": "GREMessageType_ConnectResp",
            "systemSeatIds": [viewer],
            "connectResp": {
                "deckMessage": {
                    "deckCards": groups["Maindeck"],
                    "sideboardCards": groups.get("Sideboard", []),
                }
            },
        },
        first,
    )
    for message in history.events:
        when = timestamp(message)
        kind = message["type"]
        if not isinstance(kind, str):
            raise ValueError("17Lands history message type must be a string")
        if kind in {"GREMessageType_UIMessage", "ClientMessageType_UIMessage"}:
            ui = message.get("uiMessage")
            if isinstance(ui, dict) and "onChat" in ui:
                # The observer's public replay can include the other player's chat.
                message = {**message, "uiMessage": {**ui, "onChat": {}}}
        if kind.startswith("ClientMessageType_"):
            name = (
                "ClientToGREUIMessage"
                if kind == "ClientMessageType_UIMessage"
                else "ClientToGREMessage"
            )
            emit(
                {
                    "clientToMatchServiceMessageType": f"ClientToMatchServiceMessageType_{name}",
                    "payload": message,
                },
                when,
            )
        elif kind.startswith("GREMessageType_"):
            gre(message, when)
        else:
            raise ValueError(f"unrecognized 17Lands history message type {kind!r}")

    last = timestamp(history.events[-1])
    emit(
        {
            "StartingTeamId": viewer if summary.on_play else opponent,
            "WinningTeamId": summary.winner(viewer, opponent),
            "WinningType": summary.win_type,
            "WinningReason": summary.game_end_reason,
            "GameNumber": summary.game_number,
        },
        last,
        "LogBusinessEvents ",
    )
    # The business event records the result and original game number. Close the
    # room with no additional result list so the parser flushes that pending game.
    emit(
        {"matchGameRoomStateChangedEvent": {"gameRoomInfo": {"finalMatchResult": {}}}},
        last,
    )
    return "\n".join(lines) + "\n"


def write_log(path: Path, log: str) -> None:
    with atomic_output(path) as output:
        output.write(gzip.compress(log.encode("utf-8"), mtime=0))


def write_cards(path: Path, cards: dict[int, ArenaCard]) -> None:
    document = {
        str(id_): cards[id_].model_dump(
            mode="json", exclude_none=True, exclude_defaults=True
        )
        for id_ in sorted(cards)
    }
    with atomic_output(path) as output:
        output.write(
            (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode()
        )
