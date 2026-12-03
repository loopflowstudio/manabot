"""Read complete GRE positions from Arena's Unity log stream.

Each diff replaces the records it names and inherits untouched records from
its predecessor. Read reconstructed positions as snapshots with shared rows.
A full message replaces the position, including on reconnect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

# The client logs a timestamp and event name before a multiline JSON object.
# The offline writer also emits single-line objects without a timestamp.
UNITY_ENTRY = re.compile(
    r"^\[UnityCrossThreadLogger\]([^\n{]*)(?:\n[ \t]*)?(?=\{)", re.M
)
TIMESTAMP = re.compile(
    r"^(\d+/\d+/\d+ \d+:\d+:\d+(?:\.\d+)?(?: [AP]M)?"
    r"|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)"
    r"(?=:| |$)"
)
ROWS = {
    "gameObjects": ("instanceId", "diffDeletedInstanceIds"),
    "zones": ("zoneId", None),
    "players": ("systemSeatNumber", None),
    "teams": ("id", None),
    "persistentAnnotations": ("id", "diffDeletedPersistentAnnotationIds"),
}


@dataclass(frozen=True)
class ArenaLogState:
    timestamp: str | None
    message: dict[str, Any]
    viewer_seats: tuple[int, ...] | None


@dataclass
class ArenaLogGame:
    """One game in file order. Seat IDs are one-based GRE seat numbers."""

    states: list[ArenaLogState] = field(default_factory=list)
    players: tuple[str, str] = ("Seat 1", "Seat 2")
    winner: int | None = None
    complete: bool = False

    @property
    def viewer(self) -> int:
        return next((s.viewer_seats[0] for s in self.states if s.viewer_seats), 1)


def read_arena_games(source: str) -> list[ArenaLogGame]:
    """Read Unity entries in file order, including an interrupted final game."""
    decoder = json.JSONDecoder()
    games: list[ArenaLogGame] = []
    game = ArenaLogGame()
    state: dict[str, Any] = {}
    seats: tuple[int, ...] | None = None
    names: dict[str, tuple[str, str]] = {}
    for header in UNITY_ENTRY.finditer(source):
        try:
            entry, _ = decoder.raw_decode(source, header.end())
        except json.JSONDecodeError:
            continue
        timestamp_match = TIMESTAMP.match(header[1].lstrip())
        timestamp = timestamp_match[1] if timestamp_match else None
        room = entry.get("matchGameRoomStateChangedEvent", {}).get("gameRoomInfo", {})
        config = room.get("gameRoomConfig", {})
        if isinstance(match_id := config.get("matchId"), str):
            by_seat = {
                row.get("systemSeatId"): name
                for row in config.get("reservedPlayers", ())
                if isinstance(name := row.get("playerName"), str) and name
            }
            if by_seat:
                names[match_id] = (by_seat.get(1, "Seat 1"), by_seat.get(2, "Seat 2"))
                if state.get("gameInfo", {}).get("matchID") == match_id:
                    game.players = names[match_id]
        for message in entry.get("greToClientEvent", {}).get("greToClientMessages", ()):
            update = message.get("gameStateMessage")
            if not update:
                continue
            diff = update.get("type") == "GameStateType_Diff"
            info = update.get("gameInfo", {})
            old_info = state.get("gameInfo", {})
            boundary = any(
                key in info and key in old_info and info[key] != old_info[key]
                for key in ("matchID", "gameNumber")
            ) or (game.complete and info.get("stage") == "GameStage_Start")
            if boundary and game.states:
                games.append(game)
                game = ArenaLogGame()
                state = {}
                seats = None
            if diff and (
                not state or update.get("prevGameStateId") != state.get("gameStateId")
            ):
                # A file can start partway through a game or skip a diff during
                # reconnect. Wait for the next full message to recover the board.
                continue
            if "systemSeatIds" in message:
                seats = tuple(
                    seat for seat in (1, 2) if seat in message["systemSeatIds"]
                )
            state = apply_state(state, update) if diff else update
            game.players = names.get(
                state.get("gameInfo", {}).get("matchID"), game.players
            )
            game.states.append(ArenaLogState(timestamp, state, seats))
            for result in info.get("results", ()):
                read_result(game, state, result)
        if game.states and not game.complete:
            for result in room.get("finalMatchResult", {}).get("resultList", ()):
                read_result(game, state, result)
            if "LogBusinessEvents" in header[1] and entry.get("GameNumber") == (
                state.get("gameInfo", {}).get("gameNumber", 1)
            ):
                read_result(
                    game,
                    state,
                    {
                        "scope": "MatchScope_Game",
                        "result": entry.get("WinningType"),
                        "winningTeamId": entry.get("WinningTeamId"),
                    },
                )
    if game.states:
        games.append(game)
    if not games:
        raise ValueError("no MTG Arena game states found")
    return games


def apply_state(previous: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    # Turn messages with a phase describe the whole step, including omitted
    # defaults. Decision-only messages change the current decision player.
    turn = update.get("turnInfo", {})
    state = {
        **previous,
        **update,
        "type": "GameStateType_Full",
        "turnInfo": turn
        if "phase" in turn
        else {**previous.get("turnInfo", {}), **turn},
    }
    for key, (identity, deleted) in ROWS.items():
        # Untouched rows can be shared across reconstructed positions.
        removed = update.get(deleted, ()) if deleted else ()
        if deleted:
            state.pop(deleted, None)
        if key in previous and key not in update and not removed:
            continue
        rows = {row[identity]: row for row in previous.get(key, ())}
        rows.update((row[identity], row) for row in update.get(key, ()))
        for row_id in removed:
            rows.pop(row_id, None)
        state[key] = list(rows.values())
    if "annotations" not in update:
        state.pop("annotations", None)
    state.pop("prevGameStateId", None)
    return state


def read_result(
    game: ArenaLogGame, state: dict[str, Any], result: dict[str, Any]
) -> None:
    if result.get("scope") != "MatchScope_Game" or result.get("result") not in (
        "ResultType_WinLoss",
        "ResultType_Draw",
    ):
        return
    game.complete = True
    team = result.get("winningTeamId")
    if result["result"] == "ResultType_WinLoss" and team in (1, 2):
        seats = next(
            (row["playerIds"] for row in state.get("teams", ()) if row["id"] == team),
            [team],
        )
        game.winner = seats[0] if len(seats) == 1 and seats[0] in (1, 2) else None
