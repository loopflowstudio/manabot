"""A GRE recording reads through Academy without a rules execution path."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import managym
from managym.academy import server
from managym.academy.arena_watch import arena_names, persist_game, project_board
from managym.academy.attempts import AttemptStore
from managym.academy.launch import AcademyLaunchError, read_games
from managym.arena_log_reader import ArenaLogGame, state_messages
from managym.experience_projection import serialize_observation
from managym.export_arena import export_log
from managym.recording import ScalarCapture, read_record

CLIENT_LOG = Path(__file__).parents[1] / "fixtures/arena_logs/client.log"


def test_gre_annotations_belong_to_the_update_that_carried_them() -> None:
    def gre(timestamp: str, state: dict[str, object]) -> str:
        message = {"gameStateMessage": state, "systemSeatIds": [1]}
        event = {"greToClientEvent": {"greToClientMessages": [message]}}
        return f"[UnityCrossThreadLogger]{timestamp} {json.dumps(event)}\n"

    source = gre(
        "2026-12-02T15:00:00.123Z",
        {
            "type": "GameStateType_Full",
            "gameStateId": 1,
            "annotations": [{"id": 25}],
            "persistentAnnotations": [{"id": 17}],
        }
    ) + gre(
        "2026-12-02 15:00:01",
        {
            "type": "GameStateType_Diff",
            "gameStateId": 2,
            "prevGameStateId": 1,
        }
    )
    source += '[UnityCrossThreadLogger]LogBusinessEvents {"GameNumber":1,"WinningTeamId":2,"WinningType":"ResultType_WinLoss"}\n'
    (game,) = state_messages(source)
    first, second = game.states
    assert first.timestamp == "2026-12-02T15:00:00.123Z"
    assert second.timestamp == "2026-12-02 15:00:01"
    assert first.message["annotations"] == [{"id": 25}]
    assert "annotations" not in second.message
    assert second.message["persistentAnnotations"] == [{"id": 17}]
    assert game.complete and game.winner == 2


def test_client_diffs_retain_the_viewer_board() -> None:
    first, second = state_messages(CLIENT_LOG.read_text())
    assert len(first.states) == 313
    assert len(second.states) == 626
    assert (first.viewer, first.winner, second.viewer, second.winner) == (2, 1, 2, 2)
    assert first.states[0].timestamp == "11/7/2026 7:54:54 PM"

    states = {state.message["gameStateId"]: state.message for state in second.states}
    names = arena_names()
    opening = project_board(states[2], second.viewer, names)
    assert opening.agent.library_count == 33
    assert len(opening.agent.hand) == opening.opponent.hand_hidden_count == 7
    assert opening.opponent.hand == []
    assert opening.agent.hand[0].name == "Card #106240"

    stack = project_board(states[42], second.viewer, names)
    assert stack.stack_objects and stack.stack_objects[0].label == "Card #106403"
    assert stack.turn.step == "PRECOMBAT_MAIN_STEP"
    assert not project_board(states[44], second.viewer, names).stack_objects

    combat = project_board(states[210], second.viewer, names)
    assert combat.turn.turn_number == 9
    assert combat.turn.step == "COMBAT_DECLARE_BLOCKERS"
    assert (combat.agent.life, combat.opponent.life) == (17, 18)
    battlefield = {
        card.id: card for card in combat.agent.battlefield + combat.opponent.battlefield
    }
    assert battlefield[258].blocking == 204
    assert battlefield[273].attached_to == 210
    assert battlefield[210].counters == {"Counter #1": 1}
    assert battlefield[204].attacking and not battlefield[204].tapped
    assert battlefield[268].attacking and battlefield[268].tapped

    damage = project_board(states[334], second.viewer, names)
    battlefield = {
        card.id: card for card in damage.agent.battlefield + damage.opponent.battlefield
    }
    assert battlefield[316].is_token
    assert battlefield[296].damage == 2


def test_log_uses_recorded_watch_without_starting_a_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_env(*args: object, **kwargs: object) -> None:
        pytest.fail("Arena Watch must not start an engine game")

    monkeypatch.setattr(managym, "Env", no_env)
    monkeypatch.setattr(server.trace_store, "TRACES_DIR", tmp_path)
    rows = read_games(CLIENT_LOG)
    first = rows[0]
    assert isinstance(first._record, ArenaLogGame)
    store = AttemptStore(tmp_path / "play.sqlite")
    attempt = persist_game(store, first._record, first.digest)
    assert persist_game(store, first._record, first.digest) == attempt
    with TestClient(server.app) as client:
        path = f"/api/traces/{attempt}"
        response = client.get(f"{path}/recording")
        assert response.status_code == 200
        index = response.json()
        assert index["source_kind"] == "mtg_arena_log"
        assert index["opponent"] is None
        assert index["status"] == "completed"
        assert index["started_at"] == "2026-11-07T19:54:54"
        assert index["ended_at"] == "2026-11-07T19:58:14"
        assert index["watch"] and not index["can_study"] and not index["can_produce"]
        assert index["winner"] == 0 and index["starting_human_seat"] == 1
        keys = [position["key"] for position in index["positions"]]
        assert keys == ["start", *(f"after:{i}" for i in range(index["total"] - 1))]
        assert not any(position["can_reveal"] for position in index["positions"])
        start = client.get(f"{path}/positions/start").json()
        assert start["cursor"] == 0 and not start["history"]
        final = client.get(f"{path}/positions/{keys[-1]}").json()
        assert final["decision"] is None and final["outputs"] is None
        assert final["viewer"] == 1 and final["observation"]["game_over"]
        assert final["observation"]["opponent"]["hand"] == []
        assert final["cursor"] > 0
        assert any(
            event["kind"]["kind"] == "turn_started" for event in final["history"]
        )
        assert client.get(f"{path}/numbers").json() == {"numbers": None}


def test_interrupted_gzip_and_empty_are_distinct(tmp_path: Path) -> None:
    lines = CLIENT_LOG.read_text().splitlines(keepends=True)
    path = tmp_path / "interrupted.log.gz"
    path.write_bytes(gzip.compress("".join(lines[:10]).encode()))
    (row,) = read_games(path)
    assert isinstance(row._record, ArenaLogGame)
    assert row.ended == "interrupted" and row._record.winner is None
    store = AttemptStore(tmp_path / "play.sqlite")
    attempt = persist_game(store, row._record, row.digest)
    trace = store.load(attempt)
    assert trace and trace["end_reason"] == "record_interrupted"
    assert trace["final_observation"]["game_over"] is False

    empty = tmp_path / "empty.log"
    empty.write_text("[UnityCrossThreadLogger] unrelated event\n{}\n")
    with pytest.raises(AcademyLaunchError, match="no MTG Arena game states found"):
        read_games(empty)


def test_exporter_round_trips_visible_zone_counts(tmp_path: Path) -> None:
    env = managym.Env(seed=7)
    path = tmp_path / "game.jsonl"
    capture = ScalarCapture(seed=7, games_path=path)
    obs, _ = capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    native = serialize_observation(obs)
    while not env.is_game_over():
        capture.step(env, 0)
    capture.close()

    (game,) = state_messages(export_log(read_record(path)))
    assert game.complete and game.viewer == 1
    opening = project_board(game.states[0].message, game.viewer, arena_names())
    assert opening.agent.library_count == native["agent"]["library_count"]
    assert len(opening.agent.hand) == len(native["agent"]["hand"])
    assert (
        opening.opponent.hand_hidden_count == native["opponent"]["zone_counts"]["HAND"]
    )
    # The exporter records the opening deal at turn 1 upkeep. The native
    # observation captured above is still at its opening mulligan decision.
    assert opening.turn.turn_number == 1
    assert (opening.turn.phase, opening.turn.step) == (
        "BEGINNING",
        "BEGINNING_UPKEEP",
    )
