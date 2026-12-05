from copy import deepcopy
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from managym.academy import server, trace as trace_store
from managym.academy.recording import Recording
from managym.academy.server import app

FIXTURE = json.loads(
    (Path(__file__).parents[2] / "protocol/fixtures/bolt-target.json").read_text(
        encoding="utf-8"
    )
)


def _row(ordinal: int, viewer: int, revision: int) -> dict:
    frame = deepcopy(FIXTURE["recovery"]["frame"])
    frame["revision"] = revision
    frame["prompt"]["id"] = 100 + ordinal
    frame["prompt"]["actor"] = viewer
    if viewer == 1:
        frame["projection"]["agent"], frame["projection"]["opponent"] = (
            frame["projection"]["opponent"],
            frame["projection"]["agent"],
        )
        frame["projection"]["agent"]["player_index"] = 1
        frame["projection"]["opponent"]["player_index"] = 0
    for offer in frame["offers"]:
        offer["actor"] = viewer
    for zone in ("hand", "inspected", "sideboard"):
        frame["projection"]["opponent"][zone] = []
    offer = frame["offers"][0]
    command = {
        "command_id": f"command-{ordinal}",
        "match_id": frame["match_id"],
        "expected_revision": revision,
        "prompt_id": 100 + ordinal,
        "offer_id": offer["id"],
        "answers": [],
    }
    return {
        "source": "client" if viewer == 0 else "policy",
        "revision": revision,
        "frame": frame,
        "command": command,
    }


def _terminal_recording() -> dict[str, object]:
    """Two choices with distinct viewer sequence coordinates and a last hit."""
    rows = [_row(0, 0, 2), _row(1, 1, 3)]
    turn = {
        "seq": 0,
        "from_revision": 1,
        "to_revision": 2,
        "caused_by": None,
        "group": 0,
        "importance": "ambient",
        "suggested_ms": 100,
        "sound": None,
        "kind": {"kind": "turn_started", "player": 0, "turn_number": 1},
    }
    damage = {
        **turn,
        "seq": 1,
        "from_revision": 3,
        "to_revision": 4,
        "kind": {
            "kind": "damage",
            "source": None,
            "target": {"kind": "player", "id": 0},
            "amount": 20,
        },
    }
    other = {**turn, "seq": 1, "from_revision": 2, "to_revision": 3}
    tracks = {"0": [turn, damage], "1": [turn, other, {**damage, "seq": 2}]}
    identity = {
        key: rows[0]["frame"][key]
        for key in ("match_id", "content_hash", "asset_manifest_hash")
    }
    final = deepcopy(rows[0]["frame"]["projection"])
    final["game_over"] = True
    final["agent"]["life"] = 0
    return {
        "config": {"watch_players": ["random", "random"]},
        "frame_identity": identity,
        "presentation_tracks": tracks,
        "events": [
            {
                "actor": "hero" if i == 0 else "villain",
                "observation": row["frame"]["projection"],
                "revision": row["revision"],
                "decision": {
                    "source": row["source"],
                    "presentation_cursor": i + 1,
                    "command": row["command"],
                    "frame": {
                        key: value
                        for key, value in row["frame"].items()
                        if key not in identity and key not in {"projection", "revision"}
                    },
                },
                "bot_decision": None,
            }
            for i, row in enumerate(rows)
        ],
        "final_observation": final,
        "end_reason": "game_over",
        "winner": 1,
    }


def test_recording_last_choice_consequences_and_result_are_reachable() -> None:
    recording = Recording("terminal", _terminal_recording())
    assert [position.kind for position in recording.positions] == [
        "choice",
        "consequences",
        "choice",
        "consequences",
        "state",
    ]
    choice = recording.read(recording.positions[2].key)
    assert choice["viewer"] == 1
    assert not choice["observation"]["game_over"]
    assert [event["seq"] for event in choice["history"]] == [0, 1]
    assert all(event["kind"]["kind"] != "damage" for event in choice["history"])
    after = recording.read(recording.positions[3].key)
    assert after["viewer"] == 0
    assert after["observation"]["game_over"]
    assert after["observation"]["agent"]["life"] == 0
    assert after["history"][-1]["kind"]["amount"] == 20
    assert after["transition_start"] == 1
    assert recording.read("latest")["observation"] == after["observation"]
    assert choice["decision"]["revision"] == 3  # Not the ordinal (1).


def test_recording_legacy_empty_and_no_event_transitions() -> None:
    payload = _terminal_recording()
    payload.pop("presentation_tracks")
    for event in payload["events"]:
        event.pop("decision")
    recording = Recording("legacy", payload)
    assert recording.read("legacy-choice:0")["decision"] is None
    assert not recording.read("after:0")["observation"]["game_over"]
    assert recording.read("after:1")["observation"]["game_over"]
    assert recording.read("after:0")["history"] == []
    payload["events"] = []
    payload["end_reason"] = "server_restart"
    empty = Recording("empty", payload)
    assert len(empty.positions) == 1
    assert empty.read("latest")["history"] == []
    assert empty.read("latest")["decision"] is None


def test_recording_rejects_a_malformed_command_zone() -> None:
    payload = _terminal_recording()
    payload.pop("presentation_tracks")
    for event in payload["events"]:
        event.pop("decision")
    payload["final_observation"]["agent"]["command"] = {}
    with pytest.raises(ValueError, match="recording_board_unavailable"):
        Recording("broken", payload)


def test_recording_rejects_a_missing_legacy_board() -> None:
    payload = _terminal_recording()
    payload.pop("presentation_tracks")
    for event in payload["events"]:
        event.pop("decision")
    payload["final_observation"] = {}
    with pytest.raises(ValueError, match="recording_board_unavailable"):
        Recording("broken", payload)


def test_recording_index_keeps_seat_two_checkpoint_provenance_private_path_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _terminal_recording()
    payload.pop("presentation_tracks")
    for event in payload["events"]:
        event.pop("decision")
    opponent = {"name": "learner-8", "sha256": "ab" * 32, "producer": "manabot"}
    payload["config"] = {
        "opponent": opponent,
        "opponent_checkpoint": {
            "source": "runs",
            "world": "w6",
            "step": 8,
            "checkpoint": "/private/runs/learner-8.safetensors",
        },
    }
    payload["timestamp"] = "2026-11-14T00:00:00+00:00"
    (tmp_path / "provenance.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(trace_store, "TRACES_DIR", tmp_path)
    server.LIVE_GAMES.clear()

    with TestClient(app) as client:
        response = client.get("/api/traces/provenance/recording")
    assert response.status_code == 200
    index = response.json()
    assert index["opponent"] == opponent
    assert index["opponent_checkpoint"] == {"source": "runs", "world": "w6", "step": 8}
