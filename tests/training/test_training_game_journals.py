"""Durable training cursors survive native/learner interruption without cleanup."""

from collections.abc import Iterator
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from manabot.env.failures import (
    CaptureScope,
    RecordedVectorEnv,
    ScalarCapture,
    capture_scope,
)
from manabot.env.observation import ObservationSpace, step_buffers
from manabot.infra.run_settings import RunSettings
import managym
from managym.recording import (
    GameRecord,
    NativeBoundary,
    atomic_private_json,
    read_record,
    read_records,
)
from managym.replay import replay_failure_inputs
from tests.fixtures.observation_rows import vector_arrays


def _cursors(directory: Path) -> Iterator[Path]:
    return (
        path for path in directory.glob("*.jsonl") if path.name != "escalations.jsonl"
    )


def _run_child(function: str, *args: str) -> None:
    code = "import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    child = subprocess.run(
        [sys.executable, "-c", code, __file__, function, *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 73, child.stderr


def _players() -> list[managym.PlayerConfig]:
    return [managym.PlayerConfig(name, {"Mountain": 8}) for name in ("a", "b")]


def _roster() -> list[managym.PlayerConfig]:
    return [
        managym.authored_deck_setup("elemental-world-v2", key)
        for key in managym.authored_deck_keys("elemental-world-v2")
    ]


_SPACE = ObservationSpace()


def _buffers(count: int) -> dict[str, np.ndarray]:
    return step_buffers(count)


class _ExitNative:
    """Inject a process exit at a real native boundary, without hanging a host."""

    def __init__(self, native: Any, method: str) -> None:
        self.native = native
        self.method = method

    def __getattr__(self, name: str) -> Any:
        if name == self.method:
            return lambda *args, **kwargs: os._exit(73)
        return getattr(self.native, name)


def _interrupt_child(directory: str, mode: str, phase: str) -> None:
    scope = CaptureScope(
        Path(directory) / "failures",
        lambda: {"update": 7},
        settings=RunSettings(diagnostics="detailed"),
    )
    with capture_scope(scope):
        if mode == "scalar":
            capture = ScalarCapture(24)
            env = managym.Env(seed=24, skip_trivial=True)
            capture.reset(env, _players())
            method = {
                "preparing": "semantic_decision_frame_json",
                "executing": "step",
                "synchronizing": "content_pack_manifest",
            }[phase]
            wrapped = _ExitNative(env, method)
            if phase == "synchronizing":
                capture.reset(wrapped, _players())
            else:
                capture.step(wrapped, 0)
        else:
            vector = RecordedVectorEnv(num_envs=2, seed=24)
            vector.set_observation_layout(_buffers(2), layout=_SPACE.layout)
            if phase == "sampled_reset":
                vector.set_uniform_roster(_roster())
            vector.reset_all_into_buffers(_players())
            if phase in {"learner_inference", "opponent_inference", "learning"}:
                vector.step_into_buffers([0, 0])
                with scope.operation("collection"), scope.operation(phase):
                    os._exit(73)
            if phase == "executing":
                vector.step_into_buffers([0, 0])
            if phase == "synchronizing":
                # The return is durable before the journal publishes the ready state.
                with patch.object(
                    vector, "_publish_ready", side_effect=lambda: os._exit(73)
                ):
                    vector.step_into_buffers([0, 0], [True, False])
            method = {
                "preparing": "semantic_decision_frames_json",
                "executing": "step_into_buffers",
                "sampled_reset": "current_player_configs",
            }[phase]
            vector.native = _ExitNative(vector.native, method)
            if phase == "sampled_reset":
                vector.reset_seeds_into_buffers([31, 32])
            else:
                vector.step_into_buffers([0, 0], [True, False])
    raise AssertionError("injected boundary was not reached")


@pytest.mark.parametrize(
    "mode,phase",
    [
        ("scalar", "preparing"),
        ("scalar", "executing"),
        ("scalar", "synchronizing"),
        ("vector", "preparing"),
        ("vector", "executing"),
        ("vector", "synchronizing"),
        ("vector", "sampled_reset"),
        ("vector", "learner_inference"),
        ("vector", "opponent_inference"),
        ("vector", "learning"),
    ],
)
def test_abrupt_exit_leaves_replayable_private_cursor(
    tmp_path: Path, mode: str, phase: str
) -> None:
    _run_child("_interrupt_child", str(tmp_path), mode, phase)
    directory = tmp_path / "game-journals"
    cursor = next(_cursors(directory))
    assert cursor.stat().st_mode & 0o777 == 0o600
    assert directory.stat().st_mode & 0o777 == 0o700
    evidence = read_record(cursor)
    boundary = evidence.boundary
    assert boundary is not None
    assert evidence.context == {"update": 7}
    expected = (
        "ready"
        if phase in {"learner_inference", "opponent_inference", "learning"}
        else "synchronizing"
        if phase == "sampled_reset"
        else phase
    )
    assert boundary.phase == expected
    assert boundary.returned == (expected in {"ready", "synchronizing"})
    if phase in {"learner_inference", "opponent_inference", "learning"}:
        marker = json.loads((directory / "operation.json").read_text())
        assert marker["operation"] == phase and marker["state"] == "pending"
    if phase == "sampled_reset":
        assert not boundary.setup_known
        assert boundary.proposed_seeds == [31, 32]
        assert [game.seed for game in evidence.games] == [24, 25]
    if mode == "vector" and phase == "executing":
        assert boundary.active == [True, False]
        assert evidence.games[0].actions == [0, 0]
        assert evidence.games[1].actions == [0]
    before = cursor.read_bytes()
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "manabot.training.state.game_errors",
            str(cursor),
            "--attempt",
            "1",
            "--seconds",
            "15",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert replay.returncode == 0, replay.stderr
    results = json.loads(replay.stdout)["results"]
    assert all(row["status"] == "advanced" for row in results)
    assert all(
        row["original_outcome"] == "execution_outcome_unknown" for row in results
    )
    if mode == "vector" and phase == "executing":
        assert results[0]["matches_binding"] is True
        assert results[0]["at_retained_failure"] is True
        assert results[1]["matches_binding"] is None
        assert results[1]["at_retained_failure"] is False
    assert cursor.read_bytes() == before


def test_nested_operation_restores_parent_and_records_return(tmp_path: Path) -> None:
    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    marker = scope.journal_directory / "operation.json"
    with scope.operation("collection"):
        with scope.operation("learner_inference"):
            first = json.loads(marker.read_text())
            assert first["operation"] == "learner_inference"
        parent = json.loads(marker.read_text())
        assert parent["sequence"] > first["sequence"]
        assert parent["operation"] == "collection" and parent["state"] == "pending"
    assert json.loads(marker.read_text())["state"] == "returned"


def _interrupt_reset_child(directory: str, operation: str, first: str) -> None:
    scope = CaptureScope(
        Path(directory) / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        if operation == "scalar_reset":
            capture = ScalarCapture(24)
            env = managym.Env(seed=24)
            if first != "first":
                capture.reset(env, _players())
                capture.step(env, 0)
            capture.reset(_ExitNative(env, "reset"), list(reversed(_players())))
        else:
            vector = RecordedVectorEnv(num_envs=2, seed=24)
            vector.set_observation_layout(_buffers(2), layout=_SPACE.layout)
            vector.set_uniform_roster(_roster())
            if first != "first":
                vector.reset_all_into_buffers(_players())
                vector.step_into_buffers([0, 0])
            method = {
                "reset_each": "reset_each_into_buffers",
                "reset_seeds": "reset_seeds_into_buffers",
                "load_slots": "load_slots_into_buffers",
            }[operation]
            vector.native = _ExitNative(vector.native, method)
            if operation == "reset_each":
                vector.reset_each_into_buffers([_players(), _players()])
            elif operation == "reset_seeds":
                vector.reset_seeds_into_buffers([31, 32])
            else:
                vector.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
    raise AssertionError("injected reset boundary was not reached")


@pytest.mark.parametrize(
    "operation,first",
    [
        ("scalar_reset", "prior"),
        ("scalar_reset", "first"),
        ("reset_each", "prior"),
        ("reset_each", "first"),
        ("reset_seeds", "prior"),
        ("load_slots", "prior"),
    ],
)
def test_interrupted_reset_replays_prior_game_without_binding_claim(
    tmp_path: Path, operation: str, first: str
) -> None:
    _run_child("_interrupt_reset_child", str(tmp_path), operation, first)
    cursor = next(_cursors(tmp_path / "game-journals"))
    evidence = read_record(cursor)
    boundary = evidence.boundary
    assert boundary is not None
    assert boundary.phase == "executing"
    assert boundary.operation == ("reset" if operation == "scalar_reset" else operation)
    assert not boundary.returned
    assert evidence.execution_outcome == "execution_outcome_unknown"
    assert [game.seed for game in evidence.games] == (
        [24] if operation == "scalar_reset" else [24, 25]
    )
    assert all(
        game.actions == ([] if first == "first" else [0]) for game in evidence.games
    )
    if first == "first":
        assert all(not game.players for game in evidence.games)
    elif operation == "scalar_reset":
        assert evidence.games[0].players[0].name == "a"
        assert boundary.proposed_players[0][0].name == "b"
    else:
        assert not boundary.setup_known
        assert evidence.games[0].players[0].name in {
            player.name for player in _roster()
        }
    before = cursor.read_bytes()
    results = replay_failure_inputs(evidence)
    assert all(
        row["status"] == ("setup_unavailable" if first == "first" else "advanced")
        for row in results
    )
    assert all(row["at_retained_failure"] is False for row in results)
    assert all(
        row["matches_binding"] is None and row["matches_error"] is None
        for row in results
    )
    assert all(row["boundary_operation"] == boundary.operation for row in results)
    assert cursor.read_bytes() == before


def test_disabled_logging_has_no_writer_or_extra_native_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("disabled journal invoked writer")

    monkeypatch.setattr("managym.journal.DurableJournal.__init__", forbidden)
    scope = CaptureScope(
        tmp_path / "failures",
        context=forbidden,
        settings=RunSettings(diagnostics="off"),
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=1)
        vector.set_observation_layout(_buffers(1), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        vector.step_into_buffers([0])
        vector.close()
        with scope.operation("learning"):
            pass
    assert not scope.journal_directory.exists()


def test_slow_collection_journals_only_recovery_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    point = {"update": 133}
    scope = CaptureScope(
        tmp_path / "failures",
        context=lambda: dict(point),
        settings=RunSettings(stall_seconds=60),
    )
    frame_requests: list[int] = []
    read_frames = managym.VectorEnv.semantic_decision_frames_json

    def track_frames(
        native: managym.VectorEnv, active: list[bool] | None = None
    ) -> list[str | None]:
        frame_requests.append(point["update"])
        return read_frames(native, active)

    monkeypatch.setattr(
        managym.VectorEnv, "semantic_decision_frames_json", track_frames
    )
    with capture_scope(scope):
        diagnostics = scope._diagnostics
        assert diagnostics is not None
        now = [diagnostics._clock()]
        monkeypatch.setattr(diagnostics, "_clock", lambda: now[0])
        vector = RecordedVectorEnv(num_envs=1, seed=24)
        vector.set_observation_layout(_buffers(1), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        directory = scope.journal_directory
        marker = directory / "operation.json"
        journal = directory / "vector-0.jsonl"

        for update, duration in enumerate([1, 20, 20, 1, 20, 20, 1], start=133):
            point["update"] = update
            recovering = update in (135, 138)
            if update == 137:
                vector.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
            with scope.operation("collection") as collection:
                before = marker.read_bytes()
                with scope.operation("predict", per_step=True):
                    assert (marker.read_bytes() != before) == recovering
                vector.step_isolated_into_buffers([0])
                assert vector.native.profiler_enabled == recovering
                if recovering:
                    scope.retire_cursors()
                    retained = journal.read_bytes()
                    record = read_record(journal)
                    assert record.boundary is not None
                    assert record.boundary.phase == "ready"
                    assert record.boundary.sequence == 1
                    assert record.games[0].actions == [0] * (3 if update == 135 else 2)
                    assert replay_failure_inputs(record)[0]["status"] == "advanced"
                now[0] += duration
                collection.progress(100)
            assert diagnostics.level == (
                "detailed" if update in (134, 137) else "standard"
            )

        scope.retire_cursors()
        vector.close()
        assert journal.read_bytes() == retained
        assert vector.snapshot().boundary is None
        assert frame_requests == [135, 138]
        [snapshot] = read_record(directory / "vector-0.snapshot.json").games
        assert snapshot.seed == 25 and snapshot.actions == [0]
        events = [
            json.loads(row)
            for row in (directory / "escalations.jsonl").read_text().splitlines()
        ]
        assert [(event["event"], event["operation"]) for event in events] == [
            ("escalate", "collection"),
            ("stand_down", "collection"),
        ] * 2


def _interrupt_recovery_child(directory: str) -> None:
    scope = CaptureScope(
        Path(directory) / "failures", settings=RunSettings(stall_seconds=10)
    )
    with capture_scope(scope):
        diagnostics = scope._diagnostics
        assert diagnostics is not None
        now = [diagnostics._clock()]
        diagnostics._clock = lambda: now[0]
        capture = ScalarCapture(24)
        env = managym.Env(seed=24)
        capture.reset(env, _players())
        with scope.operation("collection"):
            now[0] += 11
            diagnostics.check()
        with scope.operation("collection"):
            capture.step(_ExitNative(env, "step"), 0)
    raise AssertionError("injected step boundary was not reached")


def test_crash_in_recovery_leaves_attempted_step_bound_to_its_frame(
    tmp_path: Path,
) -> None:
    _run_child("_interrupt_recovery_child", str(tmp_path))
    directory = tmp_path / "game-journals"
    event = json.loads((directory / "escalations.jsonl").read_text())
    assert event["event"] == "escalate" and event["automatic"]
    assert read_record(directory / "scalar.snapshot.json").games[0].actions == []
    record = read_record(directory / "scalar.jsonl")
    assert record.boundary is not None and record.boundary.phase == "executing"
    assert record.games[0].actions == [0]
    [result] = replay_failure_inputs(record)
    assert result["status"] == "advanced"
    assert result["at_retained_failure"] is True
    assert result["matches_binding"] is True


@pytest.mark.parametrize("operation", ["step", "step_isolated"])
@pytest.mark.parametrize("binding", ["fresh", "missing", "inactive"])
def test_executing_replay_requires_active_fresh_step_binding(
    tmp_path: Path, operation: str, binding: str, capsys: pytest.CaptureFixture[str]
) -> None:
    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=1, seed=24)
        vector.set_observation_layout(_buffers(1), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        frame = vector.semantic_decision_frames_json()[0]
        vector.step_into_buffers([0])
        evidence = read_record(next(_cursors(scope.journal_directory)))
        vector.close()
    boundary = evidence.boundary
    assert boundary is not None
    boundary.phase = "executing"
    boundary.operation = operation
    boundary.returned = False
    boundary.active = [binding != "inactive"]
    evidence.games[0].frame = None if binding == "missing" else frame
    result = replay_failure_inputs(evidence)[0]
    assert result["status"] == "advanced"
    assert result["actions"] == (1 if binding == "fresh" else 0)
    assert result["at_retained_failure"] == (binding == "fresh")
    assert result["matches_binding"] is (True if binding == "fresh" else None)
    assert evidence.games[0].actions == [0]
    # The first two decisions take place at turn zero during opening hands.
    reached = result["reached"]
    assert isinstance(reached, dict) and reached["turn"] == 0
    attempts = [
        json.loads(line)["replay_attempt"]
        for line in capsys.readouterr().err.splitlines()
        if line.startswith('{"replay_attempt"')
    ]
    assert len(attempts) == (1 if binding == "fresh" else 0)
    if attempts:
        assert attempts[0]["action_index"] == 0
        assert attempts[0]["position"]["turn"] == 0


@pytest.mark.parametrize("seed", [24, 2**64 - 1])
@pytest.mark.parametrize("sampled", [False, True])
def test_enabled_logging_preserves_buffers_prefixes_and_reset_identity(
    tmp_path: Path, seed: int, sampled: bool
) -> None:
    snapshots: list[tuple[dict[str, np.ndarray], list[dict[str, object]]]] = []
    for enabled in (False, True):
        scope = CaptureScope(
            tmp_path / str(enabled) / "failures",
            settings=RunSettings(diagnostics="detailed" if enabled else "standard"),
        )
        with capture_scope(scope):
            vector = RecordedVectorEnv(num_envs=2, seed=seed)
            buffers = _buffers(2)
            vector.set_observation_layout(buffers, layout=_SPACE.layout)
            if sampled:
                vector.set_uniform_roster(_roster())
            vector.reset_all_into_buffers(_players())
            vector.step_into_buffers([0, 0], [True, False])
            vector.reset_seeds_into_buffers([seed, seed])
            vector.step_into_buffers([0, 0])
            snapshots.append(
                (
                    {
                        **vector_arrays(_SPACE, vector.observation_rows()),
                        **{key: value.copy() for key, value in buffers.items()},
                    },
                    [game.model_dump() for game in vector.games],
                )
            )
            if enabled:
                retained = read_record(next(_cursors(scope.journal_directory)))
                assert (
                    retained.boundary is not None and retained.boundary.phase == "ready"
                )
                assert retained.boundary.setup_known
                assert all(retained.boundary.last_known_frames)
                assert retained.boundary.frame_prefix_lengths == [0, 0]
                assert all(
                    row["status"] == "advanced"
                    for row in replay_failure_inputs(retained)
                )
            vector.close()
    assert snapshots[0][1] == snapshots[1][1]
    for key in snapshots[0][0]:
        np.testing.assert_array_equal(snapshots[0][0][key], snapshots[1][0][key])


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_threaded_vector_uses_one_cursor_and_live_owner_coordinates(
    tmp_path: Path, workers: int
) -> None:
    point = {"update": 1}
    scope = CaptureScope(
        tmp_path / "failures",
        lambda: dict(point),
        settings=RunSettings(diagnostics="detailed"),
    )
    games_path = tmp_path / "games.jsonl"
    with capture_scope(scope):
        vector = RecordedVectorEnv(
            num_envs=4,
            seed=24,
            threads=workers,
            games_path=games_path,
            record_fraction=0.5,
        )
        try:
            vector.set_observation_layout(step_buffers(4), layout=_SPACE.layout)
            vector.reset_all_into_buffers(_players())
            point["update"] = 2
            vector.step_into_buffers([0] * 4, [True, False, True, False])
        finally:
            vector.close()
    [path] = list(_cursors(scope.journal_directory))
    receipt = read_record(path)
    assert [game.stream for game in receipt.games] == [0, 1, 2, 3]
    assert receipt.context["update"] == 2
    assert receipt.boundary is not None and receipt.boundary.returned
    games = [record.games[0] for record in read_records(games_path)]
    assert [(game.stream, game.seed) for game in games] == [(0, 24), (2, 26), (3, 27)]


def test_pending_storage_error_prevents_native_step(tmp_path: Path) -> None:
    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=1, seed=24)
        vector.set_observation_layout(_buffers(1), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        before = vector.native.semantic_decision_frames_json()
        cursor = next(_cursors(scope.journal_directory))
        cursor.unlink()
        cursor.mkdir()
        with pytest.raises(OSError):
            vector.step_into_buffers([0])
        assert vector.native.semantic_decision_frames_json() == before
        vector.close()


def test_atomic_replacement_retains_complete_old_bytes_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "private" / "snapshot.json"
    atomic_private_json(path, {"value": "old"})

    def fail(descriptor: int) -> None:
        raise OSError("injected storage failure")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="storage failure"):
        atomic_private_json(path, {"value": "new"})
    assert json.loads(path.read_text()) == {"value": "old"}
    assert not list(path.parent.glob(".*.tmp"))


@pytest.mark.parametrize("recipe", ["local", "baseline"])
def test_recipe_forwards_runtime_flag(recipe: str) -> None:
    from manabot.recipes.baseline import BaselineConfig, settings
    from manabot.recipes.local import LocalConfig
    from manabot.training.state.policy_sources import learner_digest

    config_type = LocalConfig if recipe == "local" else BaselineConfig
    plain = config_type(device="cpu")
    enabled = plain.model_copy(
        update={"diagnostics": "detailed", "record_games": 0.25, "statistics": True}
    )
    restored = config_type.model_validate_json(enabled.model_dump_json())
    assert restored.run_settings == RunSettings(
        diagnostics="detailed", record_games=0.25, statistics=True
    )
    assert settings(enabled).run_settings == restored.run_settings
    assert settings(plain).model_dump(mode="json")[
        "run_settings"
    ] == plain.run_settings.model_dump(mode="json")
    assert learner_digest(settings(enabled)) == learner_digest(settings(plain))


def test_return_acknowledgment_storage_error_names_executed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from managym.journal import DurableJournal

    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=1, seed=24)
        vector.set_observation_layout(_buffers(1), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        frame = vector.native.semantic_decision_frames_json()
        write = DurableJournal.append

        def fail_return(
            writer: DurableJournal, row: object, *, create: bool = False
        ) -> int:
            assert isinstance(row, dict)
            boundary = row.get("boundary")
            if isinstance(boundary, dict) and boundary["phase"] == "synchronizing":
                raise OSError("storage gone after execution")
            return write(writer, row, create=create)

        monkeypatch.setattr(DurableJournal, "append", fail_return)
        with pytest.raises(OSError) as error:
            vector.step_into_buffers([0])
        assert "Native operation returned" in " ".join(error.value.__notes__)
        assert vector.native.semantic_decision_frames_json() != frame
        vector.close()


def test_reassignment_and_failed_replacement_retain_current_inputs(
    tmp_path: Path,
) -> None:
    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=2, seed=24)
        vector.set_observation_layout(_buffers(2), layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        vector.load_slots_into_buffers(
            [managym.SlotLoad.fresh(0, list(reversed(_players())))]
        )
        cursor = next(_cursors(scope.journal_directory))
        reassigned = read_record(cursor)
        assert reassigned.games[0].players[0].name == "b"
        vector.step_isolated_into_buffers([-1, 0], [True, True])
        failed = read_record(cursor)
        assert failed.boundary is not None and failed.boundary.returned
        assert failed.execution_outcome == "execution_outcome_unknown"
        assert replay_failure_inputs(failed)[0]["status"] == "failed"
        vector.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
        replaced = read_record(cursor)
        assert replaced.games[0].actions == []
        assert replaced.games[1].actions == [0]
        assert (
            replaced.boundary is not None
            and replaced.boundary.operation == "load_slots"
        )
        vector.close()


def test_explicit_refill_replaces_prefix_and_bounds_retained_files(
    tmp_path: Path,
) -> None:
    scope = CaptureScope(
        tmp_path / "failures", settings=RunSettings(diagnostics="detailed")
    )
    with capture_scope(scope):
        vector = RecordedVectorEnv(num_envs=1, seed=24)
        buffers = _buffers(1)
        vector.set_observation_layout(buffers, layout=_SPACE.layout)
        vector.reset_all_into_buffers(_players())
        for _ in range(80):
            vector.step_into_buffers([0])
            if buffers["terminated"][0] or buffers["truncated"][0]:
                break
        else:
            pytest.fail("tiny native game did not settle")
        cursor = next(_cursors(scope.journal_directory))
        evidence = read_record(cursor)
        assert evidence.games[0].seed == 24 and evidence.games[0].actions
        with pytest.raises(managym.AgentError, match="invalid or duplicate slot"):
            vector.load_slots_into_buffers(
                [managym.SlotLoad.fresh(0), managym.SlotLoad.fresh(1)]
            )
        rejected = read_record(cursor)
        assert rejected.boundary is not None and rejected.boundary.phase == "ready"
        assert rejected.boundary.setup_known
        assert not rejected.needs_reproduction
        assert rejected.games == evidence.games
        vector.load_slots_into_buffers([managym.SlotLoad.fresh(0)])
        evidence = read_record(cursor)
        assert evidence.games[0].seed == 25
        assert evidence.games[0].actions == []
        assert evidence.boundary is not None and evidence.boundary.phase == "ready"
        assert len(list(_cursors(scope.journal_directory))) == 1
        vector.close()
        assert cursor.exists()
        scope.retire_cursors()
        assert not list(_cursors(scope.journal_directory))


def _interrupt_execution(directory: str, phase: str) -> None:
    import torch

    from manabot.backends.torch.collection import CollectionScope
    from manabot.recipes.builders import gray_ogre_self_play
    from manabot.training.loops import self_play as execution
    from tests.fixtures.training_records import recording

    torch.set_num_threads(1)
    settings = gray_ogre_self_play(horizon=1).model_copy(
        update={
            "run_settings": RunSettings(diagnostics="detailed"),
            "learning_seats": "one",
            "batch_closure": "exact-quota",
            "transitions": 2,
        }
    )

    def exit_now(*args: object, **kwargs: object) -> Any:
        os._exit(73)

    patch = pytest.MonkeyPatch()
    if phase == "learner_inference":
        patch.setattr(CollectionScope, "sample", exit_now)
    else:
        patch.setattr(execution, "update_damped_iteration", exit_now)
        patch.setattr(execution, "update_iteration", exit_now)
    os.environ["ETUDE_OUT"] = str(Path(directory) / "run")
    with recording(
        experiment="journal",
        run="fixture",
        clocks=execution.CLOCKS,
        directory=Path(directory) / "track",
        seed=24,
    ) as run:
        execution.self_play(settings, run, updates=1)
    raise AssertionError("injected training operation not reached")


@pytest.mark.parametrize("phase", ["learner_inference", "learning"])
def test_etude_loop_interrupt_marks_active_work_before_call(
    tmp_path: Path, phase: str
) -> None:
    _run_child("_interrupt_execution", str(tmp_path), phase)
    directory = tmp_path / "run/game-journals"
    marker = json.loads((directory / "operation.json").read_text())
    assert marker["operation"] == phase and marker["state"] == "pending"
    assert marker["context"]["update"] == 0
    for cursor in _cursors(directory):
        evidence = read_record(cursor)
        assert evidence.boundary is not None and evidence.boundary.phase == "ready"
        assert evidence.boundary.returned


def _synthetic_evidence(length: int = 0) -> tuple[GameRecord, NativeBoundary]:
    from managym.recording import GameInputs, GameRecord, NativeBoundary

    return (
        GameRecord(
            mode="vector",
            operation="step",
            identities={"world": "fixture"},
            context={"update": 1},
            seconds=0,
            games=[GameInputs(seed=24, players=[], actions=[0] * length)],
        ),
        NativeBoundary(operation="step", phase="ready", sequence=1, timestamp=1),
    )


def test_delta_projection_and_root_replacement(tmp_path: Path) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence(20)
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    evidence.games[0].actions.append(3)
    evidence.games[0].frame = "fresh-frame"
    boundary.phase = "executing"
    journal.publish(evidence, boundary)
    assert read_record(journal.writer.path).games == evidence.games
    boundary.phase = "synchronizing"
    boundary.returned = True
    journal.publish(evidence, boundary, [20])
    retained = read_record(journal.writer.path)
    assert retained.games[0].actions == [0] * 20
    assert retained.games[0].frame is None
    assert retained.execution_outcome == "execution_outcome_unknown"
    evidence.games[0].restart(24)  # repeated seed still replaces the root
    journal.publish(evidence, boundary)
    assert read_record(journal.writer.path).games[0].actions == []


@dataclass
class _JournalMetadata:
    updates: list[int]


@pytest.mark.parametrize("executing", [False, True])
def test_initial_checkpoint_isolates_nested_inputs_without_false_deltas(
    tmp_path: Path, executing: bool
) -> None:
    from managym.recording import PlayerSetup, _GameJournal

    evidence, boundary = _synthetic_evidence()
    maximum = 2**64 - 1
    metadata = {"coordinates": (maximum, {"updates": [1]})}
    custom = _JournalMetadata(updates=[1])
    evidence.context = {"nested": metadata, "custom": custom}
    evidence.identities = {
        "nested": {"bindings": (maximum, ["world"])},
        "custom": custom,
    }
    evidence.player_policies = ("learner", "heuristic")
    player = PlayerSetup.model_validate(
        {
            "name": "private",
            "decklist": {"Mountain": 8},
            "sideboard": {"Mountain": 1},
            "content_pack": "fixture",
            "disclosure": "closed",
        }
    )
    game = evidence.games[0]
    game.seed = maximum
    game.actions = [maximum, "retained-command"]
    game.players = [player]
    game.actor = 1
    game.frame = '{"object_id":18446744073709551615}'
    boundary.phase = "executing" if executing else "preparing"
    boundary.active = [True]
    boundary.pending_actions = [maximum]
    boundary.proposed_players = [[player]]
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    assert journal.evidence is not None
    assert journal.evidence.context == evidence.context
    assert journal.evidence.identities == evidence.identities
    for retained in (journal.evidence.context, journal.evidence.identities):
        assert isinstance(retained["custom"], _JournalMetadata)
        assert retained["custom"] is not custom
    expected = evidence.model_dump(mode="json", by_alias=True)
    expected["boundary"] = boundary.model_dump(mode="json")
    if not executing:
        expected["games"][0]["frame"] = None
    assert (
        read_record(journal.writer.path).model_dump(mode="json", by_alias=True)
        == expected
    )
    for _ in range(2):
        journal.publish(evidence, boundary)
        row = json.loads(journal.writer.path.read_bytes().splitlines()[-1])
        assert row["context_updates"] == {}
        assert "identities" not in row
        assert row["games"] == []
    # Both the durable bytes and compaction projection own their nested inputs.
    saved = journal.writer.path.read_bytes()
    projection = journal.evidence.model_dump(mode="json", by_alias=True)
    metadata["coordinates"][1]["updates"].append(2)
    custom.updates.append(2)
    evidence.identities.clear()
    player.decklist["Mountain"] = 7
    player.sideboard.clear()
    game.actions.append(3)
    game.frame = "changed"
    boundary.active[0] = False
    boundary.pending_actions.append(4)
    assert journal.writer.path.read_bytes() == saved
    assert journal.evidence.model_dump(mode="json", by_alias=True) == projection
    assert (
        read_record(journal.writer.path).model_dump(mode="json", by_alias=True)
        == projection
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_initial_checkpoint_rejects_nonfinite_before_publication(
    tmp_path: Path, value: float
) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence()
    evidence.seconds = value
    journal = _GameJournal(tmp_path / "producer.jsonl")
    with pytest.raises(ValueError, match="Out of range float"):
        journal.publish(evidence, boundary)
    assert not journal.writer.path.exists()
    assert journal.evidence is None
    assert journal.sequence == journal.checkpoint_bytes == journal.appended_bytes == 0
    assert journal.actions == []


@pytest.mark.parametrize("field", ["context", "identities"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_initial_checkpoint_preserves_nested_nonfinite_metadata_behavior(
    tmp_path: Path, field: str, value: float
) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence()
    getattr(evidence, field)["nested"] = {"values": [value]}
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    assert journal.evidence is not None
    # Existing JSON projection normalizes opaque nonfinite metadata to null;
    # the in-memory projection still owns the original Python value.
    assert getattr(read_record(journal.writer.path), field)["nested"] == {
        "values": [None]
    }
    retained = getattr(journal.evidence, field)["nested"]["values"][0]
    assert math.isnan(retained) if math.isnan(value) else retained == value


@pytest.mark.parametrize("suffix", [b'{"schema":', b"bad interior\n", b"{}\n"])
def test_training_tail_is_explicit_and_complete_corruption_rejected(
    tmp_path: Path,
    suffix: bytes,
) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence(3)
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    with journal.writer.path.open("ab") as output:
        output.write(suffix)
    if not suffix.endswith(b"\n"):
        with pytest.warns(RuntimeWarning, match="Incomplete final"):
            assert read_record(journal.writer.path).games == evidence.games
    else:
        with pytest.raises(ValueError):
            read_record(journal.writer.path)


def test_training_sequence_gap_and_incomplete_checkpoint(tmp_path: Path) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence()
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    journal.publish(evidence, boundary)
    lines = journal.writer.path.read_bytes().splitlines(keepends=True)
    row = json.loads(lines[1])
    row["sequence"] = 3
    journal.writer.path.write_bytes(lines[0] + json.dumps(row).encode() + b"\n")
    with pytest.raises(ValueError, match="sequence gap"):
        read_record(journal.writer.path)
    journal.writer.path.write_bytes(lines[0].rstrip(b"\n"))
    with pytest.raises(ValueError, match="incomplete initial"):
        read_record(journal.writer.path)


def test_compaction_failure_keeps_fully_appended_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence(100)
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    evidence.games[0].actions.append(4)
    evidence.context = {"large_changed_payload": "x" * 65536}

    def fail_replace(source: Path, target: Path) -> None:
        raise OSError("compaction interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="compaction interrupted"):
            journal.publish(evidence, boundary)
    retained = read_record(journal.writer.path)
    assert retained.context == evidence.context
    assert retained.games == evidence.games
    journal.publish(evidence, boundary)
    assert len(journal.writer.path.read_bytes().splitlines()) == 1
    assert read_record(journal.writer.path).games == evidence.games


@pytest.mark.parametrize("prefix_length", [10, 10000])
def test_journal_io_counts_and_phase_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix_length: int,
) -> None:
    """Phase-only changes keep prefixes out of deltas and sync each publication."""
    import stat

    from managym import journal as durable
    from managym.recording import _GameJournal

    counts = {"bytes": 0, "writes": 0, "file_syncs": 0, "directory_syncs": 0}
    real_sync = os.fsync
    real_line = durable.json_line

    def sync(descriptor: int) -> None:
        key = (
            "directory_syncs"
            if stat.S_ISDIR(os.fstat(descriptor).st_mode)
            else "file_syncs"
        )
        counts[key] += 1
        real_sync(descriptor)

    def line(row: object) -> bytes:
        body = real_line(row)
        counts["bytes"] += len(body)
        counts["writes"] += 1
        return body

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr("managym.journal.json_line", line)
    evidence, boundary = _synthetic_evidence(prefix_length)
    journal = _GameJournal(tmp_path / "delta.jsonl")
    journal.publish(evidence, boundary)
    for phase in ("preparing", "executing", "synchronizing", "ready"):
        boundary.phase = phase
        journal.publish(evidence, boundary)
    delta_counts = dict(counts)
    rows = [json.loads(row) for row in journal.writer.path.read_bytes().splitlines()]
    assert all(row["games"] == [] for row in rows[1:])
    assert all("identities" not in row for row in rows[1:])
    assert delta_counts["bytes"] == journal.writer.path.stat().st_size
    assert delta_counts["writes"] == delta_counts["file_syncs"] == 5
    assert delta_counts["directory_syncs"] == 1


def test_compaction_byte_allowance_has_one_record_overshoot(tmp_path: Path) -> None:
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence(30000)
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    checkpoint_size = journal.checkpoint_bytes
    assert checkpoint_size > 65536
    evidence.context = {"payload": "x" * (checkpoint_size - 2048)}
    journal.publish(evidence, boundary)
    assert journal.appended_bytes < checkpoint_size
    evidence.context = {"payload": "y" * 4096}
    journal.publish(evidence, boundary)
    assert journal.appended_bytes == 0
    assert len(journal.writer.path.read_bytes().splitlines()) == 1
    assert read_record(journal.writer.path).context == evidence.context


def _crash_journal_child(directory: str, cut: str) -> None:
    from managym.journal import DurableJournal, json_line
    from managym.recording import _GameJournal

    evidence, boundary = _synthetic_evidence(10)
    journal = _GameJournal(Path(directory) / "producer.jsonl")
    journal.publish(evidence, boundary)
    evidence.games[0].actions.append(7)
    evidence.context = {"payload": "x" * 65536}
    replace = Path.replace

    def crash_replace(source: Path, target: Path) -> Path:
        if cut == "after_replace":
            replace(source, target)
        os._exit(73)

    def crash_append(
        writer: DurableJournal, row: object, *, create: bool = False
    ) -> int:
        body = json_line(row)
        with writer.path.open("ab") as output:
            output.write(body[: len(body) // 2])
            output.flush()
            os.fsync(output.fileno())
        os._exit(73)

    if cut == "append":
        DurableJournal.append = crash_append
    else:
        Path.replace = crash_replace
    journal.publish(evidence, boundary)


@pytest.mark.parametrize("cut", ["append", "before_replace", "after_replace"])
def test_process_exit_during_append_and_compaction(tmp_path: Path, cut: str) -> None:
    _run_child("_crash_journal_child", str(tmp_path), cut)
    path = tmp_path / "producer.jsonl"
    if cut == "append":
        with pytest.warns(RuntimeWarning, match="Incomplete final"):
            retained = read_record(path)
        assert retained.games[0].actions == [0] * 10
    else:
        retained = read_record(path)
        assert retained.games[0].actions == [0] * 10 + [7]
        assert retained.context == {"payload": "x" * 65536}
    # The single producer file is sufficient; an abandoned compaction temporary
    # is never required to read the surviving projection.
    copied = tmp_path / "copy.jsonl"
    copied.write_bytes(path.read_bytes())
    if cut == "append":
        with pytest.warns(RuntimeWarning):
            assert read_record(copied) == retained
    else:
        assert read_record(copied) == retained


def test_suffix_changes_and_one_root_replacement_leave_other_prefixes_out(
    tmp_path: Path,
) -> None:
    from managym.recording import GameInputs, _GameJournal

    evidence, boundary = _synthetic_evidence(10000)
    evidence.games.append(
        GameInputs(stream=1, seed=25, players=[], actions=[2] * 10000)
    )
    journal = _GameJournal(tmp_path / "producer.jsonl")
    journal.publish(evidence, boundary)
    evidence.games[0].actions.append(5)
    journal.publish(evidence, boundary)
    row = json.loads(journal.writer.path.read_bytes().splitlines()[-1])
    assert row["games"] == [{"index": 0, "keep": 10000, "append": [5]}]
    evidence.games[0].restart(24)
    journal.publish(evidence, boundary)
    row = json.loads(journal.writer.path.read_bytes().splitlines()[-1])
    assert len(row["games"]) == 1
    assert row["games"][0]["replacement"]["actions"] == []
    assert len(journal.writer.path.read_bytes().splitlines()) == 3
    assert read_record(journal.writer.path).games == evidence.games


def test_native_statistics_preserve_recorded_choices(tmp_path: Path) -> None:
    from managym.recording import read_records

    records = []
    for enabled in (False, True):
        root = tmp_path / str(enabled)
        settings = RunSettings(record_games=1, diagnostics="off", statistics=enabled)
        with capture_scope(CaptureScope(root / "failures", settings=settings)):
            vector = RecordedVectorEnv(num_envs=1, seed=24)
            try:
                vector.reset_all(_players())
                for _ in range(32):
                    if vector.step([0])[0][2]:
                        break
                else:
                    pytest.fail("short statistics game did not finish")
                vector.reset_all(_players())
                vector.step([0])
                assert (vector.statistics()[0] is not None) is enabled
            finally:
                vector.close()
        records.append(list(read_records(root / "games")))
    assert len(records[0]) == 2
    for plain, measured in zip(*records, strict=True):
        assert plain.games == measured.games
        assert plain.identities == measured.identities
    from managym.statistics import read_statistics

    assert not (tmp_path / "False" / "statistics").exists()
    rows = list(read_statistics(tmp_path / "True" / "statistics"))
    games = [record.games[0] for record in records[1]]
    assert [(row.seed, row.terminal) for row in rows] == [
        (game.seed, game.end.status == "complete") for game in games
    ]


def test_statistics_survive_scalar_reset(tmp_path: Path) -> None:
    with capture_scope(
        CaptureScope(
            tmp_path / "failures",
            settings=RunSettings(statistics=True, diagnostics="off"),
        )
    ):
        env = managym.Env(seed=24)
        capture = ScalarCapture(seed=24)
        try:
            capture.reset(env, _players())
            capture.step(env, 0)
            capture.reset(env, _players())
            assert env.statistics() is not None
        finally:
            capture.close()


def test_scalar_env_close_persists_statistics_without_recording(tmp_path: Path) -> None:
    from manabot.env.env import Env
    from manabot.env.match import Match, Reward
    from manabot.infra.config import MatchConfig, RewardConfig
    from managym.statistics import read_statistics

    with capture_scope(
        CaptureScope(
            tmp_path / "failures",
            settings=RunSettings(statistics=True, diagnostics="off"),
        )
    ):
        env = Env(
            Match(
                MatchConfig(hero_deck={"Mountain": 12}, villain_deck={"Mountain": 12})
            ),
            ObservationSpace(),
            Reward(RewardConfig()),
            seed=7,
        )
        env.reset()
        env.step(0)
        env.close()
        env.close()
    rows = list(read_statistics(tmp_path / "statistics"))
    assert len(rows) == 1 and not rows[0].terminal
    assert not (tmp_path / "games").exists()
