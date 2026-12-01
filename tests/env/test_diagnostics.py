"""Injected time and blocking gates diagnose stalls without resource pressure."""

import json
from pathlib import Path
import threading

import pytest

import managym
from managym.decision import Command
from managym.diagnostics import Diagnostics
from managym.recording import GameRecord, ScalarCapture, read_record
from managym.replay import walk


def test_stall_retains_phase_stacks_and_cached_cursor(tmp_path: Path) -> None:
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7)
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    now = [0.0]
    with Diagnostics(
        tmp_path, captures=[capture], stall_seconds=10, clock=lambda: now[0]
    ) as diagnostics:
        with diagnostics.operation("collection"):
            now[0] = 11
            diagnostics.check()
            assert diagnostics.level == "detailed"
        marker = json.loads((tmp_path / "operation.json").read_text())
        assert marker["operation"] == "collection"
        snapshot = read_record(tmp_path / "scalar.snapshot.json")
        assert snapshot.games[0].actions == []
        assert "test_stall_retains" in (tmp_path / "stacks.txt").read_text()
        # The current native call was never retroactively entered or retried.
        assert not (tmp_path / "scalar.jsonl").exists()
    assert not any(t.name == "managym-watchdog" for t in threading.enumerate())


def test_injected_slow_rate_escalates(tmp_path: Path) -> None:
    now = [0.0]
    with Diagnostics(tmp_path, clock=lambda: now[0]) as diagnostics:
        now[0] = 1
        diagnostics.progress(100)
        now[0] = 11
        diagnostics.progress(100)
        assert diagnostics.level == "detailed"
        assert (
            "collection rate"
            in json.loads((tmp_path / "escalations.jsonl").read_text())["reason"]
        )
        now[0] = 21
        diagnostics.progress(100)
        assert diagnostics.level == "standard"
        rows = [
            json.loads(line)
            for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
        ]
        assert [row["event"] for row in rows] == ["escalate", "stand_down"]
        assert all(row["automatic"] and row["operation"] is None for row in rows)
        assert rows[1]["reason"] == "stood down after clean progress"


def test_sustained_slow_rate_settles_back_to_standard(tmp_path: Path) -> None:
    now = [0.0]
    with Diagnostics(tmp_path, clock=lambda: now[0]) as diagnostics:
        with diagnostics.operation("collection") as phase:
            now[0] += 1
            phase.progress(1000)

        for update in range(40):
            duration = 20 if diagnostics.level == "detailed" else 10
            with diagnostics.operation("collection") as phase:
                now[0] += duration
                phase.progress(1000)
            if update >= 20:
                assert diagnostics.level == "standard"

    rows = [
        json.loads(line)
        for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
    ]
    assert 4 <= len(rows) <= 12
    assert [row["event"] for row in rows] == ["escalate", "stand_down"] * (
        len(rows) // 2
    )
    assert rows[2]["reason"] == "collection rate 100 below 0.25 of trailing 820"


@pytest.mark.parametrize("enable_profiler", [False, True])
def test_escalating_again_before_a_native_call_keeps_scalar_journal(
    tmp_path: Path, enable_profiler: bool
) -> None:
    now = [0.0]
    env = managym.Env(seed=7, enable_profiler=enable_profiler)
    capture = ScalarCapture(seed=7)
    path = tmp_path / "scalar.jsonl"
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    with Diagnostics(
        tmp_path, captures=[capture], stall_seconds=10, clock=lambda: now[0]
    ) as diagnostics:
        for incident in range(2):
            with diagnostics.operation("collection"):
                now[0] += 11
                diagnostics.check()
            assert diagnostics.level == "detailed"
            assert (
                read_record(tmp_path / "scalar.snapshot.json").games[0].actions
                == [0] * incident
            )
            with diagnostics.operation("collection"):
                capture.step(env, 0)
                now[0] += 1
                assert env.profiler_enabled
            assert diagnostics.level == "standard"
            saved = read_record(path)
            assert saved.boundary is not None
            assert saved.boundary.sequence == incident + 1
            assert saved.games[0].actions == [0] * (incident + 1)
            assert len(list(walk(saved))) == incident + 1
        retained = path.read_bytes()
        capture.close()
        assert path.read_bytes() == retained
        assert capture.snapshot().boundary is None
        assert env.profiler_enabled == enable_profiler
    assert [
        json.loads(line)["event"]
        for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
    ] == ["escalate", "stand_down"] * 2


def test_stalled_initialization_waits_for_successful_progress(tmp_path: Path) -> None:
    now = [0.0]
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7, failure_directory=tmp_path / "failures")
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    path = tmp_path / "scalar.jsonl"
    with Diagnostics(
        tmp_path, captures=[capture], stall_seconds=10, clock=lambda: now[0]
    ) as diagnostics:
        with diagnostics.operation("init"):
            now[0] += 11
            diagnostics.check()
        with (
            pytest.raises(managym.AgentError),
            diagnostics.operation("gather") as phase,
        ):
            now[0] += 1
            phase.progress(100)
            capture.step(env, 99_999)
        assert diagnostics.level == "detailed"
        error = read_record(path)
        assert error.execution_outcome == "failed"
        assert error.games[0].committed == 0
        assert error.games[0].actions == [99_999]
        with diagnostics.operation("learn"):
            now[0] += 1
        assert diagnostics.level == "detailed"
        with diagnostics.operation("gather") as phase:
            capture.reset(
                env,
                [
                    managym.PlayerConfig(name=str(i), decklist={"Mountain": 12})
                    for i in (0, 1)
                ],
            )
            now[0] += 1
            phase.progress(100)
        assert diagnostics.level == "standard"


@pytest.mark.parametrize("request_file", [False, True])
def test_requested_detail_pins_an_open_escalation(
    tmp_path: Path, request_file: bool
) -> None:
    now = [0.0]
    directory = tmp_path / "diagnostics"
    with Diagnostics(directory, stall_seconds=10, clock=lambda: now[0]) as diagnostics:
        with diagnostics.operation("gather"):
            now[0] += 11
            diagnostics.check()
        assert diagnostics.requested == "standard"
        with diagnostics.operation("gather") as phase:
            if request_file:
                request = tmp_path / "diagnostics.request"
                request.touch()
                diagnostics.check()
                assert not request.exists()
            else:
                diagnostics.escalate("operator request")
            now[0] += 1
            phase.progress(100)
        assert diagnostics.level == diagnostics.requested == "detailed"
    rows = [
        json.loads(line)
        for line in (directory / "escalations.jsonl").read_text().splitlines()
    ]
    assert [(row["event"], row["automatic"]) for row in rows] == [
        ("escalate", True),
        ("escalate", False),
    ]


@pytest.mark.parametrize("command_journal", [False, True])
def test_recovery_keeps_existing_scalar_journal(
    tmp_path: Path, command_journal: bool
) -> None:
    now = [0.0]
    path = tmp_path / "caller.jsonl"
    retained: list[Path] = []
    env = managym.Env(seed=7)
    capture = ScalarCapture(
        seed=7,
        journal_path=None if command_journal else path,
        failure_directory=tmp_path,
        on_retained=retained.append,
    )
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    if command_journal:
        frame = json.loads(env.semantic_decision_frame_json())
        capture.command(
            env, Command("first", frame["revision"], frame["offers"][0]["id"]).to_json()
        )
        [path] = retained
    else:
        capture.step(env, 0)
    with Diagnostics(
        tmp_path / "diagnostics",
        captures=[capture],
        stall_seconds=10,
        clock=lambda: now[0],
    ) as diagnostics:
        with diagnostics.operation("gather"):
            now[0] += 11
            diagnostics.check()
        with diagnostics.operation("gather"):
            capture.step(env, 0)
            assert env.profiler_enabled
        assert diagnostics.level == "standard"
        capture.step(env, 0)
        assert not env.profiler_enabled
    record = read_record(path)
    assert len(record.games[0].actions) == len(list(walk(record))) == 3
    assert not (tmp_path / "diagnostics" / "scalar.jsonl").exists()


def test_returning_steps_inside_a_long_operation_are_not_a_stall(
    tmp_path: Path,
) -> None:
    now = [0.0]
    with Diagnostics(
        tmp_path, level="detailed", stall_seconds=10, clock=lambda: now[0]
    ) as diagnostics:
        with diagnostics.operation("collection"):
            for _ in range(5):
                with diagnostics.operation("inference", per_step=True):
                    now[0] += 6
                diagnostics.check()
            now[0] += 10
            diagnostics.check()
            diagnostics.check()
    escalations = [
        json.loads(line)
        for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
    ]
    stalls = [e["operation"] for e in escalations if "not returned" in e["reason"]]
    assert stalls == ["collection"]


def test_off_does_not_create_output(tmp_path: Path) -> None:
    path = tmp_path / "off"
    with Diagnostics(path, level="off") as diagnostics:
        with diagnostics.operation("collection"):
            diagnostics.progress(10)
            diagnostics.escalate("operator")
    assert not path.exists()


def test_blocked_operation_is_diagnosed_without_a_logging_flag(tmp_path: Path) -> None:
    retained = threading.Event()

    class Cursor(ScalarCapture):
        def snapshot(self) -> "GameRecord":
            snapshot = super().snapshot()
            retained.set()
            return snapshot

    env = managym.Env(seed=7)
    capture = Cursor(seed=7)
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    with Diagnostics(tmp_path, captures=[capture], stall_seconds=0.05) as diagnostics:
        with diagnostics.operation("collection"):
            assert retained.wait(2), "watchdog did not retain the blocked operation"
    assert (tmp_path / "scalar.snapshot.json").exists()
    assert (
        "collection"
        == json.loads((tmp_path / "escalations.jsonl").read_text())["operation"]
    )


def test_detailed_attempt_journals_its_first_call(tmp_path: Path) -> None:
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7)
    with Diagnostics(tmp_path, captures=[capture], level="detailed"):
        capture.reset(
            env,
            [
                managym.PlayerConfig(name=str(i), decklist={"Mountain": 12})
                for i in (0, 1)
            ],
        )
        capture.step(env, 0)
    record = read_record(tmp_path / "scalar.jsonl")
    assert record.boundary is not None and record.boundary.phase == "ready"
    assert record.games[0].committed == 1
    assert record.games[0].actions == [0]


def test_detailed_attempt_retains_slow_collection_evidence(tmp_path: Path) -> None:
    now = [0.0]
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7)
    capture.reset(
        env,
        [managym.PlayerConfig(name=str(i), decklist={"Mountain": 12}) for i in (0, 1)],
    )
    snapshot_path = tmp_path / "scalar.snapshot.json"
    stacks_path = tmp_path / "stacks.txt"
    with Diagnostics(
        tmp_path, captures=[capture], level="detailed", clock=lambda: now[0]
    ) as diagnostics:
        assert read_record(snapshot_path).games[0].actions == []
        initial_stack_size = stacks_path.stat().st_size
        with diagnostics.operation("collection") as phase:
            now[0] += 1
            phase.progress(100)
        with diagnostics.operation("collection") as phase:
            capture.step(env, 0)
            now[0] += 10
            phase.progress(100)
        assert read_record(snapshot_path).games[0].actions == [0]
        assert stacks_path.stat().st_size > initial_stack_size

        with diagnostics.operation("collection") as phase:
            now[0] += 1
            phase.progress(100)
        assert diagnostics.level == diagnostics.requested == "detailed"

    rows = [
        json.loads(line)
        for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
    ]
    assert [(row["event"], row["automatic"], row["operation"]) for row in rows] == [
        ("escalate", False, None),
        ("escalate", True, "collection"),
    ]
    assert rows[1]["reason"] == "collection rate 10 below 0.25 of trailing 100"


def test_phase_progress_excludes_time_between_phases(tmp_path: Path) -> None:
    now = [0.0]
    with Diagnostics(tmp_path, clock=lambda: now[0]) as diagnostics:
        with diagnostics.operation("gather") as operation:
            now[0] = 1
            operation.progress(100)
        # Learning time between collections must not look like collection slowdown.
        now[0] = 100
        with diagnostics.operation("gather") as operation:
            now[0] = 101
            operation.progress(100)
        assert diagnostics.level == "standard"
        with diagnostics.operation("gather") as operation:
            now[0] = 111
            operation.progress(100)
        assert diagnostics.level == "detailed"


def test_per_step_marking_and_escalation_history(tmp_path: Path) -> None:
    with Diagnostics(tmp_path) as diagnostics:
        with diagnostics.operation("predict", per_step=True):
            assert not (tmp_path / "operation.json").exists()
        diagnostics.escalate("operator request")
        with diagnostics.operation("predict", per_step=True):
            assert (
                json.loads((tmp_path / "operation.json").read_text())["state"]
                == "pending"
            )
        diagnostics.escalate("second incident")
        reasons = [
            json.loads(line)["reason"]
            for line in (tmp_path / "escalations.jsonl").read_text().splitlines()
        ]
        assert reasons == ["operator request", "second incident"]


def test_signal_dumps_stacks_while_scalar_lock_is_held(tmp_path: Path) -> None:
    import os
    import signal
    import subprocess
    import sys
    import time

    # PyDLL retains the interpreter lock across this controlled blocking call,
    # matching scalar native calls without inducing any resource pressure.
    source = """
import ctypes
from pathlib import Path
import sys
from managym.diagnostics import Diagnostics
path = Path(sys.argv[1])
with Diagnostics(path, stall_seconds=600) as diagnostics:
    with diagnostics.operation("scalar_step"):
        (path / "ready").touch()
        ctypes.PyDLL(None).sleep(30)
"""
    process = subprocess.Popen([sys.executable, "-c", source, str(tmp_path)])
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "ready").exists():
            assert process.poll() is None, "signal fixture exited before entering call"
            assert time.monotonic() < deadline, "signal fixture did not start"
            time.sleep(0.01)
        os.kill(process.pid, signal.SIGUSR1)
        # The dump is written thread by thread; wait for the blocked main thread.
        while 'File "<string>"' not in (tmp_path / "stacks.txt").read_text():
            assert time.monotonic() < deadline, "signal did not dump blocked stacks"
            time.sleep(0.01)
        assert (
            json.loads((tmp_path / "operation.json").read_text())["operation"]
            == "scalar_step"
        )
    finally:
        process.terminate()
        process.wait(timeout=5)
