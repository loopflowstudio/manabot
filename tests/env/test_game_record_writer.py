"""Recorded games retain acknowledged choices without changing play."""

from pathlib import Path

import pytest

import managym
from managym.recording import (
    RecordedVectorEnv,
    ScalarCapture,
    read_record,
    read_records,
)
from managym.replay import walk


def players() -> list[managym.PlayerConfig]:
    return [
        managym.PlayerConfig(name=str(seat), decklist={"Mountain": 12})
        for seat in (0, 1)
    ]


def test_complete_and_interrupted_records(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    capture = ScalarCapture(seed=7, games_path=path)
    env = managym.Env(seed=7)
    capture.reset(env, players())
    for _ in range(1000):
        capture.step(env, 0, annotation={"value": 0.31})
        if env.is_game_over():
            break
    assert env.is_game_over()
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    records = list(read_records(path))
    assert len(records) == 2
    records[0].identities["card_digest"] = "other-cards"
    complete = walk(records[0])
    decisions = list(complete)
    assert complete.stop is not None and complete.stop.status == "complete"
    assert complete.build_differs
    assert decisions[0].annotation is not None
    assert decisions[0].annotation.value == 0.31
    interrupted = walk(records[1])
    assert len(list(interrupted)) == 1
    assert interrupted.stop is not None and interrupted.stop.status == "interrupted"
    assert path.stat().st_mode & 0o777 == 0o600


def test_off_has_no_digest_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = ScalarCapture(
        seed=7, games_path=tmp_path / "off.jsonl", record_fraction=0
    )
    env = managym.Env(seed=7)
    capture.reset(env, players())

    # PyO3 instances do not permit replacing methods: a transparent boundary
    # fixture rejects only the read whose off-path absence is the contract.
    class NoDigest:
        def state_digest(self) -> str:
            raise AssertionError("digest read with recording off")

        def current_agent_index(self) -> int:
            return env.current_agent_index()

        def semantic_decision_frame_json(self) -> str:
            return env.semantic_decision_frame_json()

        def step(self, action: int) -> object:
            return env.step(action)

        def is_game_over(self) -> bool:
            return env.is_game_over()

    capture.step(NoDigest(), 0)  # type: ignore[arg-type] — rejects a forbidden native read
    capture.close()
    assert not (tmp_path / "off.jsonl").exists()


def test_divergence_and_world_admission(tmp_path: Path) -> None:
    path = tmp_path / "game.jsonl"
    env = managym.Env(seed=3)
    capture = ScalarCapture(seed=3, games_path=path)
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    game = record.games[0]
    game.digests[0] = "wrong"
    replay = walk(record)
    assert list(replay) == []
    assert replay.stop is not None and replay.stop.status == "diverged"
    record.identities["card_digest"] = "other-cards"
    replay = walk(record)
    assert list(replay) == []
    assert replay.stop is not None and replay.stop.status == "diverged"
    assert replay.stop.index == 0 and replay.stop.reason is not None
    assert replay.stop.reason.startswith(
        "record cards differ: pre-decision digest differs"
    )
    assert (
        "recorded managym" in replay.stop.reason
        and "running managym" in replay.stop.reason
    )

    # A terminal digest also witnesses the game when the step digests are absent.
    game.digests.clear()
    assert game.end is not None and game.end.digest
    replay = walk(record)
    assert len(list(replay)) == 1
    assert replay.stop is not None and replay.stop.status == "interrupted"

    game.end.digest = "wrong"
    replay = walk(record)
    assert list(replay) == []
    assert replay.stop is not None and replay.stop.status == "diverged"
    assert replay.stop.reason is not None
    assert replay.stop.reason.startswith(
        "record cards differ: transition digest differs"
    )

    for player in game.players:
        for section in (player.decklist, player.sideboard):
            section["Removed card"] = 1
            with pytest.raises(
                ValueError, match="record cards differ:.*Open it with managym"
            ):
                walk(record)
            del section["Removed card"]

    game.end.digest = None
    with pytest.raises(
        ValueError, match="record cards differ:.*recorded managym.*running managym"
    ):
        walk(record)


def test_vector_record_replays_scalar(tmp_path: Path) -> None:
    path = tmp_path / "vector.jsonl"
    vector = RecordedVectorEnv(num_envs=1, seed=7, games_path=path)
    vector.reset_all(players())
    vector.step([0])
    vector.close()
    replay = walk(read_record(path))
    assert len(list(replay)) == 1
    assert replay.stop is not None and replay.stop.status == "interrupted"


def test_snapshot_admission_keeps_each_stream_boundary(tmp_path: Path) -> None:
    from managym.academy.launch import read_games
    from managym.recording import NativeBoundary, records_from_source

    vector = RecordedVectorEnv(num_envs=2, seed=7)
    vector.reset_all(players())
    vector.step([0, 0])
    snapshot = vector.snapshot()
    vector.close()
    snapshot.boundary = NativeBoundary(
        operation="step",
        phase="executing",
        sequence=2,
        timestamp=1,
        active=[False, True],
        pending_actions=[0, 0],
        committed_counts=[1, 0],
        proposed_seeds=[7, 8],
        last_known_frames=[None, "pending"],
        frame_prefix_lengths=[1, 0],
    )
    path = tmp_path / "snapshot.jsonl"
    path.write_text(snapshot.model_dump_json(by_alias=True) + "\n")
    assert len(read_record(path).games) == 2
    admitted = list(read_records(path))
    from_row = records_from_source(snapshot.model_dump(mode="json", by_alias=True))
    assert admitted == from_row
    assert [record.games[0].stream for record in admitted] == [0, 1]
    assert [record.boundary.committed_counts for record in admitted] == [[1], [0]]
    assert admitted[1].boundary.last_known_frames == ["pending"]
    assert [len(list(walk(record))) for record in admitted] == [1, 0]
    listed = read_games(path)
    assert [game.digest for game in listed] == [record.sha256 for record in admitted]
    assert len(list(read_records(path))) == 2  # reading never changes the snapshot


@pytest.mark.parametrize("boundary_ready", [False, True])
def test_cli_views_prefix_on_changed_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    boundary_ready: bool,
) -> None:
    import json
    import sys

    from managym.recording import NativeBoundary
    from managym.replay import main

    path = tmp_path / "prefix.jsonl"
    capture = ScalarCapture(seed=7, games_path=path)
    env = managym.Env(seed=7)
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    record.games[0].end = None
    record.identities["engine_extension_sha256"] = "another-platform"
    record.identities["engine_recording_source_sha256"] = "another-build"
    if boundary_ready:
        record.boundary = NativeBoundary(
            operation="step",
            phase="ready",
            sequence=1,
            timestamp=1,
            committed_counts=[1],
            returned=True,
        )
    path.write_text(record.model_dump_json(by_alias=True) + "\n")
    monkeypatch.setattr(sys, "argv", ["replay", str(path), "--worker", "--statistics"])
    main()
    result = json.loads(capsys.readouterr().out)["results"][0]
    assert result["status"] == "interrupted"
    assert result["index"] == 1
    assert result["build_differs"]
    assert result["statistics"] is not None


def test_cli_failure_requires_runtime_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    from managym.replay import main

    path = tmp_path / "failure.jsonl"
    capture = ScalarCapture(seed=7, games_path=path)
    env = managym.Env(seed=7)
    capture.reset(env, players())
    capture.close()
    record = read_record(path)
    record.error_class, record.error = "AgentError", "retained error"
    record.identities["engine_extension_sha256"] = "another-platform"
    path.write_text(record.model_dump_json(by_alias=True) + "\n")
    monkeypatch.setattr(sys, "argv", ["replay", str(path), "--worker"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--allow-changed-runtime required" in capsys.readouterr().err


@pytest.mark.parametrize("vectorized", [False, True])
def test_statistics_sink_repeated_drains_preserve_games(
    tmp_path: Path, vectorized: bool
) -> None:
    from managym.statistics import CardPerformance, read_statistics, reduce

    recordings = []
    for enabled in (False, True):
        root = tmp_path / str(enabled)
        stats_path = root / "statistics" / "producer.jsonl"
        games_path = root / "games.jsonl"
        options = {"statistics_path": stats_path} if enabled else {}
        if vectorized:
            vector = RecordedVectorEnv(
                num_envs=1, seed=7, stream_offset=3, games_path=games_path, **options
            )
            vector.reset_all(players())
            for _ in range(500):
                if vector.step([0])[0][2]:
                    vector.reset_all(players())
                if games_path.exists() and len(list(read_records(games_path))) >= 3:
                    break
            else:
                pytest.fail("three small games did not finish")
            if enabled:
                assert vector.take_statistics() == []
            vector.close()
            vector.close()
        else:
            env = managym.Env(seed=7)
            capture = ScalarCapture(seed=7, games_path=games_path, **options)
            for _ in range(3):
                capture.reset(env, players())
                for _ in range(500):
                    capture.step(env, 0)
                    if env.is_game_over():
                        break
                assert env.is_game_over()
                if enabled:
                    assert env.take_statistics() == []
            capture.reset(env, players())
            capture.close()
            capture.close()
        records = list(read_records(games_path))
        recordings.append(records)
        if enabled:
            summaries = list(read_statistics(stats_path))
            assert len(summaries) == 4
            assert sum(row.terminal for row in summaries) == 3
            assert len({(row.stream, row.generation) for row in summaries}) == 4
            assert {row.stream for row in summaries} == ({3} if vectorized else {0})
            table = CardPerformance()
            assert (
                table.from_statistics(summaries)
                == reduce(records, [CardPerformance()])[0]
            )
            assert table.excluded_games == 1
            assert stats_path.stat().st_mode & 0o777 == 0o600
            with stats_path.open("ab") as output:
                output.write(b'{"torn":')
            with pytest.warns(RuntimeWarning, match="Incomplete final statistics"):
                assert list(read_statistics(stats_path.parent)) == summaries
        else:
            assert not stats_path.exists()
    assert [record.games for record in recordings[0]] == [
        record.games for record in recordings[1]
    ]


def test_statistics_failure_retains_partial_once(tmp_path: Path) -> None:
    from managym.statistics import CardPerformance, read_statistics

    path = tmp_path / "statistics.jsonl"
    env = managym.Env(seed=7)
    capture = ScalarCapture(seed=7, statistics_path=path, failure_directory=tmp_path)
    capture.reset(env, players())
    with pytest.raises(managym.AgentError):
        capture.step(env, 99999)
    capture.close()
    rows = list(read_statistics(path))
    assert len(rows) == 1 and not rows[0].terminal
    table = CardPerformance()
    assert table.from_statistics(rows) == []
    assert table.excluded_games == 1


def test_statistics_game_finishing_after_failure_stays_terminal(
    tmp_path: Path,
) -> None:
    from managym.statistics import read_statistics

    path = tmp_path / "statistics.jsonl"
    env = managym.Env(seed=7)
    capture = ScalarCapture(
        seed=7,
        statistics_path=path,
        failure_directory=tmp_path,
        context={"update": 3},
    )
    capture.reset(env, players())
    with pytest.raises(managym.AgentError):
        capture.step(env, 99999)
    for _ in range(500):
        capture.step(env, 0)
        if env.is_game_over():
            break
    assert env.is_game_over()
    capture.close()
    rows = list(read_statistics(path))
    assert len(rows) == 1
    assert rows[0].terminal and rows[0].winner is not None
    assert rows[0].context == {"update": 3}


def test_walker_card_counts_equal_native_statistics(tmp_path: Path) -> None:
    from managym.statistics import reduce_cards

    path = tmp_path / "game.jsonl"
    env = managym.Env(seed=7)
    env.enable_statistics()
    capture = ScalarCapture(seed=7, games_path=path)
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    replay = walk(read_record(path), capture_cards=True)
    list(replay)
    native = env.statistics()
    assert native is not None
    assert reduce_cards(replay.cards()) == list(native.cards)


def test_statistics_sink_without_training_or_recording(tmp_path: Path) -> None:
    import subprocess
    import sys

    script = """
import builtins
from pathlib import Path
import sys
original = builtins.__import__
def guarded(name: str, *args: object, **kwargs: object) -> object:
    if name.split('.')[0] in {'manabot', 'torch', 'etude'}:
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import managym
from managym.recording import ScalarCapture, RecordedVectorEnv
from managym.statistics import CardPerformance, read_statistics
root = Path(sys.argv[1])
players = [managym.PlayerConfig(str(i), {'Mountain': 12}) for i in (0, 1)]
capture = ScalarCapture(seed=7, statistics_path=root / 'scalar.jsonl')
# A capture can move to another fresh Env; both partial games must survive.
for _ in range(2):
    env = managym.Env(seed=7)
    capture.reset(env, players)
    capture.step(env, 0)
capture.reset(env, players)
for _ in range(500):
    capture.step(env, 0)
    if env.is_game_over():
        break
assert env.is_game_over()
capture.close()
vector = RecordedVectorEnv(num_envs=2, seed=7, stream_offset=4, statistics_path=root / 'vector.jsonl')
vector.reset_all(players)
vector.step([0, 0])
vector.reset_all(players)
vector.close()
rows = list(read_statistics(root))
assert len(rows) == 7
assert sum(row.terminal for row in rows) == 1
assert {row.stream for row in rows} == {0, 4, 5}
performance = CardPerformance()
assert performance.from_statistics(rows)
assert performance.excluded_games == 6
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], check=True, timeout=30
    )


@pytest.mark.parametrize("complete", [False, True])
def test_journal_only_retains_verifiable_game(tmp_path: Path, complete: bool) -> None:
    path = tmp_path / "journal.jsonl"
    capture = ScalarCapture(seed=7, journal_path=path)
    env = managym.Env(seed=7)
    capture.reset(env, players())
    for _ in range(1000 if complete else 1):
        capture.step(env, 0, annotation={"value": 0.31})
        if env.is_game_over():
            break
    capture.close(reason="command_cap")
    record = read_record(path)
    replay = walk(record)
    decisions = list(replay)
    assert len(decisions) == len(record.games[0].actions)
    assert all(
        d.annotation is not None and d.annotation.value == 0.31 for d in decisions
    )
    assert replay.stop is not None
    assert replay.stop.status == ("complete" if complete else "interrupted")
    assert record.games[0].end is not None
    if not complete:
        assert record.games[0].end.reason == "command_cap"
    assert list(tmp_path.iterdir()) == [path]


def test_native_error_remains_native_in_journal(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    capture = ScalarCapture(
        seed=7, journal_path=path, failure_directory=tmp_path / "failures"
    )
    env = managym.Env(seed=7)
    capture.reset(env, players())
    with pytest.raises(managym.AgentError):
        capture.step(env, 99999)
    capture.close(reason="crash")
    record = read_record(path)
    assert record.error_class == "PyAgentError"
    assert record.execution_outcome == "failed"
    assert record.needs_reproduction
    assert record.games[0].committed == 0


def test_journal_recovers_after_a_native_error(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    capture = ScalarCapture(
        seed=7, journal_path=path, failure_directory=tmp_path / "failures"
    )
    env = managym.Env(seed=7)
    capture.reset(env, players())
    with pytest.raises(managym.AgentError):
        capture.step(env, 99999)
    # Reset starts a fresh root; its returned boundary supersedes the failed call.
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    assert record.error_class is None
    assert record.execution_outcome == "last_command_succeeded"
    replay = walk(record)
    assert len(list(replay)) == 1
    assert replay.stop is not None and replay.stop.status == "interrupted"


def test_late_journal_does_not_invent_a_digest_prefix(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    capture = ScalarCapture(seed=7)
    env = managym.Env(seed=7)
    capture.reset(env, players())
    capture.step(env, 0)
    capture.enable_journal(path)
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    assert len(record.games[0].actions) == 2
    assert record.games[0].digests == []
    replay = walk(record)
    assert len(list(replay)) == 2
    capture.reset(env, players())
    capture.step(env, 0)
    capture.close()
    record = read_record(path)
    assert len(record.games[0].digests) == 1

    capture.reset(env, players())
    capture.step(env, 0)
    digests = read_record(path).games[0].digests
    capture.disable_journal()
    capture.step(env, 0)
    capture.enable_journal(path)
    capture.step(env, 0)
    rearmed = read_record(path)
    assert rearmed.games[0].actions == [0, 0, 0]
    assert len(digests) == 1
    assert rearmed.games[0].digests == digests
    assert len(list(walk(rearmed))) == 3


@pytest.mark.parametrize("record_in_memory", [False, True])
def test_vector_journal_stand_down_restores_terminal_digest_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_in_memory: bool
) -> None:
    masks: list[list[bool]] = []
    record_games = managym.VectorEnv.record_games

    def track_mask(native: managym.VectorEnv, mask: list[bool]) -> None:
        masks.append(mask)
        record_games(native, mask)

    monkeypatch.setattr(managym.VectorEnv, "record_games", track_mask)
    vector = RecordedVectorEnv(num_envs=1, seed=7, record_in_memory=record_in_memory)
    vector.reset_all(players())
    vector.enable_journal(tmp_path / "vector.jsonl")
    vector.step([0])
    vector.disable_journal()
    vector.step([0])
    vector.close()
    assert masks == [[True], [record_in_memory]]
    assert len(vector.games[0].digests) == (2 if record_in_memory else 1)
