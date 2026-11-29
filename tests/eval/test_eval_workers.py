"""Shard locality, process-owned policies and pool recovery."""

from collections import Counter
from dataclasses import replace
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import subprocess
from typing import Never

from etude.eval.records import Match, checkpoint_player
from etude.eval.result import Result
import pytest

from manabot.env.observation import ObservationSpace
from manabot.eval import workers
from manabot.eval.agent_loader import EvalTarget
from manabot.eval.pairing import PairingSpec
from manabot.infra.config import ObservationConfig
from manabot.sim.child import ChildProcess
from manabot.sim.registration import EvalPrecision
from manabot.sim.replay import read_trace
from tests.eval.test_batch_play import assert_replay, heuristic, spec
from tests.eval.test_vector_eval import _fixture_checkpoint, cpu_eval as cpu_eval

pytestmark = pytest.mark.usefixtures("cpu_eval")


@pytest.mark.parametrize(
    ("device", "cpus", "deals", "legs", "vram_gib", "expected"),
    [
        ("mlx", 16, 128, 512, None, 2),
        ("mlx", 16, 20, 80, None, 1),
        ("cuda", 16, 128, 512, 22, 4),
        ("cuda", 11, 128, 512, 22, 3),
        ("cuda", 16, 128, 512, 8, 2),
        ("cuda", 16, 128, 512, 0, 1),
        ("cuda", 2, 4, 16, None, 1),
        ("mps", 16, 128, 512, None, 1),
        ("cpu", 16, 32, 128, None, 16),
        ("cpu", 16, 4, 16, None, 4),
    ],
)
def test_worker_recommendation(
    device: EvalTarget,
    cpus: int,
    deals: int,
    legs: int,
    vram_gib: int | None,
    expected: int,
) -> None:
    assert (
        workers.recommended_workers(
            device,
            cpus=cpus,
            deals=deals,
            legs=legs,
            slots=64,
            accelerator_bytes=None if vram_gib is None else vram_gib * 1024**3,
        )
        == expected
    )


def test_cpu_quota_caps_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cgroup"
    group = root / "jobs" / "runner"
    group.mkdir(parents=True)
    membership = tmp_path / "membership"
    membership.write_text("0::/jobs/runner\n")
    (root / "cpu.max").write_text("max 100000\n")
    (group.parent / "cpu.max").write_text("250000 100000\n")
    (group / "cpu.max").write_text("400000 100000\n")
    quotas = workers.cpu_quotas
    assert list(quotas(root, membership)) == [4, 2]

    def fixture_quotas(_root: Path, _membership: Path) -> list[int]:
        return list(quotas(root, membership))

    monkeypatch.setattr(workers, "cpu_quotas", fixture_quotas)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    assert workers.usable_cpus() == 2
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0})
    assert workers.usable_cpus() == 1


@pytest.mark.parametrize("visible", [None, "3,1", "GPU-first,GPU-second"])
def test_cuda_sizing_queries_first_visible_device(
    monkeypatch: pytest.MonkeyPatch, visible: str | None
) -> None:
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    def query(command: list[str], **kwargs: object) -> str:
        assert command[:2] == ["nvidia-smi", "--query-gpu=memory.free"]
        assert command[-2:] == ["-i", "0" if visible is None else visible.split(",")[0]]
        return "8000\n"

    monkeypatch.setattr(workers.subprocess, "check_output", query)
    assert workers.cuda_memory_bytes() == 8000 * 1024**2


def test_cuda_sizing_falls_back_to_total_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(command: list[str], **kwargs: object) -> str:
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(workers.subprocess, "check_output", unavailable)
    monkeypatch.setattr(workers, "cuda_total_memory_bytes", lambda: 24 * 1024**3)
    assert workers.cuda_memory_bytes() == 24 * 1024**3


@pytest.mark.parametrize(
    ("counts", "count", "expected"),
    [
        ((4, 4), 4, [1, 1, 1, 1]),
        ((120, 8), 2, [1, 2]),
        ((4, 3), 3, [1, 1, 2]),
    ],
)
def test_shards_balance_contiguous_checkpoint_groups(
    tmp_path: Path, counts: tuple[int, int], count: int, expected: list[int]
) -> None:
    space = ObservationSpace(ObservationConfig())
    players = sorted(
        [
            checkpoint_player(_fixture_checkpoint(tmp_path, seed, space))
            for seed in range(2)
        ],
        key=lambda player: player.checkpoint.key,
    )
    opponent = heuristic()
    pairing = spec()
    groups = [
        [
            (
                Match(players=(player, opponent), config={"deal": deal}, games=4),
                pairing,
            )
            for deal in range(size)
        ]
        for player, size in zip(players, counts, strict=True)
    ]
    batch = groups[1] + groups[0]
    shards = workers.shard_batch(batch, count)
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1
    assert [item for shard in shards for item in shard] == groups[0] + groups[1]
    assert workers.shard_batch(batch, count) == shards
    assert (
        sorted(len({match.players[0].key for match, _ in shard}) for shard in shards)
        == expected
    )


def test_shards_group_by_pairing_precision(paired_deals: list[Match]) -> None:
    pairing = spec()
    precisions: tuple[EvalPrecision, ...] = ("float32", "bf16")
    batch = [
        (
            match.model_copy(
                update={"config": match.config | {"precision": precision}}
            ),
            replace(pairing, precision=precision),
        )
        for match in paired_deals
        for precision in precisions
    ]
    shards = workers.shard_batch(batch, 2)
    assert [[spec.precision for _, spec in shard] for shard in shards] == [
        ["bf16"] * 3,
        ["float32"] * 3,
    ]


@pytest.fixture
def paired_deals(tmp_path: Path) -> list[Match]:
    ref = _fixture_checkpoint(tmp_path, 29, ObservationSpace(ObservationConfig()))
    players = (checkpoint_player(ref), heuristic())
    return [
        Match(players=players, config={"deal": index}, games=4) for index in range(3)
    ]


def test_workers_agree_and_reuse_resident_policies(
    tmp_path: Path, paired_deals: list[Match]
) -> None:
    pairing = spec()
    baseline: dict[str, Result] = {}
    for count in (1, 2):
        out = tmp_path / f"workers-{count}"
        outcomes: dict[str, Result | Exception] = {}
        spec_calls: Counter[str] = Counter()

        def spec_for(match: Match) -> PairingSpec:
            spec_calls[match.key] += 1
            return replace(pairing, deal=pairing.deal + int(match.config["deal"]))

        def emit(match: Match, result: Result | Exception) -> None:
            assert any(match is submitted for submitted in paired_deals)
            assert match.key not in outcomes
            outcomes[match.key] = result

        with workers.eval_workers(count, device="cpu", slots=4, output_dir=out) as play:
            reports = play(paired_deals, emit, spec_for)
            assert len(reports) == count
            assert sum(report.matches for report in reports) == len(paired_deals)
            assert all(
                report.load_seconds > 0 and report.forward_rows for report in reports
            )
            for match in paired_deals:
                result = assert_replay(out, match, outcomes[match.key])
                if count == 1:
                    baseline[match.key] = result
                else:
                    assert result.tables["plays"] == baseline[match.key].tables["plays"]
                    assert result.tables["cards"] == baseline[match.key].tables["cards"]
                    trace = (
                        Path("arena") / match.key / "games/candidate__opponent.jsonl"
                    )
                    baseline_games = read_trace(tmp_path / "workers-1" / trace)
                    worker_games = read_trace(out / trace)
                    for expected, actual in zip(
                        baseline_games, worker_games, strict=True
                    ):
                        expected_record = expected["record"]["games"][0]
                        actual_record = actual["record"]["games"][0]
                        for field in ("actions", "digests", "end"):
                            assert actual_record[field] == expected_record[field]
            assert spec_calls == dict.fromkeys(outcomes, 1)
            outcomes.clear()
            warm = play(paired_deals, emit, spec_for)
            assert len(warm) == count
            assert all(report.load_seconds == 0 for report in warm)
            assert outcomes.keys() == baseline.keys()


def exit_during_batch(connection: Connection, *arguments: object) -> None:
    shard: workers.Batch = connection.recv()
    connection.send(workers.MatchOutcome(shard[0][0].key, Result()))
    os.kill(os.getpid(), signal.SIGKILL)


def test_dead_child_reports_unfinished_shard_and_is_replaced(
    tmp_path: Path, paired_deals: list[Match], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[ChildProcess] = []

    def open_child(target: str, arguments: tuple[object, ...]) -> ChildProcess:
        if not opened:
            target = "tests.eval.test_eval_workers:exit_during_batch"
        child = ChildProcess(target, arguments)
        opened.append(child)
        return child

    monkeypatch.setattr(workers, "ChildProcess", open_child)
    send = Connection.send

    def send_after_boot(connection: Connection, message: object) -> None:
        if isinstance(message, list):
            assert len(opened) >= 2
        send(connection, message)

    monkeypatch.setattr(Connection, "send", send_after_boot)
    pairing = spec()
    outcomes: dict[str, Result | Exception] = {}

    def emit(match: Match, result: Result | Exception) -> None:
        assert match.key not in outcomes
        outcomes[match.key] = result

    def spec_for(match: Match) -> PairingSpec:
        return replace(pairing, deal=pairing.deal + int(match.config["deal"]))

    with workers.eval_workers(2, device="cpu", slots=4, output_dir=tmp_path) as play:
        reports = play(paired_deals, emit, spec_for)
        assert len(reports) == 1
        assert_replay(tmp_path, paired_deals[2], outcomes[paired_deals[2].key])
        assert outcomes[paired_deals[0].key] == Result()
        error = outcomes[paired_deals[1].key]
        assert isinstance(error, RuntimeError)
        assert f"exited with code {-signal.SIGKILL}" in str(error)
        assert opened[0].connection.closed
        assert opened[1].is_alive()

        outcomes.clear()
        reports = play(paired_deals, emit, spec_for)
        assert len(opened) == 3
        assert len(reports) == 2
        assert reports[0].load_seconds > 0
        assert reports[1].load_seconds == 0
        for match in paired_deals:
            assert_replay(tmp_path, match, outcomes[match.key])
    assert all(child.connection.closed and not child.is_alive() for child in opened)
    assert [child.exitcode for child in opened] == [-signal.SIGKILL, 0, 0]


@pytest.mark.parametrize("count", [1, 2])
def test_pool_rejects_duplicate_keys_before_resolving_specs(
    tmp_path: Path, paired_deals: list[Match], count: int
) -> None:
    match = paired_deals[0]

    def unexpected(*args: object) -> Never:
        pytest.fail(
            "duplicate keys must fail before resolving specs or emitting outcomes"
        )

    with workers.eval_workers(count, device="cpu", output_dir=tmp_path) as play:
        with pytest.raises(ValueError, match=f"duplicate match key: {match.key}"):
            play([match, match], unexpected, unexpected)


def test_spec_failure_is_emitted_by_parent_without_starting_a_child(
    tmp_path: Path, paired_deals: list[Match], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_child(*arguments: object) -> ChildProcess:
        pytest.fail("no valid specs to send")

    monkeypatch.setattr(workers, "ChildProcess", unexpected_child)
    missing = ValueError("missing matchup")
    seen: list[tuple[Match, Result | Exception]] = []

    def spec_for(match: Match) -> PairingSpec:
        raise missing

    with workers.eval_workers(2, device="cpu", output_dir=tmp_path) as play:
        assert (
            play(
                paired_deals,
                lambda match, outcome: seen.append((match, outcome)),
                spec_for,
            )
            == []
        )
    assert seen == [(match, missing) for match in paired_deals]
