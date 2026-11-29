"""Throughput CLI admission, managed match identity and receipt aggregation."""

import json
import os
from pathlib import Path
import pickle

from etude.eval.records import Match
import pytest

from experiments import eval_throughput, tla_trophies
from experiments.eval_throughput import managed_metrics
from manabot.eval.batch_play import BatchReport
from manabot.sim.registration import EvalPrecision


@pytest.mark.parametrize("precision", ["float32", "bf16"])
def test_scheduled_match_keeps_its_key_in_the_worker(
    tmp_path: Path, precision: EvalPrecision
) -> None:
    path = tmp_path / "policy"
    path.write_bytes(b"policy")
    ref = eval_throughput.checkpoint_ref(path, eval_throughput.ARENA)
    (match,) = eval_throughput.trophy_matches(ref, 1, precision)
    expected = Match(
        players=match.players,
        config=tla_trophies.held_out_deal(0, precision).model_dump(),
    )
    assert pickle.loads(pickle.dumps(match)).key == expected.key


def test_managed_metrics_measure_wall_shares_and_batch_sizes_with_one_peak(
    tmp_path: Path,
) -> None:
    worker = {
        "pid": 4,
        "tournament": "eval-throughput",
        "imports": {
            "pid": 4,
            "module": "experiments.tla_trophies",
            "count": 0,
            "total": 0,
            "heavy": [],
            "importer": None,
        },
        "matches": 2,
        "requests": 5,
        "answers": 5,
        "request_bytes": 100,
        "answer_bytes": 50,
        "round_trip_seconds": 9,
        "transport_seconds": 1,
        "wall_seconds": 10,
    }
    (tmp_path / "game-4.json").write_text(json.dumps(worker))
    batches = [
        {
            "checkpoint": "policy",
            "rows": rows,
            "requests": 1,
            "queue_wait_seconds": 0.2,
            "receive_seconds": 0,
            "load_seconds": 0,
            "forward_seconds": 1,
            "encode_seconds": 0,
            "send_seconds": 0,
            "forward_calls": 1,
            "loads": 0,
        }
        for rows in (3, 6, 5, 10, 1)
    ]
    (tmp_path / "batches.json").write_text(json.dumps(batches))

    metrics = managed_metrics(tmp_path, deals=2, seconds=10)
    assert metrics["worker_matches"] == [2]
    assert metrics["forward_share"] == pytest.approx(0.5)
    assert metrics["queue_wait_share"] == pytest.approx(0.1)
    assert metrics["stage_seconds"] == {
        "forward": 5,
        "queue_wait": 1,
        "agent_load": 0,
        "agent_transport": 0,
        "outside_agent_loop": 4,
    }
    assert metrics["mean_rows_per_forward"] == 5
    assert metrics["row_weighted_mean_rows"] == pytest.approx(171 / 25)
    assert metrics["p50_rows"] == 5
    assert metrics["p90_rows"] == 10


def test_managed_sweep_restores_environment_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slots_key = eval_throughput.SLOTS_ENV
    replay_key = eval_throughput.REPLAY_WORKERS_ENV
    monkeypatch.setenv(slots_key, "16")
    monkeypatch.delenv(replay_key, raising=False)
    with eval_throughput.managed_callback(
        eval_throughput.VECTOR_SLOTS, eval_throughput.REPLAY_WORKERS
    ) as callback:
        assert callback is tla_trophies.play_many
    with pytest.raises(RuntimeError, match="Etude stopped"):
        with eval_throughput.managed_callback(8, 1) as callback:
            assert callback is eval_throughput.play_sweep
            assert os.environ[slots_key] == "8"
            assert os.environ[replay_key] == "1"
            raise RuntimeError("Etude stopped")
    assert os.environ[slots_key] == "16"
    assert replay_key not in os.environ


def test_unsupported_explicit_precision_leaves_no_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "refused"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(
        "sys.argv",
        ["eval_throughput", "--output-dir", str(out), "--precision", "bf16"],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert "precision bf16 requires CUDA, MLX, or MPS" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["--slots", "8"],
        ["--slots", str(eval_throughput.VECTOR_SLOTS)],
        ["--replay-workers", "1"],
        ["--replay-workers", str(eval_throughput.REPLAY_WORKERS)],
    ],
)
def test_scalar_runner_rejects_vector_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    out = tmp_path / "arm"
    argv = ["eval_throughput", "--output-dir", str(out), "--device", "cpu"]
    monkeypatch.setattr("sys.argv", [*argv, "--runner", "scalar", *flag])
    with pytest.raises(SystemExit):
        eval_throughput.main()
    assert "require a vector or managed runner" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("runner", "count", "message"),
    [
        ("scalar", 1, "--workers requires --runner vector"),
        ("managed", 2, "--workers requires --runner vector"),
        ("vector", 0, "--workers must be positive"),
        ("vector", -1, "--workers must be positive"),
    ],
)
def test_workers_are_positive_and_vector_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner: str,
    count: int,
    message: str,
) -> None:
    out = tmp_path / "arm"
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_throughput",
            "--output-dir",
            str(out),
            "--runner",
            runner,
            "--workers",
            str(count),
        ],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_cuda_sizing_uses_smallest_free_capacity_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def query(command: list[str], **kwargs: object) -> str:
        assert command[:2] == ["nvidia-smi", "--query-gpu=memory.free"]
        return "18000\n8000\n"

    monkeypatch.setattr(eval_throughput.subprocess, "check_output", query)
    assert eval_throughput.cuda_memory_bytes() == 8000 * 1024**2


def test_vector_metrics_keep_parallel_stages_out_of_wall_time() -> None:
    first = BatchReport(
        matches=2,
        seconds=9,
        play_seconds=7,
        load_seconds=2,
        forward_seconds=5,
        forward_rows=(6, 4),
        process_peak_rss_bytes=200,
    )
    other = BatchReport(
        matches=1,
        seconds=12,
        play_seconds=8,
        load_seconds=4,
        forward_seconds=6,
        forward_rows=(4, 2),
        process_peak_rss_bytes=300,
    )

    single = eval_throughput.vector_metrics([first], games=8, seconds=10)
    assert single["workers"] == 1
    assert single["stage_seconds"] == {"forward": 5, "policy_load": 2, "other_arena": 3}
    assert single["play_games_per_hour"] == pytest.approx(28800 / 7)
    assert "worker_forward_seconds" not in single
    parallel = eval_throughput.vector_metrics([first, other], games=12, seconds=13)
    assert parallel["workers"] == 2
    assert parallel["play_games_per_hour"] == 5400
    assert parallel["worker_forward_seconds"] == 11
    assert parallel["policy_load_seconds"] == 4
    assert parallel["process_peak_rss_bytes"] == [200, 300]
    assert parallel["row_weighted_mean_rows"] == 4.5
    assert "stage_seconds" not in parallel
    assert "largest_stage" not in parallel
