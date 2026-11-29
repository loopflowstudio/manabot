"""Throughput receipt aggregation uses the same units as Etude's batch log."""

from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Never

from etude.eval.records import Environment, Match
import pytest

from experiments import eval_throughput
from experiments.eval_throughput import default_precision, managed_metrics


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def corpus_digest(count: int) -> str:
        return "a" * 64

    slots_key = eval_throughput.SLOTS_ENV
    replay_key = eval_throughput.REPLAY_WORKERS_ENV
    monkeypatch.setenv(slots_key, "16")
    monkeypatch.delenv(replay_key, raising=False)
    monkeypatch.setattr(eval_throughput, "verified_corpus_sha256", corpus_digest)

    def fail_eval(
        environment: Environment,
        *,
        experiment: str,
        matches: Sequence[Match],
        directory: Path,
    ) -> Never:
        assert os.environ[slots_key] == "8"
        assert os.environ[replay_key] == "1"
        raise RuntimeError("Etude stopped")

    monkeypatch.setattr(eval_throughput, "evaluating", fail_eval)
    with pytest.raises(RuntimeError, match="Etude stopped"):
        eval_throughput.run_managed(
            [],
            tmp_path,
            device="cpu",
            precision="float32",
            slots=8,
            replay_workers=1,
            max_batch=None,
        )
    assert os.environ[slots_key] == "16"
    assert replay_key not in os.environ


def test_default_bf16_requires_cuda_and_aligned_heads() -> None:
    assert default_precision("cuda", 48) == "bf16"
    assert default_precision("cuda", 20) == "float32"
    assert default_precision("mps", 48) == "float32"
