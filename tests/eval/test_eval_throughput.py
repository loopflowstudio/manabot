"""Throughput receipt aggregation uses the same units as Etude's batch log."""

import json
from pathlib import Path

import pytest

from experiments.eval_throughput import default_precision, managed_metrics


def test_managed_metrics_measure_wall_shares_and_steady_batch_rows(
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
        for rows in (3, 8, 5, 8, 1)
    ]
    (tmp_path / "batches.json").write_text(json.dumps(batches))

    metrics = managed_metrics(tmp_path, deals=2, seconds=10)
    assert metrics["worker_matches"] == [2]
    assert metrics["forward_share"] == pytest.approx(0.5)
    assert metrics["queue_wait_share"] == pytest.approx(0.1)
    assert metrics["mean_rows_per_forward"] == 5
    assert metrics["steady_state"] == {"forward_calls": 3, "mean_rows_per_forward": 7}


def test_default_bf16_requires_cuda_and_aligned_heads() -> None:
    assert default_precision("cuda", 48) == "bf16"
    assert default_precision("cuda", 20) == "float32"
    assert default_precision("mps", 48) == "float32"
