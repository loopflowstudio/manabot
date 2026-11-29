"""Measure independent K-worker CUDA vector-64 vs Etude managed eval on RunPod L4."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

from etude.jobs import ExperimentState, TrainingJob
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import BaseModel

from experiments import tla_trophies as trophies
from experiments.eval_throughput import (
    ARENA,
    batching_summary,
    checkpoint_ref,
    managed_metrics,
    random_checkpoint,
    replay_metrics,
    run_local,
    run_managed,
    trophy_matches,
)
from manabot.eval.agents import agents_for
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS
from manabot.experiment.setup import machine_setup
from manabot.policy.checkpoint import read_container
from manabot.sim.registration import EvalPrecision

CKPT_SHA256 = "26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37"
CKPT_BYTES = 27688498
LOCAL_CKPT_URI = Path(
    f"/Users/jack/.etude/cache/{CKPT_SHA256}-{CKPT_BYTES}"
).as_uri()


class Config(BaseModel, frozen=True):
    deals: int = 128
    slots: int = VECTOR_SLOTS
    replay_workers: int = REPLAY_WORKERS
    smoke_mode: bool = False


@dataclass(frozen=True)
class WorkerResult:
    rank: int
    deals: int
    games: int
    decisions: int
    play_seconds: float
    forward_seconds: float
    forward_calls: int
    forward_rows: int
    replay_seconds: float
    rows_per_call: list[int]
    max_rss_mb: float


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0


def _worker_main(
    rank: int,
    checkpoint_path: str,
    deal_indices: list[int],
    total_deals: int,
    out_dir: str,
    device: str,
    precision: EvalPrecision,
    slots: int,
    replay_workers: int,
    barrier: Any,
    result_queue: Any,
) -> None:
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        worker_out = Path(out_dir) / f"worker-{rank}"
        worker_out.mkdir(parents=True, exist_ok=True)
        os.environ["ETUDE_OUTPUT_DIR"] = str(worker_out)

        import torch

        torch.set_num_threads(1)
        ref = checkpoint_ref(Path(checkpoint_path), ARENA)
        all_matches = trophy_matches(ref, total_deals, "float32")
        my_matches = [all_matches[i] for i in deal_indices]

        barrier.wait()
        play_seconds, calls = run_local(
            my_matches,
            worker_out,
            ref=ref,
            device=device,
            precision=precision,
            runner="vector",
            slots=slots,
            replay_workers=replay_workers,
        )
        replay = replay_metrics(worker_out, my_matches)
        result_queue.put(
            WorkerResult(
                rank=rank,
                deals=len(my_matches),
                games=replay.games,
                decisions=replay.decisions,
                play_seconds=play_seconds,
                forward_seconds=sum(c.seconds for c in calls),
                forward_calls=len(calls),
                forward_rows=sum(c.rows for c in calls),
                replay_seconds=replay.seconds,
                rows_per_call=[c.rows for c in calls],
                max_rss_mb=_rss_mb(),
            )
        )
    except BaseException as exc:  # noqa: BLE001
        result_queue.put(f"worker {rank} failed: {type(exc).__name__}: {exc}")


def run_independent_arm(
    *,
    label: str,
    ckpt_path: Path,
    out: Path,
    device: str,
    precision: EvalPrecision,
    workers: int,
    deals: int,
    slots: int,
    replay_workers: int,
) -> dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    shards: list[list[int]] = [[] for _ in range(workers)]
    for idx in range(deals):
        shards[idx % workers].append(idx)

    load_before = os.getloadavg()
    t_e2e_start = time.perf_counter()
    if workers == 1:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        worker_out = out / "worker-0"
        worker_out.mkdir(parents=True, exist_ok=True)
        os.environ["ETUDE_OUTPUT_DIR"] = str(worker_out)
        import torch

        torch.set_num_threads(1)
        ref = checkpoint_ref(ckpt_path, ARENA)
        matches = trophy_matches(ref, deals, "float32")
        play_seconds, calls = run_local(
            matches,
            worker_out,
            ref=ref,
            device=device,
            precision=precision,
            runner="vector",
            slots=slots,
            replay_workers=replay_workers,
        )
        replay = replay_metrics(worker_out, matches)
        e2e_seconds = time.perf_counter() - t_e2e_start
        worker_results = [
            WorkerResult(
                rank=0,
                deals=deals,
                games=replay.games,
                decisions=replay.decisions,
                play_seconds=play_seconds,
                forward_seconds=sum(c.seconds for c in calls),
                forward_calls=len(calls),
                forward_rows=sum(c.rows for c in calls),
                replay_seconds=replay.seconds,
                rows_per_call=[c.rows for c in calls],
                max_rss_mb=_rss_mb(),
            )
        ]
        play_wall_seconds = play_seconds
    else:
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(workers)
        result_queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_worker_main,
                args=(
                    rank,
                    str(ckpt_path),
                    shards[rank],
                    deals,
                    str(out),
                    device,
                    precision,
                    slots,
                    replay_workers,
                    barrier,
                    result_queue,
                ),
            )
            for rank in range(workers)
        ]
        for proc in procs:
            proc.start()
        worker_results = []
        errors: list[str] = []
        for _ in range(workers):
            item = result_queue.get()
            if isinstance(item, str):
                errors.append(item)
            else:
                worker_results.append(item)
        for proc in procs:
            proc.join()
        e2e_seconds = time.perf_counter() - t_e2e_start
        if errors or any(proc.exitcode != 0 for proc in procs):
            raise RuntimeError(
                f"{label} worker errors: {errors}, exits={[p.exitcode for p in procs]}"
            )
        worker_results.sort(key=lambda r: r.rank)
        play_wall_seconds = max(r.play_seconds for r in worker_results)

    load_after = os.getloadavg()
    total_games = sum(r.games for r in worker_results)
    all_rows = [row for r in worker_results for row in r.rows_per_call]
    result: dict[str, object] = {
        "label": label,
        "mode": "independent",
        "device": device,
        "precision": precision,
        "workers": workers,
        "deals": deals,
        "games": total_games,
        "e2e_seconds": round(e2e_seconds, 2),
        "e2e_games_per_hour": round(total_games * 3600.0 / e2e_seconds, 1),
        "play_wall_seconds": round(play_wall_seconds, 2),
        "play_games_per_hour": round(total_games * 3600.0 / play_wall_seconds, 1),
        "worker_play_seconds": [round(r.play_seconds, 2) for r in worker_results],
        "mean_forward_share": round(
            sum(r.forward_seconds for r in worker_results)
            / sum(r.play_seconds for r in worker_results),
            3,
        ),
        "max_worker_rss_mb": round(max(r.max_rss_mb for r in worker_results), 1),
        "load_before": round(load_before[0], 2),
        "load_after": round(load_after[0], 2),
        "batching": batching_summary(all_rows),
        "replay_passed": True,
    }
    print(f"RESULT {label}: {json.dumps(result)}", flush=True)
    return result


def run_managed_arm(
    *,
    label: str,
    ckpt_path: Path,
    out: Path,
    device: str,
    precision: EvalPrecision,
    deals: int,
    slots: int,
    replay_workers: int,
) -> dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    os.environ["ETUDE_OUTPUT_DIR"] = str(out)
    os.environ["MANABOT_EVAL_DEVICE"] = device
    os.environ["OMP_NUM_THREADS"] = "1"
    ref = checkpoint_ref(ckpt_path, ARENA)
    matches = trophy_matches(ref, deals, precision)
    agents = agents_for(precision, max_batch=32)
    load_before = os.getloadavg()
    seconds, artifacts = run_managed(
        matches,
        out,
        agents=agents,
        precision=precision,
        slots=slots,
        replay_workers=replay_workers,
    )
    load_after = os.getloadavg()
    replay = replay_metrics(out, matches)
    metrics = managed_metrics(artifacts, deals=deals, seconds=seconds)
    result: dict[str, object] = {
        "label": label,
        "mode": "managed-etude-0.5.0",
        "device": device,
        "precision": precision,
        "deals": deals,
        "games": replay.games,
        "e2e_seconds": round(seconds, 2),
        "e2e_games_per_hour": round(replay.games * 3600.0 / seconds, 1),
        "load_before": round(load_before[0], 2),
        "load_after": round(load_after[0], 2),
        "managed": metrics,
        "replay_passed": replay.passed,
    }
    print(f"RESULT {label}: {json.dumps(result)}", flush=True)
    return result


def train(config: Config) -> None:
    import torch

    with track(clocks=("arms",), config=config) as run:
        device = "cuda" if torch.cuda.is_available() and not config.smoke_mode else "cpu"
        gpu_info = ""
        if device == "cuda":
            gpu_info = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).strip()
        print(
            f"HOST: cpu_count={os.cpu_count()} device={device} gpu={gpu_info!r}",
            flush=True,
        )

        inputs_dir = Path(os.environ.get("ETUDE_INPUTS_DIR", ""))
        w160_ckpt = inputs_dir / "w160l8.safetensors"
        if not w160_ckpt.is_file():
            w160_ckpt = Path(f"/Users/jack/.etude/cache/{CKPT_SHA256}-{CKPT_BYTES}")
        work = run.out / "work"
        work.mkdir(parents=True, exist_ok=True)
        w384_ckpt = work / "w384l8.safetensors"
        random_checkpoint(w384_ckpt, 384)
        _ = read_container(w160_ckpt)

        results: list[dict[str, object]] = []
        if config.smoke_mode:
            results.append(
                run_independent_arm(
                    label="smoke-w160-k1",
                    ckpt_path=w160_ckpt,
                    out=work / "smoke-w160-k1",
                    device="cpu",
                    precision="float32",
                    workers=1,
                    deals=config.deals,
                    slots=4,
                    replay_workers=1,
                )
            )
        else:
            arms: list[tuple[str, str, Path, EvalPrecision, int]] = [
                ("w384-bf16-k1", "ind", w384_ckpt, "bf16", 1),
                ("w384-bf16-k2", "ind", w384_ckpt, "bf16", 2),
                ("w384-bf16-k3", "ind", w384_ckpt, "bf16", 3),
                ("w384-bf16-k4", "ind", w384_ckpt, "bf16", 4),
                ("w384-bf16-managed", "managed", w384_ckpt, "bf16", 0),
                ("w160-f32-k1", "ind", w160_ckpt, "float32", 1),
                ("w160-f32-k2", "ind", w160_ckpt, "float32", 2),
                ("w160-f32-k4", "ind", w160_ckpt, "float32", 4),
                ("w160-f32-managed", "managed", w160_ckpt, "float32", 0),
            ]
            for step_idx, (label, kind, ckpt, prec, workers) in enumerate(arms, start=1):
                if kind == "ind":
                    res = run_independent_arm(
                        label=label,
                        ckpt_path=ckpt,
                        out=work / label,
                        device=device,
                        precision=prec,
                        workers=workers,
                        deals=config.deals,
                        slots=config.slots,
                        replay_workers=config.replay_workers,
                    )
                else:
                    res = run_managed_arm(
                        label=label,
                        ckpt_path=ckpt,
                        out=work / label,
                        device=device,
                        precision=prec,
                        deals=config.deals,
                        slots=config.slots,
                        replay_workers=config.replay_workers,
                    )
                results.append(res)
                run.log({"arms": step_idx, "e2e_gph": res["e2e_games_per_hour"]})
                (run.out / "l4_sweep.json").write_text(
                    json.dumps({"gpu": gpu_info, "cpus": os.cpu_count(), "results": results}, indent=2) + "\n"
                )
        (run.out / "l4_sweep.json").write_text(
            json.dumps({"gpu": gpu_info, "cpus": os.cpu_count(), "results": results}, indent=2) + "\n"
        )


def w160_input() -> Input:
    return Input(
        name="w160l8.safetensors",
        key="jobs/tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors",
        sha256=CKPT_SHA256,
        size_bytes=CKPT_BYTES,
        uri=LOCAL_CKPT_URI,
    )


def training_jobs(revision: str | None = None) -> list[TrainingJob]:
    return [
        TrainingJob(
            name="l4-eval-workers",
            train=train,
            config=Config(deals=128, slots=64, replay_workers=2),
            smoke=Config(deals=1, slots=4, replay_workers=1, smoke_mode=True),
            environment=(
                Variable(name="OMP_NUM_THREADS", value="1"),
                Variable(name="MKL_NUM_THREADS", value="1"),
            ),
            seeds=(1,),
            repo=str(trophies.ROOT),
            revision=revision,
            setup=machine_setup(" --extra evaluation --extra artifacts"),
            inputs=(trophies.corpus_input(), w160_input()),
            extras=("evaluation", "artifacts"),
            max_hours=0.75,
            max_usd=Decimal("2.00"),
            max_attempts=1,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[Any]:
    return []
