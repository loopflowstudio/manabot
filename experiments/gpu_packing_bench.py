"""GPU multi-slot packing and single-run scaling benchmark on standing tla-v3.

Measures steady-state aggregate throughput (games/hr, learner decisions/s),
per-slot speed, GPU/CPU utilization, memory footprint, and phase breakdowns
across concurrent slot counts and wider single-run batches on L4, L40S, and
A100 GPUs. Runs identically on Modal (via CLI) and RunPod (via Etude).
"""

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Literal

from etude.jobs import TrainingJob
from etude.report import Report, markdown_file
from etude.spec import Variable
from etude.train.tracking import track
import numpy as np
import psutil
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input
from manabot.training.panels import ML, PERF

type SuiteName = Literal[
    "l4",
    "l4_highcpu",
    "l40s",
    "l40s_highcpu",
    "a100",
    "pro6000",
    "scale",
    "scale_l4",
    "smoke",
]


@dataclass(frozen=True)
class ArmSpec:
    """One packing or single-run scaling configuration to benchmark."""

    name: str
    slots: int
    streams: int = 256
    rows: int = 512
    minibatch_rows: int = 256
    transitions: int = 64
    workers: int | None = None
    threads: int | None = None
    warmup_updates: int = 1
    measure_updates: int = 3
    seed: int = 68001


def suite_arms(suite: SuiteName) -> list[ArmSpec]:
    """Return the packing + single-run scaling arms for a hardware tier."""
    if suite == "smoke":
        return [
            ArmSpec(
                name="smoke-s1",
                slots=1,
                streams=4,
                rows=64,
                minibatch_rows=64,
                transitions=2,
                workers=1,
                threads=1,
                warmup_updates=1,
                measure_updates=1,
            )
        ]
    if suite == "scale":
        return [
            ArmSpec(
                "scale-s1-st256-mb256",
                slots=1,
                streams=256,
                rows=512,
                minibatch_rows=256,
                workers=4,
                threads=2,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st256-mb512",
                slots=1,
                streams=256,
                rows=512,
                minibatch_rows=512,
                workers=4,
                threads=2,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb256",
                slots=1,
                streams=512,
                rows=512,
                minibatch_rows=256,
                workers=8,
                threads=2,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                workers=8,
                threads=2,
                seed=68101,
            ),
        ]
    if suite == "scale_l4":
        return [
            ArmSpec(
                "scale-s1-st256-mb256",
                slots=1,
                streams=256,
                rows=512,
                minibatch_rows=256,
                workers=4,
                threads=2,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                workers=4,
                threads=2,
                seed=68101,
            ),
        ]
    if suite == "l4":
        return [
            ArmSpec("pack-s1", slots=1),
            ArmSpec("pack-s2", slots=2),
            ArmSpec("pack-s3", slots=3),
            ArmSpec("pack-s4", slots=4),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                seed=68101,
            ),
        ]
    if suite == "l4_highcpu":
        return [
            ArmSpec("pack-s2", slots=2),
            ArmSpec("pack-s3", slots=3),
            ArmSpec("pack-s4", slots=4),
            ArmSpec("pack-s6", slots=6),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                seed=68101,
            ),
        ]
    if suite == "l40s":
        return [
            ArmSpec("pack-s1", slots=1),
            ArmSpec("pack-s2", slots=2),
            ArmSpec("pack-s3", slots=3),
            ArmSpec("pack-s4", slots=4),
            ArmSpec("pack-s6", slots=6),
            ArmSpec(
                "scale-s1-st256-mb512",
                slots=1,
                streams=256,
                rows=512,
                minibatch_rows=512,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb256",
                slots=1,
                streams=512,
                rows=512,
                minibatch_rows=256,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                seed=68101,
            ),
        ]
    if suite == "l40s_highcpu":
        return [
            ArmSpec("pack-s2", slots=2),
            ArmSpec("pack-s4", slots=4),
            ArmSpec("pack-s6", slots=6),
            ArmSpec("pack-s8", slots=8),
            ArmSpec(
                "scale-s1-st256-mb512",
                slots=1,
                streams=256,
                rows=512,
                minibatch_rows=512,
                seed=68101,
            ),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                seed=68101,
            ),
        ]
    if suite == "pro6000":
        return [
            ArmSpec("pack-s1", slots=1, measure_updates=2),
            ArmSpec("pack-s2", slots=2, measure_updates=2),
            ArmSpec("pack-s4", slots=4, measure_updates=2),
            ArmSpec("pack-s6", slots=6, measure_updates=2),
            ArmSpec("pack-s8", slots=8, measure_updates=2),
            ArmSpec("pack-s10", slots=10, measure_updates=2),
            ArmSpec("pack-s12", slots=12, measure_updates=2),
            ArmSpec(
                "scale-s1-st512-mb512",
                slots=1,
                streams=512,
                rows=1024,
                minibatch_rows=512,
                measure_updates=2,
                seed=68101,
            ),
        ]
    # a100 (40GB or 80GB)
    return [
        ArmSpec("pack-s1", slots=1),
        ArmSpec("pack-s2", slots=2),
        ArmSpec("pack-s4", slots=4),
        ArmSpec("pack-s6", slots=6),
        ArmSpec("pack-s8", slots=8),
        ArmSpec(
            "scale-s1-st256-mb512",
            slots=1,
            streams=256,
            rows=512,
            minibatch_rows=512,
            seed=68101,
        ),
        ArmSpec(
            "scale-s1-st512-mb256",
            slots=1,
            streams=512,
            rows=512,
            minibatch_rows=256,
            seed=68101,
        ),
        ArmSpec(
            "scale-s1-st512-mb512",
            slots=1,
            streams=512,
            rows=1024,
            minibatch_rows=512,
            seed=68101,
        ),
    ]


# ---------------------------------------------------------------------------
# Hardware & cgroup inspection


def _cgroup_cpu_quota() -> float | None:
    """Effective logical CPUs from Linux cgroup v2 or v1, if throttled."""
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.exists():
        parts = v2.read_text().strip().split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return quota / period
            except ValueError:
                pass
    v1_quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    v1_period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if v1_quota.exists() and v1_period.exists():
        try:
            quota = int(v1_quota.read_text().strip())
            period = int(v1_period.read_text().strip())
            if quota > 0 and period > 0:
                return quota / period
        except ValueError:
            pass
    return None


def _cgroup_memory_gib() -> float | None:
    """Effective container memory limit in GiB from cgroup v2 or v1."""
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if path.exists():
            raw = path.read_text().strip()
            if raw != "max":
                try:
                    value = int(raw)
                    # Unbounded cgroup v1 reports ~2^63.
                    if 0 < value < (1 << 50):
                        return value / (1024**3)
                except ValueError:
                    pass
    return None


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def _nvidia_smi_info() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "gpu_name": parts[0] if len(parts) > 0 else "unknown",
                "gpu_vram_mib": parts[1] if len(parts) > 1 else "0",
                "driver_version": parts[2] if len(parts) > 2 else "unknown",
                "pcie_gen": parts[3] if len(parts) > 3 else "unknown",
            }
    except Exception:
        pass
    return {}


def probe_hardware() -> dict[str, object]:
    host_vcpus = os.cpu_count() or 1
    cg_cpus = _cgroup_cpu_quota()
    effective_vcpus = (
        min(float(host_vcpus), cg_cpus) if cg_cpus is not None else float(host_vcpus)
    )
    host_ram_gib = psutil.virtual_memory().total / (1024**3)
    cg_ram_gib = _cgroup_memory_gib()
    effective_ram_gib = (
        min(host_ram_gib, cg_ram_gib) if cg_ram_gib is not None else host_ram_gib
    )
    info: dict[str, object] = {
        "cpu_model": _cpu_model(),
        "host_vcpus": host_vcpus,
        "cgroup_vcpus": round(cg_cpus, 2) if cg_cpus is not None else None,
        "effective_vcpus": round(effective_vcpus, 2),
        "host_ram_gib": round(host_ram_gib, 2),
        "cgroup_ram_gib": round(cg_ram_gib, 2) if cg_ram_gib is not None else None,
        "effective_ram_gib": round(effective_ram_gib, 2),
        **_nvidia_smi_info(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gib"] = round(props.total_memory / (1024**3), 2)
            info["gpu_sm_count"] = props.multi_processor_count
    except Exception as exc:
        info["torch_probe_error"] = str(exc)
    return info


def smart_cpu_sizing(
    effective_vcpus: float, slots: int, streams: int
) -> tuple[int, int]:
    """Choose per-slot (workers, threads) to avoid CPU oversubscription."""
    per_slot = max(1.0, effective_vcpus / max(1, slots))
    if slots == 1 and streams >= 512:
        workers = max(4, min(8, int(effective_vcpus // 2) or 4))
    else:
        workers = max(1, min(4, int(per_slot)))
    threads = 2 if per_slot >= 6.0 else 1
    return workers, threads


# ---------------------------------------------------------------------------
# Background nvidia-smi GPU sampler


class GpuMonitor:
    """Sample whole-GPU utilization, memory, and power at 1 Hz."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.samples:
            return {}
        return {
            "gpu_util_mean_pct": round(
                float(np.mean([s["gpu_util"] for s in self.samples])), 2
            ),
            "gpu_util_p90_pct": round(
                float(np.percentile([s["gpu_util"] for s in self.samples], 90)), 2
            ),
            "mem_util_mean_pct": round(
                float(np.mean([s["mem_util"] for s in self.samples])), 2
            ),
            "gpu_mem_peak_mib": round(
                float(max(s["mem_used"] for s in self.samples)), 1
            ),
            "gpu_power_mean_w": round(
                float(np.mean([s["power_w"] for s in self.samples])), 1
            ),
            "gpu_samples": float(len(self.samples)),
        }

    def _loop(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=5).strip()
                if out:
                    parts = [p.strip() for p in out.splitlines()[0].split(",")]
                    self.samples.append(
                        {
                            "gpu_util": float(parts[0]),
                            "mem_util": float(parts[1]),
                            "mem_used": float(parts[2]),
                            "power_w": float(parts[3])
                            if parts[3] not in ("N/A", "[N/A]")
                            else 0.0,
                        }
                    )
            except Exception:
                pass
            self._stop.wait(1.0)


# ---------------------------------------------------------------------------
# Child worker process (one training slot)


def _slot_worker(
    slot_idx: int,
    arm: ArmSpec,
    workers: int,
    threads: int,
    device: Literal["cpu", "cuda"],
    seed: int,
    barrier: Any,
    all_done: Any,
    result_queue: Any,
) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    try:
        import torch

        torch.set_num_threads(threads)
        from manabot.backends.torch.runtime import admit_execution
        from manabot.training.loops.self_play import (
            MINIBATCH_SEED,
            Counts,
            FreshRun,
            admit_policies,
            admitted_setup,
            create,
            device_settings,
            learner_digest,
            self_play_games,
            step,
            write_run_record,
        )

        cfg = tla_trophy.Config(
            device=device,
            updates=arm.warmup_updates + arm.measure_updates,
            checkpoint_every=10_000,
            streams=arm.streams,
            workers=workers,
            threads=threads,
            rows=arm.rows,
        )
        sp = tla_trophy.settings(cfg)
        sp = sp.model_copy(
            update={
                "transitions": arm.transitions,
                "learning": sp.learning.model_copy(
                    update={"minibatch_rows": arm.minibatch_rows}
                ),
            }
        )
        admit_execution(sp.device)

        with tempfile.TemporaryDirectory(prefix=f"pack_s{slot_idx}_") as tmp:
            out = Path(tmp)
            run = FreshRun(out, seed)
            counts = Counts()
            with (
                device_settings(sp),
                admit_policies(sp, out=out) as policies,
            ):
                loading = policies.loading_settings(sp)
                digest = learner_digest(sp, policies=policies)
                learner, ema = create(loading, seed=seed)
                setup = admitted_setup(sp, learner.agent, policies.references())
                rng = np.random.default_rng(seed + MINIBATCH_SEED)
                with self_play_games(sp, run, counts) as collector:
                    write_run_record(
                        sp,
                        run,
                        collector,
                        policies=policies,
                        setup=setup,
                        settings_digest=digest,
                        start_update=0,
                        target_updates=arm.warmup_updates + arm.measure_updates,
                    )

                    def run_one_update() -> dict[str, object]:
                        prev_games = counts.games
                        prev_trans = counts.learner_transitions
                        prev_env = counts.environment_decisions
                        t0 = time.perf_counter()
                        row = step(
                            sp,
                            learner,
                            ema,
                            collector,
                            counts,
                            rng,
                            out=out,
                            settings_digest=digest,
                        )
                        t1 = time.perf_counter()
                        phases = {
                            k: float(v)
                            for k, v in row.items()
                            if k.startswith("time/") and isinstance(v, (int, float))
                        }
                        return {
                            "update": counts.updates,
                            "t_start": t0,
                            "t_end": t1,
                            "wall_s": t1 - t0,
                            "games": counts.games - prev_games,
                            "learner_transitions": counts.learner_transitions
                            - prev_trans,
                            "env_decisions": counts.environment_decisions - prev_env,
                            "rss_bytes": int(row.get("coordinates/rss_bytes", 0)),
                            "vram_peak_bytes": int(
                                row.get("coordinates/vram_peak_bytes", 0)
                            ),
                            "cuda_alloc_peak_bytes": int(
                                row.get("cuda/max_memory_allocated_bytes", 0)
                            ),
                            "rejected_steps": int(
                                row.get("numerical/rejected_steps", 0)
                            ),
                            "nonfinite_count": int(
                                row.get("numerical/nonfinite_count", 0)
                            ),
                            "log_ratio_sel_max": float(
                                row.get(
                                    "numerical/behavior_log_ratio_selected_abs_max", 0.0
                                )
                            ),
                            "phases": phases,
                        }

                    # Warmup updates before barrier so all slots start steady-state together.
                    warmup_rows = [run_one_update() for _ in range(arm.warmup_updates)]
                    barrier.wait(timeout=900)
                    t_barrier = time.perf_counter()
                    measured_rows = [
                        run_one_update() for _ in range(arm.measure_updates)
                    ]
                    result_queue.put(
                        {
                            "status": "ok",
                            "slot": slot_idx,
                            "seed": seed,
                            "t_barrier": t_barrier,
                            "warmup": warmup_rows,
                            "measured": measured_rows,
                        }
                    )
                    # Maintain full N-slot contention until every sibling finishes its measured window.
                    while not all_done.is_set():
                        run_one_update()
    except BaseException as exc:
        result_queue.put(
            {
                "status": "error",
                "slot": slot_idx,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        try:
            barrier.abort()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Arm orchestrator


def run_arm(
    arm: ArmSpec,
    *,
    effective_vcpus: float,
    device: Literal["cpu", "cuda"] = "cuda",
    base_seed: int | None = None,
) -> dict[str, object]:
    """Run one packing or scaling arm across `arm.slots` concurrent processes."""
    auto_w, auto_t = smart_cpu_sizing(effective_vcpus, arm.slots, arm.streams)
    workers = arm.workers if arm.workers is not None else auto_w
    threads = arm.threads if arm.threads is not None else auto_t

    print(
        f"[arm] {arm.name}: slots={arm.slots} workers={workers} threads={threads} "
        f"streams={arm.streams} rows={arm.rows} mb={arm.minibatch_rows} "
        f"(warmup={arm.warmup_updates}, measure={arm.measure_updates})",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(arm.slots)
    all_done = ctx.Event()
    queue: mp.Queue = ctx.Queue()

    effective_seed = arm.seed if base_seed is None else base_seed
    procs = [
        ctx.Process(
            target=_slot_worker,
            args=(
                idx,
                arm,
                workers,
                threads,
                device,
                effective_seed + idx,
                barrier,
                all_done,
                queue,
            ),
            daemon=True,
        )
        for idx in range(arm.slots)
    ]

    monitor = GpuMonitor() if device == "cuda" else None
    t_arm_start = time.perf_counter()
    for p in procs:
        p.start()
    if monitor is not None:
        monitor.start()

    slot_results: list[dict[str, object]] = []
    errors: list[str] = []
    deadline = time.perf_counter() + 2400.0  # 40 min hard safety cap per arm

    try:
        while len(slot_results) < arm.slots and not errors:
            if time.perf_counter() > deadline:
                errors.append("arm timeout after 2400s")
                break
            try:
                msg = queue.get(timeout=2.0)
                if msg.get("status") == "ok":
                    slot_results.append(msg)
                else:
                    errors.append(f"slot {msg.get('slot')}: {msg.get('error')}")
            except Exception:
                # Check for dead worker (e.g., SIGKILL from Linux OOM killer).
                for idx, p in enumerate(procs):
                    if not p.is_alive() and p.exitcode not in (None, 0):
                        if not any(r.get("slot") == idx for r in slot_results):
                            errors.append(f"slot {idx} died with exitcode {p.exitcode}")
    finally:
        all_done.set()
        gpu_stats = monitor.stop() if monitor is not None else {}
        # Terminate siblings cleanly without waiting for extra contention updates to finish.
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)

    total_arm_wall = time.perf_counter() - t_arm_start
    if errors:
        print(f"[arm] {arm.name} FAILED: {errors}", flush=True)
        return {
            "arm": asdict(arm),
            "workers": workers,
            "threads": threads,
            "status": "error",
            "errors": errors,
            "gpu_monitor": gpu_stats,
            "total_arm_wall_s": round(total_arm_wall, 2),
        }

    # Aggregate steady-state metrics across all slots' measured updates.
    # Each slot completed `measure_updates` updates under full N-slot contention.
    per_slot_wall = []
    per_slot_games_hr = []
    per_slot_trans_s = []
    per_slot_env_s = []
    per_slot_upd_s = []
    all_measured = []
    t_starts = []
    t_ends = []

    for sr in slot_results:
        rows = sr["measured"]
        all_measured.extend(rows)
        slot_wall = sum(r["wall_s"] for r in rows)
        slot_games = sum(r["games"] for r in rows)
        slot_trans = sum(r["learner_transitions"] for r in rows)
        slot_env = sum(r["env_decisions"] for r in rows)
        per_slot_wall.append(slot_wall)
        per_slot_upd_s.append(slot_wall / len(rows))
        per_slot_games_hr.append(slot_games * 3600.0 / slot_wall)
        per_slot_trans_s.append(slot_trans / slot_wall)
        per_slot_env_s.append(slot_env / slot_wall)
        t_starts.append(rows[0]["t_start"])
        t_ends.append(rows[-1]["t_end"])

    # Sum of per-slot steady-state rates equals exact aggregate steady-state throughput
    # because every slot experienced full N-slot contention throughout its measured updates.
    agg_games_hr = float(sum(per_slot_games_hr))
    agg_trans_s = float(sum(per_slot_trans_s))
    agg_env_s = float(sum(per_slot_env_s))
    agg_updates_hr = float(sum(3600.0 / s for s in per_slot_upd_s))

    # Mean phase breakdown per update across all measured rows.
    phase_keys = sorted({k for r in all_measured for k in r["phases"]})
    mean_phases = {
        k: round(float(np.mean([r["phases"].get(k, 0.0) for r in all_measured])), 3)
        for k in phase_keys
    }

    summary = {
        "arm": asdict(arm),
        "workers": workers,
        "threads": threads,
        "status": "ok",
        "total_arm_wall_s": round(total_arm_wall, 2),
        "measured_wall_span_s": round(max(t_ends) - min(t_starts), 2),
        "per_slot_s_per_update_mean": round(float(np.mean(per_slot_upd_s)), 2),
        "per_slot_s_per_update_min": round(float(np.min(per_slot_upd_s)), 2),
        "per_slot_s_per_update_max": round(float(np.max(per_slot_upd_s)), 2),
        "per_slot_games_per_hour": round(float(np.mean(per_slot_games_hr)), 1),
        "agg_games_per_hour": round(agg_games_hr, 1),
        "agg_decisions_per_sec": round(agg_trans_s, 1),
        "agg_env_decisions_per_sec": round(agg_env_s, 1),
        "agg_updates_per_hour": round(agg_updates_hr, 2),
        "games_per_update_mean": round(
            float(np.mean([r["games"] for r in all_measured])), 1
        ),
        "decisions_per_update_mean": round(
            float(np.mean([r["learner_transitions"] for r in all_measured])), 1
        ),
        "per_slot_vram_peak_gib": round(
            max(r["vram_peak_bytes"] for r in all_measured) / (1024**3), 2
        ),
        "per_slot_rss_peak_gib": round(
            max(r["rss_bytes"] for r in all_measured) / (1024**3), 2
        ),
        "rejected_steps": int(sum(r["rejected_steps"] for r in all_measured)),
        "nonfinite_count": int(sum(r["nonfinite_count"] for r in all_measured)),
        "log_ratio_sel_max": round(
            max(r["log_ratio_sel_max"] for r in all_measured), 5
        ),
        "phases_mean_s": mean_phases,
        "gpu_monitor": gpu_stats,
    }
    print(
        f"[arm] {arm.name} OK: {summary['per_slot_s_per_update_mean']}s/upd | "
        f"agg {summary['agg_games_per_hour']:.0f} g/h | "
        f"agg {summary['agg_decisions_per_sec']:.0f} dec/s | "
        f"vram/slot {summary['per_slot_vram_peak_gib']}G | "
        f"rss/slot {summary['per_slot_rss_peak_gib']}G | "
        f"gpu {gpu_stats.get('gpu_util_mean_pct', 0):.0f}% "
        f"({gpu_stats.get('gpu_mem_peak_mib', 0):.0f} MiB)",
        flush=True,
    )
    return summary


def run_suite(
    suite: SuiteName,
    *,
    provider: str = "local",
    label: str | None = None,
    device: Literal["cpu", "cuda"] = "cuda",
    out_path: Path | None = None,
) -> dict[str, object]:
    """Run every arm in `suite` sequentially on one host, writing incremental JSON."""
    hw = probe_hardware()
    effective_vcpus = float(hw.get("effective_vcpus", 1.0))
    print(f"[bench] provider={provider} suite={suite} hw={json.dumps(hw)}", flush=True)

    arms = suite_arms(suite)
    results: list[dict[str, object]] = []
    payload: dict[str, object] = {
        "provider": provider,
        "label": label or f"{provider}-{suite}",
        "suite": suite,
        "recipe": tla_trophy.RECIPE_VERSION,
        "hardware": hw,
        "arms": results,
    }

    pack_failed_slots: int | None = None
    for arm in arms:
        # If a smaller multi-slot pack already failed (OOM), skip even higher slot counts.
        if (
            arm.name.startswith("pack-")
            and pack_failed_slots is not None
            and arm.slots > pack_failed_slots
        ):
            results.append(
                {
                    "arm": asdict(arm),
                    "status": "skipped",
                    "reason": f"skipped after pack failure at slots={pack_failed_slots}",
                }
            )
            continue
        res = run_arm(arm, effective_vcpus=effective_vcpus, device=device)
        results.append(res)
        if arm.name.startswith("pack-") and res["status"] != "ok":
            pack_failed_slots = arm.slots
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2))

    return payload


# ---------------------------------------------------------------------------
# Etude experiment interface (used for RunPod)


class BenchConfig(BaseModel):
    suite: Literal[
        "l4",
        "l4_highcpu",
        "l40s",
        "l40s_highcpu",
        "a100",
        "pro6000",
        "scale",
        "scale_l4",
        "smoke",
    ] = "l4"
    provider: str = "runpod"
    device: Literal["cpu", "cuda"] = "cuda"
    label: str = "runpod-bench"


def train(config: BenchConfig) -> None:
    with track(config=config) as run:
        out_file = run.out / "bench_results.json"
        payload = run_suite(
            config.suite,
            provider=config.provider,
            label=config.label,
            device=config.device,
            out_path=out_file,
        )
        for idx, arm_res in enumerate(payload["arms"], start=1):
            if arm_res.get("status") == "ok":
                run.log(
                    {
                        "arm/slots": arm_res["arm"]["slots"],
                        "arm/streams": arm_res["arm"]["streams"],
                        "arm/minibatch_rows": arm_res["arm"]["minibatch_rows"],
                        "throughput/agg_games_per_hour": arm_res["agg_games_per_hour"],
                        "throughput/agg_decisions_per_sec": arm_res[
                            "agg_decisions_per_sec"
                        ],
                        "throughput/per_slot_s_per_update": arm_res[
                            "per_slot_s_per_update_mean"
                        ],
                        "memory/per_slot_vram_peak_gib": arm_res[
                            "per_slot_vram_peak_gib"
                        ],
                        "memory/per_slot_rss_peak_gib": arm_res[
                            "per_slot_rss_peak_gib"
                        ],
                    },
                    updates=idx,
                )
        print("\n=== BENCH_RESULTS_JSON_START ===", flush=True)
        print(json.dumps(payload), flush=True)
        print("=== BENCH_RESULTS_JSON_END ===", flush=True)


def _job(
    name: str,
    suite: SuiteName,
    *,
    max_hours: float,
    max_usd: str,
    revision: str | None = None,
) -> TrainingJob[BenchConfig]:
    return TrainingJob(
        name=name,
        train=train,
        config=BenchConfig(suite=suite, provider="runpod", device="cuda", label=name),
        smoke=BenchConfig(suite="smoke", provider="local", device="cpu", label="smoke"),
        environment=(
            Variable(name="OMP_NUM_THREADS", value="2"),
            Variable(name="MKL_NUM_THREADS", value="2"),
        ),
        seeds=(68001,),
        repo=str(ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts"),
        inputs=(corpus_input(),),
        extras=("artifacts",),
        max_hours=max_hours,
        max_usd=Decimal(max_usd),
        max_attempts=1,
    )


def training_jobs(revision: str | None = None) -> list[TrainingJob[BenchConfig]]:
    return [
        _job("runpod-l4", "l4", max_hours=1.5, max_usd="2.00", revision=revision),
        _job("runpod-l40s", "l40s", max_hours=1.5, max_usd="3.50", revision=revision),
        _job("runpod-a100", "a100", max_hours=1.5, max_usd="5.00", revision=revision),
        _job(
            "runpod-pro6000",
            "pro6000",
            max_hours=1.25,
            max_usd="4.75",
            revision=revision,
        ),
    ]


def report() -> Report:
    return Report(
        title="Packing TLA self-play on RunPod and Modal",
        summary=(
            "Six runs on a RunPod L40S returned 49,483 games per dollar, while "
            "eight on an RTX PRO 6000 delivered 118,773 games per hour."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("throughput", "training", "gpu-packing", "cost"),
        revisit=(
            "Model or recipe changes alter peak memory or the collection-to-learning split.",
            "Rental rates or host CPU allocations change the preferred slot count.",
        ),
        body=markdown_file("reports/gpu_packing_bench.md"),
        perf=PERF,
        ml=ML,
    )


# ---------------------------------------------------------------------------
# CLI entrypoint (used by Modal and local smoke checks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GPU packing throughput benchmark")
    parser.add_argument(
        "--suite",
        choices=(
            "l4",
            "l4_highcpu",
            "l40s",
            "l40s_highcpu",
            "a100",
            "pro6000",
            "scale",
            "scale_l4",
            "smoke",
        ),
        default="l4",
    )
    parser.add_argument("--provider", default="local")
    parser.add_argument("--label", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    run_suite(
        args.suite,
        provider=args.provider,
        label=args.label,
        device=args.device,
        out_path=args.out,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
