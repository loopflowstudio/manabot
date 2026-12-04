#!/usr/bin/env python3
"""Measure a few self-play loop updates on this machine.

`--recipe module:function` returns SelfPlay settings without arguments; the
Elemental builder is the default. Regime JSON and TrainingRun receipts are no
longer supported. `--json` writes per-update rows and a summary. Each reading
is a fresh local Etude run in a temporary home, with its ordinary rows read
before cleanup.
CUDA counts cover the entire run and change timing. Compare matched workloads
on the same machine; CPU timings do not establish CUDA throughput.

    uv run python scripts/bench_training_update.py --streams 4 --updates 2
"""

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TypedDict, cast
import warnings

from etude.train.read import read
from etude.train.tracking import track
from pydantic import BaseModel, Field

from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play

RECIPE = "manabot.recipes.builders:elemental_self_play"
MODULE = "scripts.bench_training_update"
_LAUNCHES = frozenset({"cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"})


class Summary(TypedDict):
    seconds_per_update: float
    decisions_per_update: float
    games_per_update: float
    phase_microseconds_per_decision: dict[str, float]


class Measurement(TypedDict):
    recipe_settings: dict[str, object]
    seed: int
    rows: list[dict[str, object]]
    summary: Summary


def load_recipe(spec: str) -> SelfPlay:
    """Load an ordinary zero-argument settings builder, validating its result."""
    module, name = spec.split(":", 1)
    declare = cast(
        Callable[[], SelfPlay], getattr(importlib.import_module(module), name)
    )
    return SelfPlay.model_validate(declare())


class BenchmarkConfig(BaseModel):
    settings: SelfPlay
    updates: int = Field(ge=1)
    cuda_counts: Path | None = None


def train(config: BenchmarkConfig) -> None:
    """A real Etude run for one reading; profiles only the learning workload."""
    with track(clocks=CLOCKS, config=config) as run:
        with _cuda_counts(config.cuda_counts) if config.cuda_counts else nullcontext():
            self_play(config.settings, run, updates=config.updates)


@contextmanager
def _cuda_counts(out: Path) -> Iterator[None]:
    """Count kernel launches and synchronizing calls inside the block."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    if not torch.cuda.is_available():
        raise SystemExit("--cuda-counts needs CUDA")
    syncs = 0
    shown = warnings.showwarning

    def count(message: Warning | str, *args: object, **kwargs: object) -> None:
        nonlocal syncs
        if "synchroniz" in str(message):
            syncs += 1
            return
        shown(message, *args, **kwargs)  # type: ignore[arg-type]

    # catch_warnings restores the filters and `showwarning` on exit.
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = count  # type: ignore[assignment]
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as trace:
                yield
        finally:
            torch.cuda.set_sync_debug_mode("default")
    launches = sum(e.count for e in trace.key_averages() if e.key in _LAUNCHES)
    out.write_text(json.dumps({"kernel_launches": launches, "synchronizations": syncs}))


def measure(
    settings: SelfPlay, *, seed: int, updates: int, cuda_counts: Path | None = None
) -> Measurement:
    return measure_run(
        BenchmarkConfig(settings=settings, updates=updates, cuda_counts=cuda_counts),
        train,
        seed=seed,
    )


def measure_run[C: BenchmarkConfig](
    config: C, entrypoint: Callable[[C], None], *, seed: int, timeout: float = 240
) -> Measurement:
    """Read rows from a fresh local Etude run before cleaning its temporary files."""
    settings, updates = config.settings, config.updates
    config_type = type(config)
    config_module = (
        MODULE if config_type.__module__ == "__main__" else config_type.__module__
    )
    train_module = (
        MODULE if entrypoint.__module__ == "__main__" else entrypoint.__module__
    )
    with TemporaryDirectory(prefix="manabot-update-") as temporary:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("ETUDE_")
            or key in {"ETUDE_COMMIT", "ETUDE_SOURCE_DIR"}
        }
        env["ETUDE_HOME"] = temporary
        recipe = Path(temporary) / "measurement.py"
        recipe.write_text(
            "from etude.jobs import TrainingJob\n"
            f"from {config_module} import {config_type.__name__} as Config\n"
            f"from {train_module} import {entrypoint.__name__} as train\n\n"
            "def training_jobs() -> list[TrainingJob]:\n"
            "    return [TrainingJob(name='measurement', train=train, "
            "config=Config.model_validate_json("
            f"{config.model_dump_json()!r}), seeds=({seed},))]\n"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "etude",
                "train",
                str(recipe),
            ],
            env=env,
            check=True,
            timeout=timeout,
            stdout=sys.stderr,
        )
        recorded = read(
            Path(temporary) / "track",
            "measurement",
            f"measurement@{seed}",
        )
        rows: list[dict[str, object]] = [{} for _ in range(updates)]
        for metric in recorded.metrics():
            points = recorded.points(metric, "updates")
            # Diagnostics may be sampled on only some updates. Join by clock,
            # preserving absence rather than shifting values to another row.
            for update, value in zip(points.x, points.y, strict=True):
                if 1 <= update <= updates:
                    rows[int(update) - 1][metric] = float(value)
    for index, row in enumerate(rows, 1):
        row["updates"] = index
        row["training_seconds"] = row["coordinates/training_seconds"]
    last = rows[-1]
    decisions = int(cast(int, last["coordinates/environment_decisions"]))
    phases = {
        key: sum(float(cast(float, row.get(key, 0))) for row in rows)
        for key in {key for row in rows for key in row if key.startswith("time/")}
    }
    return {
        "recipe_settings": settings.model_dump(mode="json"),
        "seed": seed,
        "rows": rows,
        "summary": {
            "seconds_per_update": float(cast(float, last["training_seconds"]))
            / updates,
            "decisions_per_update": decisions / updates,
            "games_per_update": int(cast(int, last["coordinates/games"])) / updates,
            "phase_microseconds_per_decision": {
                key: seconds * 1e6 / decisions
                for key, seconds in sorted(phases.items())
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recipe", default=RECIPE)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--streams", type=int, default=256)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=25201)
    parser.add_argument("--max-facts", type=int)
    parser.add_argument("--pretrained", type=Path, help="warm-start policy path")
    parser.add_argument(
        "--batch-closure",
        choices=("complete-games", "exact-quota"),
        help="override SelfPlay.batch_closure",
    )
    parser.add_argument("--transitions", type=int, help="override SelfPlay.transitions")
    parser.add_argument("--workers", type=int, help="override SelfPlay.workers")
    parser.add_argument("--json", type=Path, help="write update rows and summary")
    parser.add_argument("--cuda-counts", type=Path, help="write CUDA launch counts")
    args = parser.parse_args()
    settings = load_recipe(args.recipe)
    values = settings.model_dump()
    values.update(streams=args.streams, device=args.device)
    if args.max_facts is not None:
        values["observation"]["max_facts"] = args.max_facts
    if args.pretrained is not None:
        values["pretrained"] = str(args.pretrained.resolve())
    if args.batch_closure is not None:
        values["batch_closure"] = args.batch_closure
        if (
            args.batch_closure == "exact-quota"
            and values.get("game_errors") is not None
        ):
            values["game_errors"]["recover_capacity"] = True
    if args.transitions is not None:
        values["transitions"] = args.transitions
    if args.workers is not None:
        values["workers"] = args.workers
    settings = SelfPlay.model_validate(values)
    result = measure(
        settings, seed=args.seed, updates=args.updates, cuda_counts=args.cuda_counts
    )
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
