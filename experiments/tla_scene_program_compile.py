"""Time compiled Scene program encoding against the board-only compiled baseline.

Each reading is a fresh process running self-play on CUDA BF16. The Scene
arms differ only in where `encode_program_tokens` is compiled. A stabilized
v11 reference runs on the same host. Block two inherits only MegaCache from
block one, never the Inductor or Triton cache directories.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

from etude import Resources
from etude.eval.source import source_commit
from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from experiments import tla_frontier as frontier
from manabot.experiment.setup import machine_setup
from manabot.recipes.tla_trophy import stabilized_w384l8
from scripts.bench_training_update import BenchmarkConfig, UpdateRow, measure_run

if TYPE_CHECKING:
    from manabot.backends.torch.scene_policy import ScenePolicy

SEEDS = (61001, 61002)
type ProgramArm = Literal["board-only", "collection", "collection+learner", "v11"]
SHAPES = {"w256l8-p4": (256, 4), "w384l8-p6": (384, 6)}
ARM_ORDER: tuple[ProgramArm, ...] = ("board-only", "collection", "collection+learner")
_PYTEST = "uv run --no-sync --with pytest==9.0.2 python -m pytest -q --tb=short -p no:cacheprovider "
GATE_A = (
    _PYTEST + "tests/model/test_scene_compile.py -k compiled\n"
    "gate_a_model=$?\n" + _PYTEST + "tests/training/test_scene_self_play.py "
    "-k 'stabilized_scene_collection_learner_parity or blackwell_scene_study_parity "
    "or train_mode_collection_and_learner_agree or training_sizes'\n"
    "gate_a_training=$?\n"
    "test $gate_a_model -eq 0 -a $gate_a_training -eq 0\n"
)


class ProbeConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = 6


class ReplayConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


class Reading(BenchmarkConfig):
    shape: str
    arm: ProgramArm


@dataclass(frozen=True)
class Slot:
    shape: str
    arm: ProgramArm
    block: int


def slots(config: ProbeConfig) -> Iterator[Slot]:
    if config.device == "cpu":
        yield Slot("w256l8-p4", "collection+learner", 1)
        return
    forward = [(shape, arm) for shape in SHAPES for arm in ARM_ORDER]
    forward.append(("w384l8", "v11"))
    for block, order in enumerate((forward, forward[::-1]), 1):
        for shape, arm in order:
            yield Slot(shape, arm, block)


def reading(config: ProbeConfig, slot: Slot) -> Reading:
    from manabot.scene.config import SceneConfig

    smoke = config.device == "cpu"
    settings = frontier.settings(
        frontier.FrontierConfig(
            size=frontier.SMALL,
            updates=config.updates,
            device=config.device,
            streams=2 if smoke else 16,
            workers=1 if smoke else 4,
            policy_input="v11" if slot.arm == "v11" else "scene",
            checkpoint_every=config.updates,
            checkpoint_weights="raw",
            unreadable_threshold=0.01,
        ),
        compare_inputs=True,
    )
    if slot.arm == "v11":
        settings.model = stabilized_w384l8()
    else:
        width, depth = SHAPES[slot.shape]
        settings.scene = SceneConfig(
            width,
            4 if width == 256 else 6,
            8,
            encoder="transformer",
            program_depth=depth,
        )
    return Reading(
        settings=settings, updates=config.updates, shape=slot.shape, arm=slot.arm
    )


def run_reading(config: Reading) -> None:
    import torch
    from torch._dynamo.utils import counters

    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.loops import self_play as execution

    original = ScenePolicy._run_compiled_program_tokens
    original_collect = execution.collect
    original_step = execution.step
    u1_collection: dict[str, int] = {}

    def gated(self: ScenePolicy, table, schedule):  # type: ignore[no-untyped-def]
        learner_pass = torch.is_grad_enabled()
        eager = config.arm == "board-only" or (
            config.arm == "collection" and learner_pass
        )
        if not eager:
            return original(self, table, schedule)
        return self._encode_jagged_program_tokens(
            table.words,
            table.numbers,
            schedule.gather,
            schedule.offsets,
            schedule.positions,
            max(schedule.lengths),
        )

    def collect(*args, **kwargs):  # type: ignore[no-untyped-def]
        if u1_collection:
            return original_collect(*args, **kwargs)
        before = counters["inductor"].copy()
        result = original_collect(*args, **kwargs)
        for status in ("hit", "miss", "bypass"):
            key = f"fxgraph_cache_{status}"
            u1_collection[key] = counters["inductor"][key] - before[key]
        return result

    def step(*args, **kwargs):  # type: ignore[no-untyped-def]
        first = not u1_collection
        result = original_step(*args, **kwargs)
        if first:
            result["u1_collection_compile"] = u1_collection
        return result

    with ExitStack() as stack:
        if config.settings.device == "cuda":
            stack.enter_context(patch.object(execution, "collect", collect))
            stack.enter_context(patch.object(execution, "step", step))
            if config.arm != "v11":
                stack.enter_context(
                    patch.object(ScenePolicy, "_run_compiled_program_tokens", gated)
                )
        with track(clocks=execution.CLOCKS, config=config) as run:
            execution.self_play(config.settings, run, updates=config.updates)


def summarize(rows: list[UpdateRow]) -> dict[str, object]:
    warm = rows[2:] if len(rows) > 3 else rows[1:]
    phases = sorted({k for r in warm for k in r if k.startswith("time/")})
    return {
        "u1_active_s": rows[0]["time/collection"] + rows[0]["time/learning"],
        "u1_collection_s": rows[0]["time/collection"],
        "u1_collection_compile": {
            key.removeprefix("u1_collection_compile/"): int(value)
            for key, value in rows[0].items()
            if key.startswith("u1_collection_compile/")
        },
        "active_ms_per_row": median(
            1000 * (r["time/collection"] + r["time/learning"]) / r["rows"] for r in warm
        )
        if warm
        else None,
        "phase_ms_per_row": {
            k: median(1000 * r[k] / r["rows"] for r in warm if k in r) for k in phases
        }
        if warm
        else {},
        "nonfinite": sum(int(r.get("numerical/nonfinite_count", 0)) for r in rows),
        "rejected_steps": sum(int(r.get("numerical/rejected_steps", 0)) for r in rows),
    }


def train_probe(config: ProbeConfig) -> None:
    import torch

    receipt: dict[str, object] = {
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name() if config.device == "cuda" else "cpu",
        "source_commit": source_commit([__file__]),
        "readings": [],
    }
    readings: list[dict[str, object]] = receipt["readings"]  # type: ignore[assignment]
    with (
        track(clocks=["readings"], config=config) as run,
        TemporaryDirectory(prefix="scene-program-compile-") as temporary,
    ):
        cache = Path(temporary)
        out = run.out / "program_compile.json"
        for index, slot in enumerate(slots(config), 1):
            with TemporaryDirectory(prefix="scene-inductor-") as fresh:
                env = {
                    "MANABOT_TORCH_COMPILE": "1",
                    "MANABOT_COMPILE_CACHE": "1",
                    "MANABOT_COMPILE_CACHE_REMOTE": "0",
                    "MANABOT_COMPILE_CACHE_DIR": str(cache / slot.shape / slot.arm),
                    "TORCHINDUCTOR_CACHE_DIR": str(Path(fresh) / "inductor"),
                    "TRITON_CACHE_DIR": str(Path(fresh) / "triton"),
                }
                with patch.dict(os.environ, env):
                    result = measure_run(
                        reading(config, slot), run_reading, seed=run.seed, timeout=1500
                    )
            summary = summarize(result["rows"])
            readings.append(
                {"shape": slot.shape, "arm": slot.arm, "block": slot.block, **summary}
            )
            out.write_text(json.dumps(receipt, indent=2) + "\n")
            run.log(
                {
                    "arm": f"{slot.shape}/{slot.arm}",
                    **{k: v for k, v in summary.items() if isinstance(v, float)},
                },
                readings=index,
            )


def verify_replay(config: ReplayConfig) -> None:
    """Record a bounded fixed-input check, leaving the ABBA jobs unchanged."""
    from shlex import split

    import torch

    device = config.device
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("replay verification requires CUDA BF16")
    tests = [
        "tests/model/test_torch_compile_cache.py::"
        f"test_scene_megacache_replays_all_bodies_in_a_fresh_process[{device}]"
    ]
    if device == "cuda":
        tests.append(
            "tests/model/test_scene_multiplicity.py::test_compiled_cuda_scene_multiplicity"
        )
    with track(clocks=["checks"], config=config) as run:
        result = subprocess.run(
            [*split(_PYTEST), "-s", *tests],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
        print(result.stdout, flush=True)
        result.check_returncode()
        if f"{len(tests)} passed" not in result.stdout:
            raise RuntimeError("the requested replay checks did not all run")
        gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
        (run.out / "scene_compile_checks.txt").write_text(f"{gpu}\n{result.stdout}")
        run.log({"passed": len(tests)}, checks=len(tests))


def training_jobs(
    revision: str = "HEAD",
) -> list[TrainingJob[ProbeConfig] | TrainingJob[ReplayConfig]]:
    return [
        TrainingJob(
            name=name,
            train=train,
            config=ProbeConfig(),
            smoke=ProbeConfig(device="cpu", updates=1),
            seeds=seeds,
            repo=str(frontier.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts") + GATE_A,
            max_hours=2.0,
            max_usd=Decimal(usd),
            max_attempts=1,
            resources=Resources(exclusive=True),
        )
        for name, seeds, usd in (
            ("program-compile", SEEDS, "6.15"),
            ("program-compile-l40s", SEEDS[-1:], "3.00"),
        )
    ] + [
        TrainingJob(
            name="replay-blackwell",
            train=verify_replay,
            config=ReplayConfig(),
            smoke=ReplayConfig(device="cpu"),
            seeds=(61003,),
            repo=str(frontier.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            max_hours=1.25,
            max_usd=Decimal("3.50"),
            max_attempts=1,
            resources=Resources(exclusive=True),
        )
    ]


def train(config: ProbeConfig) -> None:
    from experiments.tla_scene_program_compile import train_probe

    train_probe(config)
