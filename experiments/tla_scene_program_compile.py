"""Time compiled Scene program encoding against the board-only compiled baseline.

Each reading is a fresh process running real Scene self-play updates on CUDA
BF16. Arms differ only in whether `encode_program_tokens` runs compiled for
collection and the learner, which is patched inside the probe.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
import json
import socket
from statistics import median
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

from etude import Resources
from etude.eval.source import source_commit
from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from experiments import tla_frontier as frontier
from manabot.experiment.setup import machine_setup
from scripts.bench_training_update import BenchmarkConfig, UpdateRow, measure_run

if TYPE_CHECKING:
    from manabot.backends.torch.scene_policy import ScenePolicy

SEEDS = (61001, 61002)
type ProgramArm = Literal["board-only", "collection", "collection+learner"]
SHAPES = {"w256l8-p4": (256, 4), "w384l8-p6": (384, 6)}
ARM_ORDER: tuple[ProgramArm, ...] = ("board-only", "collection", "collection+learner")
_PYTEST = "uv run --no-sync --with pytest==9.0.2 python -m pytest -q --tb=short -p no:cacheprovider "
GATE_A = (
    _PYTEST + "tests/model/test_scene_compile.py -k compiled\n"
    "gate_a_model=$?\n"
    + _PYTEST
    + "tests/training/test_scene_self_play.py "
    "-k 'stabilized_scene_collection_learner_parity or blackwell_scene_study_parity "
    "or train_mode_collection_and_learner_agree or training_sizes'\n"
    "gate_a_training=$?\n"
    "test $gate_a_model -eq 0 -a $gate_a_training -eq 0\n"
)


class ProbeConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = 6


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
    for shape in SHAPES:
        for block, order in enumerate((ARM_ORDER, ARM_ORDER[::-1]), 1):
            for arm in order:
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
            workers=2 if smoke else 4,
            policy_input="scene",
            checkpoint_every=config.updates,
            checkpoint_weights="raw",
            unreadable_threshold=0.01,
        ),
        compare_inputs=True,
    )
    width, depth = SHAPES[slot.shape]
    settings.scene = SceneConfig(
        width, 4 if width == 256 else 6, 8, encoder="transformer", program_depth=depth
    )
    return Reading(
        settings=settings, updates=config.updates, shape=slot.shape, arm=slot.arm
    )


def run_reading(config: Reading) -> None:
    import torch

    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.loops import self_play as execution

    original = ScenePolicy._run_compiled_program_tokens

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

    with ExitStack() as stack:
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
        "nonfinite": sum(int(r.get("numerical/nonfinite_steps", 0)) for r in rows),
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
    with track(clocks=["readings"], config=config) as run:
        out = run.out / "program_compile.json"
        for index, slot in enumerate(slots(config), 1):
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


def training_jobs(revision: str = "HEAD") -> list[TrainingJob[ProbeConfig]]:
    return [
        TrainingJob(
            name="program-compile",
            train=train,
            config=ProbeConfig(),
            smoke=ProbeConfig(device="cpu", updates=1),
            seeds=SEEDS,
            repo=str(frontier.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts") + GATE_A,
            max_hours=2.0,
            max_usd=Decimal("5.40"),
            max_attempts=2,
            resources=Resources(exclusive=True),
        )
    ]


def train(config: ProbeConfig) -> None:
    from experiments.tla_scene_program_compile import train_probe

    train_probe(config)
