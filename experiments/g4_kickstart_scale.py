"""4-slot Colab G4 post-baseline kickstarted scaling and multi-epoch trial.

Packs four 8-aligned BF16 runs onto a single 4-slot Colab G4 (NVIDIA RTX PRO
6000 Blackwell, 95 GiB VRAM, 48 vCPUs, 177 GiB RAM, ~11.20 CU/hr = ~2.80 CU/hr
per run), all cross-architecture kickstarted from the pinned `w160l8@u2000`
teacher (`policy_weight=0.2`, linear fade to exact zero at `u200`, pure
self-play `u201..u800`):

- `w384l8-ks-e1`: 23.9M (`6x64`), `bf16`, `epochs=1` (post-baseline anchor)
- `w384l8-ks-e2`: 23.9M (`6x64`), `bf16`, `epochs=2` (multi-epoch on BF16 G4)
- `w512l8-ks-e1`: 41.5M (`8x64`), `bf16`, `epochs=1` (2x width scaling)
- `w768l8-ks-e1`: 91.2M (`12x64`), `bf16`, `epochs=1` (4x width scaling)

Evaluates checkpoints in MLX/CUDA `bf16` via Etude 0.5.1's synchronous
`play_batch` pool against `native-v4`, the pinned `w160l8@u2000` teacher,
half-training self, and matched-update H2H against `w384l8-ks-e1`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
import json
import os
import platform
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.records import Aligned, CheckpointPlayer, Fraction
from etude.jobs import (
    EvalJob,
    ExperimentState,
    TrainingJob,
    TrainingRunSummary,
    checkpoint_inputs_for,
)
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score
from etude.spec import Variable
from etude.train.tracking import track
import psutil
from pydantic import Field

from experiments import tla_trophies as trophies
from experiments.tla_frontier import learning, model
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, validate_training_model
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.learning import IterationSchedule, Kickstart, Precision
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves, head_to_head

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


type SizeLabel = Literal["w384l8", "w512l8", "w768l8"]
type ArmName = Literal["w384l8-ks-e1", "w384l8-ks-e2", "w512l8-ks-e1", "w768l8-ks-e1"]


@dataclass(frozen=True)
class SizeSpec:
    hidden_dim: int
    attention_layers: int
    num_attention_heads: int
    attention_feedforward_dim: int


SIZE_SPECS: dict[SizeLabel, SizeSpec] = {
    "w384l8": SizeSpec(384, 8, 6, 1536),
    "w512l8": SizeSpec(512, 8, 8, 2048),
    "w768l8": SizeSpec(768, 8, 12, 3072),
}


@dataclass(frozen=True)
class Arm:
    name: ArmName
    size: SizeLabel
    epochs: int
    label: str


ARMS: tuple[Arm, ...] = (
    Arm("w384l8-ks-e1", "w384l8", 1, "w384l8 (23.9M, bf16, e1, ks)"),
    Arm("w384l8-ks-e2", "w384l8", 2, "w384l8 (23.9M, bf16, e2, ks)"),
    Arm("w512l8-ks-e1", "w512l8", 1, "w512l8 (41.5M, bf16, e1, ks)"),
    Arm("w768l8-ks-e1", "w768l8", 1, "w768l8 (91.2M, bf16, e1, ks)"),
)
ARM_BY_NAME: dict[ArmName, Arm] = {arm.name: arm for arm in ARMS}

SEED = 40902
UPDATES = 800
SCHEDULE_STEPS = 2_000
FADE_UPDATES = 200
POLICY_WEIGHT = 0.2
CHECKPOINT_EVERY = 200

TEACHER_FILE = "out/policies/00002000-raw.safetensors"
TEACHER_URI = (
    f"r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/{TEACHER_FILE}"
)
TEACHER_SHA256 = "26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37"
TEACHER_BYTES = 27_688_498
TEACHER = CheckpointRecord(
    experiment="tla_trophies_colab_500k_v2",
    run="w160l8@40902",
    ordinal=21,
    at={"updates": 2000},
    file=TEACHER_FILE,
    artifact=ArtifactRef(
        uri=TEACHER_URI,
        sha256=TEACHER_SHA256,
        size_bytes=TEACHER_BYTES,
    ),
)
TEACHER_PLAYER = CheckpointPlayer(
    name="w160l8@40902-u2000",
    checkpoint=CheckpointRef(
        address=TEACHER_URI,
        artifact=ArtifactRef(
            uri=TEACHER_URI,
            sha256=TEACHER_SHA256,
            size_bytes=TEACHER_BYTES,
        ),
    ),
)

HELD_OUT = "g4-ks-scale-held-out-v4-bf16-32"
HALF_TRAINING = "g4-ks-scale-half-training-bf16-32"
HALF_TRAINING_SEATINGS = tuple(
    f"G4 ks-scale half-training deal {i + 1}" for i in range(32)
)
VS_TEACHER = "g4-ks-scale-vs-w160l8-u2000-bf16-32"
VS_TEACHER_SEATINGS = tuple(
    f"G4 ks-scale vs w160l8@u2000 deal {i + 1}" for i in range(32)
)
VS_ANCHOR = "g4-ks-scale-vs-w384l8-e1-bf16-32"


def vs_anchor_seatings(arm: ArmName) -> tuple[str, ...]:
    return tuple(f"G4 ks-scale {arm} vs w384l8-ks-e1 deal {i + 1}" for i in range(32))


class Config(trophies.Config):
    size: SizeLabel
    epochs: int = Field(default=1, ge=1)
    precision: Precision = "bf16"
    schedule_steps: int = SCHEDULE_STEPS
    tau_scale: float = 0.1
    workers: int = Field(default=6, ge=1)
    teacher_policy_weight: float = Field(default=POLICY_WEIGHT, ge=0.0)
    fade_updates: int = Field(default=FADE_UPDATES, ge=1)


def model_for(size: SizeLabel) -> ModelConfig:
    spec = SIZE_SPECS[size]
    return validate_training_model(
        model("w64").model_copy(
            update={
                "focus_film": True,
                "stream_norm": True,
                "hidden_dim": spec.hidden_dim,
                "attention_layers": spec.attention_layers,
                "num_attention_heads": spec.num_attention_heads,
                "attention_feedforward_dim": spec.attention_feedforward_dim,
            }
        )
    )


def resolved_precision(config: Config) -> Precision:
    return "float32" if config.device == "cpu" else config.precision


def settings(config: Config) -> "SelfPlay":
    base = trophies.settings(config)
    kickstart = (
        Kickstart(
            policy_weight=config.teacher_policy_weight,
            value_weight=0.0,
            schedule="linear",
            fade_updates=config.fade_updates,
        )
        if config.teacher_policy_weight > 0.0
        else None
    )
    return base.model_copy(
        update={
            "workers": config.workers,
            "precision": resolved_precision(config),
            "model": model_for(config.size),
            "learning": learning("w64").model_copy(
                update={
                    "tau_scale": config.tau_scale,
                    "epochs": config.epochs,
                    "kickstart": kickstart,
                    "iteration_schedule": IterationSchedule(
                        steps=config.schedule_steps,
                        reference_steps=10_000,
                    ),
                }
            ),
        }
    )


def _runtime_summary(config: Config) -> dict[str, object]:
    summary: dict[str, object] = {
        "size": config.size,
        "epochs": config.epochs,
        "precision": resolved_precision(config),
        "workers": config.workers,
        "threads": config.threads,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "ram_total_bytes": psutil.virtual_memory().total,
        "rss_bytes": psutil.Process().memory_info().rss,
    }
    if config.device == "cuda":
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            summary["gpu_name"] = props.name
            summary["gpu_vram_total_bytes"] = props.total_memory
            summary["cuda_max_memory_allocated_bytes"] = (
                torch.cuda.max_memory_allocated()
            )
            summary["cuda_max_memory_reserved_bytes"] = (
                torch.cuda.max_memory_reserved()
            )
    return summary


def train(config: Config) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    if config.device == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    with track(clocks=CLOCKS, config=config) as run:
        run_settings = settings(config)
        if config.teacher_policy_weight > 0.0:
            run_settings = run_settings.model_copy(
                update={"teacher": run.input("teacher")}
            )
        self_play(run_settings, run, updates=config.updates)
        summary = _runtime_summary(config)
        (run.out / "g4_runtime.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"G4_RUNTIME {json.dumps(summary)}", flush=True)


def training_jobs(
    revision: str | None = None,
    updates: int = UPDATES,
    schedule_steps: int = SCHEDULE_STEPS,
    fade_updates: int = FADE_UPDATES,
    hours: float = 20.0,
    usd_per_run: float = 6.0,
    attempts: int = 8,
    threads: int = 2,
    workers: int = 6,
    streams: int = 256,
    rows: int = 512,
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> list[TrainingJob]:
    env = tuple(
        Variable(name=name, value=str(threads))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    )
    inputs = (trophies.corpus_input(), *checkpoint_inputs_for(TEACHER, "teacher"))
    return [
        TrainingJob(
            name=arm.name,
            train=train,
            config=Config(
                size=arm.size,
                epochs=arm.epochs,
                updates=updates,
                schedule_steps=schedule_steps,
                fade_updates=fade_updates,
                threads=threads,
                workers=workers,
                streams=streams,
                rows=rows,
                checkpoint_every=checkpoint_every,
            ),
            smoke=Config(
                size=arm.size,
                epochs=arm.epochs,
                updates=2,
                schedule_steps=schedule_steps,
                fade_updates=1,
                device="cpu",
                threads=1,
                workers=1,
                streams=2,
                rows=64,
                checkpoint_every=1,
            ),
            environment=env,
            seeds=(SEED,),
            repo=str(trophies.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            inputs=inputs,
            extras=("artifacts",),
            max_hours=hours,
            max_usd=Decimal(str(usd_per_run)),
            max_attempts=attempts,
        )
        for arm in ARMS
    ]


def arm_evaluations(runs: Sequence[TrainingRunSummary], arm: Arm) -> list[EvalJob]:
    held_out = trophies.held_out_jobs(
        runs, precision="bf16", heuristic_version=HEURISTIC_VERSION
    )
    if not held_out:
        return []
    (shared,) = held_out
    benchmark = shared.tournament
    env = benchmark.environment.model_copy(
        update={"config": {**benchmark.environment.config, "cards": True}}
    )
    trained = [c for c in shared.checkpoints if c.at.get("updates", 0) > 0]
    if not trained:
        return []

    def against(
        name: str,
        checkpoints: Sequence[CheckpointRecord],
        seating_names: tuple[str, ...] | None = None,
        opponent: Fraction | Aligned | CheckpointPlayer | None = None,
    ) -> EvalJob:
        names = seating_names or tuple(s.name for s in benchmark.seatings)
        seatings = tuple(
            seating.model_copy(
                update={
                    "name": label,
                    "games": 1,
                    "seeds": "one",
                    **(
                        {}
                        if opponent is None
                        else {"players": (seating.players[0], opponent)}
                    ),
                }
            )
            for seating, label in zip(benchmark.seatings, names, strict=True)
        )
        return shared.model_copy(
            update={
                "name": name,
                "tournament": benchmark.model_copy(
                    update={
                        "name": name,
                        "environment": env,
                        "seatings": seatings,
                        "rollups": CARD_ROLLUPS,
                    }
                ),
                "checkpoints": checkpoints,
                "max_hours": 3,
            }
        )

    half = Fraction(clock="updates", value=0.5, trained=True)
    jobs = [
        against(f"{HELD_OUT}-{arm.name}", trained),
        against(
            f"{VS_TEACHER}-{arm.name}", trained, VS_TEACHER_SEATINGS, TEACHER_PLAYER
        ),
        against(f"{HALF_TRAINING}-{arm.name}", trained, HALF_TRAINING_SEATINGS, half),
    ]
    if arm.name != "w384l8-ks-e1":
        jobs.append(
            against(
                f"{VS_ANCHOR}-{arm.name}",
                trained,
                vs_anchor_seatings(arm.name),
                Aligned(clock="updates", job="w384l8-ks-e1"),
            )
        )
    return jobs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return [
        job
        for arm in ARMS
        for job in arm_evaluations(
            [run for run in state.runs if run.launch == arm.name], arm
        )
    ]


def report() -> Report:
    held_out = tuple(Matches(tournament=f"{HELD_OUT}-{arm.name}") for arm in ARMS)
    vs_teacher = tuple(Matches(tournament=f"{VS_TEACHER}-{arm.name}") for arm in ARMS)
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title="Score against native-v4 heuristic", matches=held_out),
            Curve(title="Score against w160l8@u2000 teacher", matches=vs_teacher),
            head_to_head("Against itself at half its updates", HALF_TRAINING_SEATINGS),
            *(
                head_to_head(
                    f"{arm.name} against w384l8-ks-e1 at the same update",
                    vs_anchor_seatings(arm.name),
                )
                for arm in ARMS
                if arm.name != "w384l8-ks-e1"
            ),
            *behaviour_curves(matches=held_out),
        ),
        labels={arm.name: arm.label for arm in ARMS},
        perf=PERF,
        ml=ML,
    )
