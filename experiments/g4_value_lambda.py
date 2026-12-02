"""MTG-566: Higher value_lambda and unfiltered-critic 3x2 factorial on Colab G4.

Tests whether raising `value_lambda` (0.95 and 1.0 vs 0.8) and removing
advantage filtering from critic rows (`filter_scope="actor"` vs
`"actor_critic"`) improves both value-function quality and held-out playing
strength.

Follows the kickstarting SOP: all 6 arms use policy-only cross-architecture
distillation from `w160l8@u2000` (`policy_weight=0.2`, `value_weight=0.0`,
linear fade to zero at `u200`, half the `u400` screen horizon) so each arm's
critic learns cleanly from its own value targets rather than copying the
teacher's value function.

Packs up to 4 arms onto a single Colab G4 (`colab-g4-s4`, 95 GiB VRAM,
48 vCPUs, 177 GiB RAM, ~11.20 CU/hr):
- `vl080-ac`: value_lambda=0.80, filter_scope="actor_critic" (control)
- `vl080-a`:  value_lambda=0.80, filter_scope="actor" (unfiltered critic)
- `vl095-ac`: value_lambda=0.95, filter_scope="actor_critic"
- `vl095-a`:  value_lambda=0.95, filter_scope="actor"
- `vl100-ac`: value_lambda=1.00, filter_scope="actor_critic"
- `vl100-a`:  value_lambda=1.00, filter_scope="actor"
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


type FilterScope = Literal["actor_critic", "actor"]
type ValueKind = Literal["scalar", "categorical_wdl"]
type ArmName = Literal[
    "vl080-ac",
    "vl080-a",
    "vl095-ac",
    "vl095-a",
    "vl100-ac",
    "vl100-a",
    "vl100-a-wdl",
]


@dataclass(frozen=True)
class Arm:
    name: ArmName
    value_lambda: float
    filter_scope: FilterScope
    label: str
    value_kind: ValueKind = "scalar"


ARMS: tuple[Arm, ...] = (
    Arm("vl080-ac", 0.80, "actor_critic", "vl=0.80 filtered (control)"),
    Arm("vl080-a", 0.80, "actor", "vl=0.80 unfiltered critic"),
    Arm("vl095-ac", 0.95, "actor_critic", "vl=0.95 filtered"),
    Arm("vl095-a", 0.95, "actor", "vl=0.95 unfiltered critic"),
    Arm("vl100-ac", 1.00, "actor_critic", "vl=1.00 filtered"),
    Arm("vl100-a", 1.00, "actor", "vl=1.00 unfiltered critic"),
    Arm(
        "vl100-a-wdl",
        1.00,
        "actor",
        "vl=1.00 unfiltered critic (categorical WDL)",
        value_kind="categorical_wdl",
    ),
)

SEED = 40902
UPDATES = 400
SCHEDULE_STEPS = 2_000
FADE_UPDATES = 200
POLICY_WEIGHT = 0.2
CHECKPOINT_EVERY = 50
MINIBATCH_ROWS = 256

# Frozen kickstarting teacher: w160l8@40902 at update 2000.
TEACHER_FILE = "out/policies/00002000-raw.safetensors"
TEACHER_URI = (
    f"r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/{TEACHER_FILE}"
)
TEACHER_SHA256 = "26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37"
TEACHER_BYTES = 27_688_498
TEACHER_ARTIFACT = ArtifactRef(
    uri=TEACHER_URI, sha256=TEACHER_SHA256, size_bytes=TEACHER_BYTES
)
TEACHER = CheckpointRecord(
    experiment="tla_trophies_colab_500k_v2",
    run="w160l8@40902",
    ordinal=21,
    at={"updates": 2000},
    file=TEACHER_FILE,
    artifact=TEACHER_ARTIFACT,
)
TEACHER_PLAYER = CheckpointPlayer(
    name="w160l8@40902-u2000",
    checkpoint=CheckpointRef(address=TEACHER_URI, artifact=TEACHER_ARTIFACT),
)

HELD_OUT = "g4-vl-held-out-v4-bf16-32"
HALF_TRAINING = "g4-vl-half-training-bf16-32"
HALF_TRAINING_SEATINGS = tuple(f"G4 vl half-training deal {i + 1}" for i in range(32))
VS_TEACHER = "g4-vl-vs-w160l8-u2000-bf16-32"
VS_TEACHER_SEATINGS = tuple(f"G4 vl vs w160l8@u2000 deal {i + 1}" for i in range(32))
VS_CONTROL = "g4-vl-vs-control-bf16-32"


def vs_control_seatings(arm: ArmName) -> tuple[str, ...]:
    return tuple(f"G4 vl {arm} vs vl080-ac deal {i + 1}" for i in range(32))


class Config(trophies.Config):
    value_lambda: float = Field(default=0.80, ge=0.0, le=1.0)
    filter_scope: FilterScope = "actor_critic"
    value_kind: ValueKind = "scalar"
    precision: Precision = "bf16"
    schedule_steps: int = SCHEDULE_STEPS
    tau_scale: float = 0.1
    workers: int = Field(default=6, ge=1)
    minibatch_rows: int | None = Field(default=MINIBATCH_ROWS, ge=1)
    teacher_policy_weight: float = Field(default=POLICY_WEIGHT, ge=0.0)
    fade_updates: int = Field(default=FADE_UPDATES, ge=1)


def model_w384l8(value_kind: ValueKind = "scalar") -> ModelConfig:
    return validate_training_model(
        model("w64").model_copy(
            update={
                "focus_film": True,
                "stream_norm": True,
                "hidden_dim": 384,
                "attention_layers": 8,
                "num_attention_heads": 6,
                "attention_feedforward_dim": 1536,
                "value_kind": value_kind,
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
            "model": model_w384l8(config.value_kind),
            "learning": learning("w64").model_copy(
                update={
                    "value_lambda": config.value_lambda,
                    "filter_scope": config.filter_scope,
                    "tau_scale": config.tau_scale,
                    "minibatch_rows": config.minibatch_rows,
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
        "value_lambda": config.value_lambda,
        "filter_scope": config.filter_scope,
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
            summary["cuda_max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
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
        (run.out / "g4_vl_runtime.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(f"G4_VL_RUNTIME {json.dumps(summary)}", flush=True)


def _select_arms(arms: str | None) -> tuple[Arm, ...]:
    if arms is None:
        return ARMS
    by_name: dict[str, Arm] = {arm.name: arm for arm in ARMS}
    names = [part.strip() for part in arms.split(",") if part.strip()]
    if not names:
        raise ValueError("arms filter must name at least one arm")
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; choose from {list(by_name)}")
    return tuple(by_name[name] for name in names)


def training_jobs(
    revision: str | None = None,
    arms: str | None = None,
    updates: int = UPDATES,
    schedule_steps: int = SCHEDULE_STEPS,
    fade_updates: int = FADE_UPDATES,
    hours: float = 12.0,
    usd_per_run: float = 4.0,
    attempts: int = 8,
    threads: int = 2,
    workers: int = 6,
    streams: int = 256,
    rows: int = 512,
    minibatch_rows: int | None = MINIBATCH_ROWS,
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> list[TrainingJob]:
    selected_arms = _select_arms(arms)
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
                value_lambda=arm.value_lambda,
                filter_scope=arm.filter_scope,
                value_kind=arm.value_kind,
                updates=updates,
                schedule_steps=schedule_steps,
                fade_updates=fade_updates,
                threads=threads,
                workers=workers,
                streams=streams,
                rows=rows,
                minibatch_rows=minibatch_rows,
                checkpoint_every=checkpoint_every,
            ),
            smoke=Config(
                value_lambda=arm.value_lambda,
                filter_scope=arm.filter_scope,
                value_kind=arm.value_kind,
                updates=2,
                schedule_steps=schedule_steps,
                fade_updates=1,
                device="cpu",
                threads=1,
                workers=1,
                streams=2,
                rows=64,
                minibatch_rows=32,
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
        for arm in selected_arms
    ]


def arm_evaluations(
    runs: Sequence[TrainingRunSummary],
    arm: Arm,
    *,
    eval_every: int = 100,
    include_teacher: bool = False,
    include_half: bool = False,
) -> list[EvalJob]:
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
    trained = [
        c
        for c in shared.checkpoints
        if c.at.get("updates", 0) > 0 and int(c.at.get("updates", 0)) % eval_every == 0
    ]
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
    jobs = [against(f"{HELD_OUT}-{arm.name}", trained)]
    if include_teacher:
        jobs.append(
            against(
                f"{VS_TEACHER}-{arm.name}",
                trained,
                VS_TEACHER_SEATINGS,
                TEACHER_PLAYER,
            )
        )
    if include_half:
        jobs.append(
            against(
                f"{HALF_TRAINING}-{arm.name}", trained, HALF_TRAINING_SEATINGS, half
            )
        )
    if arm.name != "vl080-ac":
        jobs.append(
            against(
                f"{VS_CONTROL}-{arm.name}",
                trained,
                vs_control_seatings(arm.name),
                Aligned(clock="updates", job="vl080-ac"),
            )
        )
    return jobs


def eval_jobs(
    state: ExperimentState,
    eval_every: int = 100,
    include_teacher: bool = False,
    include_half: bool = False,
) -> list[EvalJob]:
    return [
        job
        for arm in ARMS
        for job in arm_evaluations(
            [run for run in state.runs if run.launch == arm.name],
            arm,
            eval_every=eval_every,
            include_teacher=include_teacher,
            include_half=include_half,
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
                    f"{arm.name} against vl080-ac control at the same update",
                    vs_control_seatings(arm.name),
                )
                for arm in ARMS
                if arm.name != "vl080-ac"
            ),
            *behaviour_curves(matches=held_out),
        ),
        labels={arm.name: arm.label for arm in ARMS},
        perf=PERF,
        ml=ML,
    )
