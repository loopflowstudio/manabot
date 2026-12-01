"""2x2 Colab L4 depth x attention-stabilizer screen (kickstarted from w160l8@u2000).

Tests two questions from `l4_ceiling_s2` and `MTG-536` (`adf0e4779`):
1. Does cross-architecture kickstarting (`w160l8@u2000`, `policy_weight=0.2`,
   `fade_updates=200`) rescue 12-layer `w512l12` from its cold-start lag?
2. Do `MTG-536`'s opt-in stabilizers (`attention_qk_norm=True` with default
   scale `1.3` + `logit_z_loss=1e-4`) improve post-baseline playing strength
   and per-layer gradient health on 8-layer (`w384l8`) and 12-layer (`w512l12`)
   BF16 models on CUDA L4?

Four arms packed 2x2 on two 2-slot Colab L4s (`colab-l4-4x-s2`):
- `w384l8-base`: 8L 23.9M (`6x64`), `bf16`, kickstarted control
- `w384l8-qk`: 8L 23.9M (`6x64`), `bf16`, `attention_qk_norm=True`, `logit_z_loss=1e-4`
- `w512l12-base`: 12L 54.1M (`8x64`), `bf16`, kickstarted control
- `w512l12-qk`: 12L 54.1M (`8x64`), `bf16`, `attention_qk_norm=True`, `logit_z_loss=1e-4`
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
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


type SizeLabel = Literal["w384l8", "w512l12"]
type ArmName = Literal["w384l8-base", "w384l8-qk", "w512l12-base", "w512l12-qk"]


@dataclass(frozen=True)
class SizeSpec:
    hidden_dim: int
    attention_layers: int
    num_attention_heads: int
    attention_feedforward_dim: int


SIZE_SPECS: dict[SizeLabel, SizeSpec] = {
    "w384l8": SizeSpec(384, 8, 6, 1536),
    "w512l12": SizeSpec(512, 12, 8, 2048),
}


@dataclass(frozen=True)
class Arm:
    name: ArmName
    size: SizeLabel
    qk_norm: bool
    logit_z_loss: float
    label: str


ARMS: tuple[Arm, ...] = (
    Arm("w384l8-base", "w384l8", False, 0.0, "w384l8 8L control (bf16, ks)"),
    Arm("w384l8-qk", "w384l8", True, 1e-4, "w384l8 8L + QK-Norm + z-loss (bf16, ks)"),
    Arm("w512l12-base", "w512l12", False, 0.0, "w512l12 12L control (bf16, ks)"),
    Arm(
        "w512l12-qk",
        "w512l12",
        True,
        1e-4,
        "w512l12 12L + QK-Norm + z-loss (bf16, ks)",
    ),
)

SEED = 40902
UPDATES = 600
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

HELD_OUT = "l4-depth-stab-held-out-v4-bf16-32"
VS_TEACHER = "l4-depth-stab-vs-w160l8-u2000-bf16-32"
VS_TEACHER_SEATINGS = tuple(
    f"L4 depth-stab vs w160l8@u2000 deal {i + 1}" for i in range(32)
)
HALF_TRAINING = "l4-depth-stab-half-training-bf16-32"
HALF_TRAINING_SEATINGS = tuple(
    f"L4 depth-stab half-training deal {i + 1}" for i in range(32)
)
H2H_PAIRS: tuple[tuple[ArmName, ArmName], ...] = (
    ("w384l8-qk", "w384l8-base"),
    ("w512l12-qk", "w512l12-base"),
    ("w512l12-base", "w384l8-base"),
    ("w512l12-qk", "w384l8-qk"),
)


def h2h_seatings(first: ArmName, second: ArmName) -> tuple[str, ...]:
    return tuple(f"L4 depth-stab {first} vs {second} deal {i + 1}" for i in range(32))


class Config(trophies.Config):
    size: SizeLabel
    qk_norm: bool = False
    logit_z_loss: float = Field(default=0.0, ge=0.0)
    precision: Precision = "bf16"
    schedule_steps: int = SCHEDULE_STEPS
    tau_scale: float = 0.1
    workers: int = Field(default=4, ge=1)
    teacher_policy_weight: float = Field(default=POLICY_WEIGHT, ge=0.0)
    fade_updates: int = Field(default=FADE_UPDATES, ge=1)


def model_for(size: SizeLabel, *, qk_norm: bool) -> ModelConfig:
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
                "attention_qk_norm": qk_norm,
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
            "model": model_for(config.size, qk_norm=config.qk_norm),
            "learning": learning("w64").model_copy(
                update={
                    "tau_scale": config.tau_scale,
                    "logit_z_loss": config.logit_z_loss,
                    "kickstart": kickstart,
                    "iteration_schedule": IterationSchedule(
                        steps=config.schedule_steps,
                        reference_steps=10_000,
                    ),
                }
            ),
        }
    )


def train(config: Config) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    with track(clocks=CLOCKS, config=config) as run:
        run_settings = settings(config)
        if config.teacher_policy_weight > 0.0:
            run_settings = run_settings.model_copy(
                update={"teacher": run.input("teacher")}
            )
        self_play(run_settings, run, updates=config.updates)


def training_jobs(
    revision: str | None = None,
    updates: int = UPDATES,
    schedule_steps: int = SCHEDULE_STEPS,
    fade_updates: int = FADE_UPDATES,
    hours: float = 28.0,
    usd_per_run: float = 4.5,
    attempts: int = 8,
    threads: int = 2,
    workers: int = 4,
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
                qk_norm=arm.qk_norm,
                logit_z_loss=arm.logit_z_loss,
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
                qk_norm=arm.qk_norm,
                logit_z_loss=arm.logit_z_loss,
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


def arm_evaluations(
    runs: Sequence[TrainingRunSummary],
    arm: Arm,
    *,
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
                "max_usd": Decimal("0.40"),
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
    for first, second in H2H_PAIRS:
        if arm.name == first:
            jobs.append(
                against(
                    f"l4-depth-stab-{first}-vs-{second}-bf16-32",
                    trained,
                    h2h_seatings(first, second),
                    Aligned(clock="updates", job=second),
                )
            )
    return jobs


def eval_jobs(
    state: ExperimentState,
    include_teacher: bool = False,
    include_half: bool = False,
) -> list[EvalJob]:
    return [
        job
        for arm in ARMS
        for job in arm_evaluations(
            [run for run in state.runs if run.launch == arm.name],
            arm,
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
                    f"{first} against {second} at the same update",
                    h2h_seatings(first, second),
                )
                for first, second in H2H_PAIRS
            ),
            *behaviour_curves(matches=held_out),
        ),
        labels={arm.name: arm.label for arm in ARMS},
        perf=PERF,
        ml=ML,
    )
