"""Exploratory RunPod L4 speed, optimization, and learnability screen for the JAX backend.

Trains aligned `w160l8` (`hidden_dim=160, layers=8, heads=5`, head_dim=32) in
`bf16` on the complete 7,859-pool TLA trophy split (`tau_scale=0.1`,
`schedule_steps=2000`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`,
`threads=2`), matching the `tla_learning_utilization` control recipe's data,
schedule, and model capacity so JAX checkpoints at `u50..u200` can be scored
directly against the retained `tla_learning_utilization/control` PyTorch runs
without re-running a long PyTorch control.

Short paired `torch` vs `jax` runs on the same RunPod L4 measure apples-to-apples
throughput and phase timings across optimization passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import tla_trophies as trophies
from experiments.tla_frontier import learning, model
from experiments.tla_trophies_floor import final_environment
from manabot.backends import resolve
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.policy.protocol import BackendName
from manabot.training.learning import IterationSchedule, Precision
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


SEED = 40901
SCHEDULE_STEPS = 2_000
HELD_OUT = "jax-l4-held-out-32"


@dataclass(frozen=True)
class Arm:
    label: str
    backend: BackendName
    precision: Precision
    heads: int = 5


ARMS: dict[str, Arm] = {
    "jax-bf16-5x32": Arm("JAX bf16 (5x32)", backend="jax", precision="bf16", heads=5),
    "torch-bf16-5x32": Arm(
        "Torch bf16 (5x32)", backend="torch", precision="bf16", heads=5
    ),
}


class Config(trophies.Config):
    backend: BackendName = "jax"
    precision: Precision = "bf16"
    heads: int = 5
    schedule_steps: int = SCHEDULE_STEPS
    tau_scale: float = 0.1
    transitions: int = 64
    workers: Literal[1, 2, 4] = Field(default=1, exclude_if=lambda value: value == 1)


def settings(config: Config) -> "SelfPlay":
    base = trophies.settings(config)
    effective_precision: Precision = (
        "float32" if config.device == "cpu" and config.precision == "bf16" else config.precision
    )
    agent = validate_training_model(
        model("w160l8").model_copy(
            update={
                "num_attention_heads": config.heads,
                "focus_film": True,
                "stream_norm": True,
            }
        )
    )
    return base.model_copy(
        update={
            "transitions": 1 if config.device == "cpu" else config.transitions,
            "workers": config.workers,
            "precision": effective_precision,
            "model": agent,
            "learning": learning("w64").model_copy(
                update={
                    "tau_scale": config.tau_scale,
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

    effective_precision = (
        "float32" if config.device == "cpu" and config.precision == "bf16" else config.precision
    )
    backend = (
        resolve(
            "jax",
            precision="bfloat16" if effective_precision == "bf16" else "float32",
        )
        if config.backend == "jax"
        else resolve("torch")
    )
    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings(config), run, updates=config.updates, backend=backend)
    if config.backend == "jax":
        from manabot.backends.jax.collection import collection_compile_counts
        from manabot.backends.jax.policy import compile_counts
        from manabot.backends.jax.rl import rl_compile_counts

        print(
            f"[jax-diag] policy={compile_counts()} "
            f"col={collection_compile_counts()} rl={rl_compile_counts()}",
            flush=True,
        )


def training_jobs(
    revision: str | None = None,
    updates: int = 6,
    schedule_steps: int = SCHEDULE_STEPS,
    hours: float = 0.75,
    usd_per_run: float = 0.80,
    attempts: int = 1,
    threads: int = 2,
    workers: Literal[1, 2, 4] = 4,
    streams: int = 256,
    transitions: int = 64,
    rows: int = 512,
    checkpoint_every: int = 50,
    arms: str = "jax-bf16-5x32,torch-bf16-5x32",
    train_seed: int = SEED,
) -> list[TrainingJob]:
    selected = [name.strip() for name in arms.split(",") if name.strip()]
    jobs: list[TrainingJob] = []
    for name in selected:
        if name not in ARMS:
            raise ValueError(f"unknown arm {name!r}; expected one of {sorted(ARMS)}")
        arm = ARMS[name]
        env = [
            Variable(name=var, value=str(threads))
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ]
        if arm.backend == "jax":
            env.append(Variable(name="XLA_PYTHON_CLIENT_MEM_FRACTION", value="0.85"))
        extras = ("artifacts", "jax") if arm.backend == "jax" else ("artifacts",)
        setup_flags = (
            " --extra artifacts --extra jax"
            if arm.backend == "jax"
            else " --extra artifacts"
        )
        jobs.append(
            TrainingJob(
                name=name,
                train=train,
                config=Config(
                    backend=arm.backend,
                    precision=arm.precision,
                    heads=arm.heads,
                    updates=updates,
                    schedule_steps=schedule_steps,
                    threads=threads,
                    workers=workers,
                    streams=streams,
                    transitions=transitions,
                    rows=rows,
                    checkpoint_every=checkpoint_every,
                ),
                smoke=Config(
                    backend=arm.backend,
                    precision=arm.precision,
                    heads=arm.heads,
                    updates=1,
                    schedule_steps=schedule_steps,
                    device="cpu",
                    threads=1,
                    streams=2,
                    rows=64,
                    checkpoint_every=1,
                ),
                environment=tuple(env),
                seeds=(train_seed,),
                repo=str(trophies.ROOT),
                revision=revision,
                setup=machine_setup(setup_flags),
                inputs=(trophies.corpus_input(),),
                extras=extras,
                max_hours=hours,
                max_usd=Decimal(str(usd_per_run)),
                max_attempts=attempts,
            )
        )
    return jobs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    jobs: list[EvalJob] = []
    for name in ARMS:
        runs = [r for r in state.runs if r.launch == name]
        held_out = trophies.held_out_jobs(runs)
        if not held_out:
            continue
        (shared,) = held_out
        benchmark = shared.tournament
        jobs.append(
            shared.model_copy(
                update={
                    "name": f"{HELD_OUT}-{name}",
                    "tournament": benchmark.model_copy(
                        update={
                            "name": f"{HELD_OUT}-{name}",
                            "environment": final_environment(),
                            "rollups": CARD_ROLLUPS,
                        }
                    ),
                }
            )
        )
    return jobs


def report() -> Report:
    held_out = tuple(Matches(tournament=f"{HELD_OUT}-{name}") for name in ARMS)
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title="Score against the heuristic", matches=held_out),
            *behaviour_curves(matches=held_out),
        ),
        baseline="torch-bf16-5x32",
        labels={name: arm.label for name, arm in ARMS.items()},
        perf=PERF,
        ml=ML,
    )
