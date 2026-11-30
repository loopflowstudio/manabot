"""Exploratory L4 throughput comparison: complete-games vs two-seat exact-quota.

Compares `batch_closure="complete-games"` against `batch_closure="exact-quota"`
on the TLA trophy corpus at `w160l8` and `w384l8`, both from fresh weights: the
`tla_trophies_colab_500k_v2/w160l8@40902` u2000 checkpoint was written at
`v0.2.4+10` and its vocabulary no longer loads strictly on HEAD.

Each arm runs 5 updates on one L4 with 256 streams and 4 native workers.
Exact-quota uses `transitions=186` (47,616 rows/update) to match complete-games'
~47.7k rows/update at late-training game lengths. Results:
`experiments/reports/collection_overlap.md`.

MTG-526's `--serial` names paired exact-quota arms at their respective
revisions. `native` and `forward` count synchronization warnings on the first
collection call. Later updates measure throughput without the probe.
`--compare-cohorts` runs both sizes with and without overlap at one revision.
Use `--cohort-size` to select one size and `--first-seed` and `--seeds` to
repeat both modes at consecutive seeds. The learning comparison uses
`--cohort-size w160l8 --first-seed 40903 --seeds 2 --updates 30
--checkpoint-every 10` and scores all four runs against the trophy heuristic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch
import warnings

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import tla_trophies as trophies
from experiments.tla_frontier import learning, model
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.learning import BatchClosure, IterationSchedule
from manabot.training.panels import ML, PERF

if TYPE_CHECKING:
    from manabot.backends.torch.collection import CollectionScope
    from manabot.infra.profiler import Profiler
    from manabot.policy.spans import ObservationSelection
    from manabot.training.loops.self_play import SelfPlay
    from manabot.training.rollout.numerics import SampledRows


SEED = 40902
UPDATES = 5
EXACT_TRANSITIONS = 186
LEARNING_SEEDS = (40903, 40904)
LEARNING_UPDATES = (10, 20, 30)
LEARNING_MODES = ("w160l8-serial", "w160l8-pipelined")
LEARNING_BENCHMARK = f"mtg526-collection-held-out-{HEURISTIC_VERSION}"

type BenchSize = Literal["w160l8", "w384l8"]


@dataclass(frozen=True)
class Arm:
    size: BenchSize
    batch_closure: BatchClosure
    transitions: int
    rows: int


ARMS: dict[str, Arm] = {
    "w160l8-fresh-complete": Arm("w160l8", "complete-games", 64, 512),
    "w160l8-fresh-exact": Arm("w160l8", "exact-quota", EXACT_TRANSITIONS, 512),
    "w384l8-complete": Arm("w384l8", "complete-games", 64, 128),
    "w384l8-exact": Arm("w384l8", "exact-quota", EXACT_TRANSITIONS, 128),
}


class Config(trophies.Config):
    size: BenchSize
    batch_closure: BatchClosure
    transitions: int = Field(ge=1)
    workers: Literal[1, 2, 4] = 4
    sync_probe: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    collection_pipeline: bool = Field(
        default=False, exclude_if=lambda enabled: not enabled
    )


def _model_config(size: BenchSize) -> ModelConfig:
    base = model("w160l8").model_copy(update={"focus_film": True, "stream_norm": True})
    if size == "w384l8":
        return base.model_copy(
            update={"hidden_dim": 384, "attention_layers": 8, "num_attention_heads": 8}
        )
    return base


def _arm_config(
    arm: Arm,
    *,
    updates: int = UPDATES,
    threads: int = 2,
    workers: Literal[1, 2, 4] = 4,
    streams: int = 256,
    sync_probe: bool = False,
    collection_pipeline: bool = False,
    checkpoint_every: int | None = None,
) -> Config:
    return Config(
        size=arm.size,
        batch_closure=arm.batch_closure,
        transitions=arm.transitions,
        updates=updates,
        threads=threads,
        workers=workers,
        streams=streams,
        rows=arm.rows,
        checkpoint_every=updates if checkpoint_every is None else checkpoint_every,
        device="cuda",
        sync_probe=sync_probe,
        collection_pipeline=collection_pipeline,
    )


def settings(config: Config) -> SelfPlay:
    base = trophies.settings(config)
    return base.model_copy(
        update={
            "workers": config.workers,
            "transitions": config.transitions,
            "batch_closure": config.batch_closure,
            "collection_pipeline": config.collection_pipeline,
            "model": _model_config(config.size),
            "learning": learning("w64").model_copy(
                update={
                    "tau_scale": 0.1,
                    "iteration_schedule": IterationSchedule(
                        steps=2000,
                        reference_steps=10_000,
                    ),
                }
            ),
        }
    )


def _recipe(name: str) -> SelfPlay:
    return settings(_arm_config(ARMS[name]))


def w160l8_complete() -> SelfPlay:
    return _recipe("w160l8-fresh-complete")


def w160l8_exact() -> SelfPlay:
    return _recipe("w160l8-fresh-exact")


def w384l8_complete() -> SelfPlay:
    return _recipe("w384l8-complete")


def w384l8_exact() -> SelfPlay:
    return _recipe("w384l8-exact")


@contextmanager
def _probe_collection_sync(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    import torch

    from manabot.backends.torch.collection import CollectionScope

    sample = CollectionScope.sample
    pending = True

    def first_sample(
        scope: CollectionScope,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        nonlocal pending
        if not pending:
            return sample(scope, observation, profiler, execution_rows=execution_rows)
        pending = False
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                rows = sample(
                    scope, observation, profiler, execution_rows=execution_rows
                )
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        sites = Counter(
            f"{Path(warning.filename).name}:{warning.lineno}"
            for warning in captured
            if "synchronizing" in str(warning.message)
        )
        print(
            f"CUDA collection sync warnings for {len(rows.actions)} rows: {dict(sites)}",
            flush=True,
        )
        return rows

    with patch.object(CollectionScope, "sample", first_sample):
        yield


def train(config: Config) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    with (
        track(clocks=CLOCKS, config=config) as run,
        _probe_collection_sync(config.sync_probe),
    ):
        self_play(settings(config), run, updates=config.updates)


def training_jobs(
    revision: str | None = None,
    updates: int = UPDATES,
    hours: float = 1.0,
    usd_per_run: float = 1.50,
    threads: int = 2,
    workers: Literal[1, 2, 4] = 4,
    streams: int = 256,
    serial: Literal["reference", "native", "forward", "scoped", "pool"] | None = None,
    compare_cohorts: bool = False,
    cohort_size: Literal["w160l8", "w384l8"] | None = None,
    first_seed: int = SEED,
    seeds: int = 1,
    checkpoint_every: int | None = None,
) -> list[TrainingJob]:
    if seeds < 1:
        raise ValueError("seeds must be positive")
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if cohort_size is not None and not compare_cohorts:
        raise ValueError("cohort_size requires the cohort comparison")
    if compare_cohorts:
        if serial is not None:
            raise ValueError("select either the cohort comparison or a serial revision")
        arms = {
            f"{arm.size}-{mode}": (arm, mode == "pipelined")
            for arm in ARMS.values()
            if arm.batch_closure == "exact-quota"
            and (cohort_size is None or arm.size == cohort_size)
            for mode in ("serial", "pipelined")
        }
    elif serial is None:
        arms = {name: (arm, False) for name, arm in ARMS.items()}
    else:
        arms = {
            f"{arm.size}-{serial}": (arm, False)
            for arm in ARMS.values()
            if arm.batch_closure == "exact-quota"
        }
    return [
        TrainingJob(
            name=name,
            train=train,
            config=_arm_config(
                arm,
                updates=updates,
                threads=threads,
                workers=workers,
                streams=streams,
                sync_probe=serial in ("native", "forward"),
                collection_pipeline=pipelined,
                checkpoint_every=checkpoint_every,
            ),
            smoke=Config(
                size=arm.size,
                batch_closure=arm.batch_closure,
                transitions=4 if arm.batch_closure == "exact-quota" else 1,
                updates=2 if arm.batch_closure == "exact-quota" else 1,
                threads=1,
                workers=1,
                streams=2,
                rows=64,
                checkpoint_every=2,
                device="cpu",
                collection_pipeline=pipelined,
            ),
            environment=tuple(
                Variable(name=var, value=str(threads))
                for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            seeds=tuple(range(first_seed, first_seed + seeds)),
            repo=str(trophies.ROOT),
            revision=revision,
            setup=(
                machine_setup(" --extra artifacts --extra dev")
                + "uv run --no-sync pytest -q -ra tests/training/test_collection_readback.py\n"
                if arm.size == "w160l8" and (serial == "forward" or pipelined)
                else machine_setup(" --extra artifacts")
            ),
            inputs=(trophies.corpus_input(),),
            extras=("artifacts",),
            max_hours=hours,
            max_usd=Decimal(str(usd_per_run)),
            max_attempts=1,
        )
        for name, (arm, pipelined) in arms.items()
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    runs = {
        (run.launch, run.seed): run
        for run in state.runs
        if run.launch in LEARNING_MODES and run.seed in LEARNING_SEEDS
    }
    if len(runs) != len(LEARNING_MODES) * len(LEARNING_SEEDS):
        return []
    if any(
        not set(LEARNING_UPDATES).issubset(
            checkpoint.at.get("updates") for checkpoint in run.checkpoints
        )
        for run in runs.values()
    ):
        return []
    (job,) = trophies.held_out_jobs(
        tuple(runs.values()), heuristic_version=HEURISTIC_VERSION
    )
    checkpoints = tuple(
        checkpoint
        for checkpoint in job.checkpoints
        if checkpoint.at.get("updates") in LEARNING_UPDATES
    )
    return [
        job.model_copy(
            update={
                "name": LEARNING_BENCHMARK,
                "tournament": job.tournament.model_copy(
                    update={"name": LEARNING_BENCHMARK}
                ),
                "checkpoints": checkpoints,
            }
        )
    ]


def report() -> Report:
    return Report(
        clock="updates",
        labels={name: name for name in ARMS},
        score=Score(table="plays", value="score", reference=0.5),
        evals=(
            Curve(
                title="Score against the held-out heuristic",
                matches=Matches(tournament=LEARNING_BENCHMARK),
            ),
        ),
        perf=PERF,
        ml=ML,
    )
