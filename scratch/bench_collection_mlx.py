"""Run the L4 collection recipe locally on MLX with a shorter update quota.

Use `etude train` with this file from each historical checkout. Retain the
ordinary Etude rows. The policy sample timer includes MLX's final draw and
readback, which are outside its built-in forward timer.
"""

from time import perf_counter
from unittest.mock import patch

from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from experiments.collection_overlap import BenchSize, w160l8_exact, w384l8_exact
from experiments.tla_trophies import corpus_input
from manabot.backends import resolve
from manabot.backends.mlx.collection import CollectionScope
from manabot.infra.profiler import Profiler
from manabot.policy.spans import ObservationSelection
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.rollout.numerics import SampledRows


class Config(BaseModel):
    size: BenchSize
    updates: int = 4
    transitions: int = 64


def train(config: Config) -> None:
    recipe = {"w160l8": w160l8_exact, "w384l8": w384l8_exact}[config.size]()
    # Validate as a fresh config at the ordinary training boundary.
    values = recipe.model_dump()
    values.update(
        device="mps", transitions=config.transitions, checkpoint_every=config.updates
    )
    settings = SelfPlay.model_validate(values)
    sample = CollectionScope.sample

    def timed_sample(
        scope: CollectionScope,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows:
        start = perf_counter()
        result = sample(scope, observation, profiler, execution_rows=execution_rows)
        profiler.record("MLX policy sample", perf_counter() - start)
        return result

    with (
        track(clocks=CLOCKS, config=config) as run,
        patch.object(CollectionScope, "sample", timed_sample),
    ):
        self_play(settings, run, updates=config.updates, backend=resolve("mlx"))


def training_jobs() -> list[TrainingJob]:
    inputs = (corpus_input(),)
    sizes: tuple[BenchSize, ...] = ("w160l8", "w384l8")
    return [
        TrainingJob(
            name=size,
            train=train,
            config=Config(size=size),
            seeds=(40902,),
            inputs=inputs,
        )
        for size in sizes
    ]
