"""Paired TLA kickstart training and held-out evaluation for MTG-575.

The two frozen source trees differ only in the teacher update module. Train
one run at a time on the same L4, then select both endpoints from the saved
clocks before playing any held-out deals.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
import math
import os
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Concatenate, Literal
from unittest.mock import patch

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Seating,
    checkpoint_player,
)
from etude.eval.source import digest_files
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.report import Crosstable, Matches, Report, Score, Series, markdown_file
from etude.spec import Input, Variable
from etude.train.read import read
from etude.train.tracking import track

from experiments import tla_trophies as trophies
from experiments.tla_frontier import model
from manabot.data import load_manifest
from manabot.eval.tla_control import DEALS, held_out_deal, play_batch, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel, file_sha256
from manabot.recipes.tla_trophy_cohort import LARGE_40902
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.learning import IterationSchedule, Kickstart
from manabot.training.panels import ML, PERF

if TYPE_CHECKING:
    from manabot.policy.protocol import BackendPolicy
    from manabot.training.loops.self_play import SelfPlay
    from manabot.training.rollout.collection import Collector
    from manabot.training.state.backend import SelfPlayLearner


type Arm = Literal["dense", "actor"]
type Opponents = tuple[CheckpointPlayer, CheckpointPlayer | Code]
SEEDS = (40901, 40902)
UPDATES = 40
CHECKPOINT_EVERY = 4
WALL_METRIC = "trial/checkpoint_wall_seconds"
BENCHMARK = "tla-teacher-actor-rows-agents-v1"
UPDATE_MODULE = "manabot/training/updates/damped_policy.py"
UPDATE_MODULE_DIGEST: dict[Arm, str] = {
    "dense": "7fd0fe3ec611ce0e7f557362a5c19844d7ae90c5559f0dcebc7b4bf13d49c75c",
    "actor": "ee1d257bd6cd4ffc4698b35bf81bf383b298ec771d27c67dfb9bb2c5858b72e7",
}


class Config(StrictModel):
    arm: Arm


def inputs() -> tuple[Input, Input]:
    pools = trophies.corpus_input()
    manifest = load_manifest()
    pool_source = manifest.stored(manifest.files[trophies.POOLS])
    teacher = LARGE_40902.player(2000).checkpoint.artifact
    local = os.environ.get("MTG575_INPUTS")
    if local is not None:
        # Etude still verifies both files against the pinned digests.
        directory = Path(local).resolve()
        pool_uri = (directory / "pools.json").as_uri()
        teacher_uri = (directory / "teacher.safetensors").as_uri()
    else:
        pool_uri = pool_source.uri
        teacher_uri = teacher.uri
    return pools.model_copy(update={"uri": pool_uri}), Input(
        name="teacher.safetensors",
        key=f"sha256/{teacher.sha256}",
        sha256=teacher.sha256,
        size_bytes=teacher.size_bytes,
        uri=teacher_uri,
    )


def settings(teacher: Path) -> SelfPlay:
    from manabot.infra.config import validate_training_model

    base = trophies.settings(
        trophies.Config(
            updates=UPDATES,
            threads=1,
            streams=256,
            rows=512,
            checkpoint_every=CHECKPOINT_EVERY,
        )
    )
    student = model("w64").model_copy(
        update={
            "hidden_dim": 384,
            "attention_layers": 8,
            "num_attention_heads": 6,
            "attention_feedforward_dim": 1536,
            "focus_film": True,
            "stream_norm": True,
        }
    )
    validate_training_model(student)
    learning = base.learning.model_copy(
        update={
            "value_lambda": 0.8,
            "filter_scope": "actor",
            "tau_scale": 0.1,
            "epochs": 1,
            "kickstart": Kickstart(
                policy_weight=0.2, value_weight=0.0, schedule="linear", fade_updates=200
            ),
            "iteration_schedule": IterationSchedule(steps=2000, reference_steps=10000),
        }
    )
    return base.model_copy(
        update={
            "workers": 4,
            "precision": "bf16",
            "teacher": teacher,
            "model": student,
            "learning": learning,
        }
    )


def train(config: Config) -> None:
    import torch

    from manabot.backends import resolve
    from manabot.training.loops import self_play

    if file_sha256(trophies.ROOT / UPDATE_MODULE) != UPDATE_MODULE_DIGEST[config.arm]:
        raise ValueError(
            f"checkout does not contain the pinned {config.arm} teacher update"
        )
    if not torch.cuda.is_available() or not torch.cuda.get_device_name().endswith("L4"):
        raise ValueError("the teacher strength trial requires an NVIDIA L4")

    with track(clocks=self_play.CLOCKS, config=config, strict=True) as run:
        if run.at("updates") != 0:
            raise ValueError("the matched wall-time trial requires a fresh run")
        start: float | None = None
        timed_updates: set[int] = set()
        step, publish = self_play.step, self_play.publish

        def start_at_first_step[**P](
            call: Callable[
                Concatenate[
                    SelfPlay, SelfPlayLearner, BackendPolicy | None, Collector, P
                ],
                dict[str, object],
            ],
        ) -> Callable[
            Concatenate[SelfPlay, SelfPlayLearner, BackendPolicy | None, Collector, P],
            dict[str, object],
        ]:
            def timed(
                settings: SelfPlay,
                learner: SelfPlayLearner,
                ema: BackendPolicy | None,
                collector: Collector,
                /,
                *args: P.args,
                **kwargs: P.kwargs,
            ) -> dict[str, object]:
                nonlocal start
                if start is None:
                    start = monotonic()
                row = call(settings, learner, ema, collector, *args, **kwargs)
                row["trial/update_wall_seconds"] = monotonic() - start
                if (errors := collector.game_error_state) is not None:
                    row["trial/game_attempts"] = errors.attempted
                    row["trial/game_errors"] = errors.crashed
                    row["trial/discarded_samples"] = errors.discarded_samples
                return row

            return timed

        def record_after_publish[**P](call: Callable[P, Path]) -> Callable[P, Path]:
            def timed(*args: P.args, **kwargs: P.kwargs) -> Path:
                path = call(*args, **kwargs)
                update = int(run.at("updates"))
                if start is not None and update not in timed_updates:
                    run.log(
                        {WALL_METRIC: monotonic() - start},
                        updates=update,
                        training_seconds=run.at("training_seconds"),
                        learner_transitions=run.at("learner_transitions"),
                    )
                    timed_updates.add(update)
                return path

            return timed

        resolved = settings(run.input("teacher.safetensors"))
        with (
            patch.object(self_play, "step", start_at_first_step(step)),
            patch.object(self_play, "publish", record_after_publish(publish)),
        ):
            self_play.self_play(
                resolved, run, updates=UPDATES, backend=resolve("torch")
            )


def training_jobs() -> list[TrainingJob[Config]]:
    digest = file_sha256(trophies.ROOT / UPDATE_MODULE)
    return [
        TrainingJob(
            name=arm,
            train=train,
            config=Config(arm=arm),
            repo=str(trophies.ROOT),
            seeds=SEEDS,
            inputs=inputs(),
            extras=("artifacts",),
            environment=tuple(
                Variable(name=name, value="1")
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            setup=machine_setup(" --extra artifacts"),
            max_hours=4,
            max_usd=Decimal("6.50"),
            max_attempts=1,
        )
        for arm, expected in UPDATE_MODULE_DIGEST.items()
        if digest == expected
    ]


@dataclass(frozen=True)
class TimedCheckpoint:
    record: CheckpointRecord
    seconds: float


def checkpoint_times(run: TrainingRunSummary) -> dict[int, TimedCheckpoint]:
    stored = run.stored
    if stored is None:
        raise ValueError(f"{run.address} needs stored checkpoint timings")
    points = stored.points(WALL_METRIC, clock="updates")
    if not len(points.x) and stored.blocks:
        # Etude's experiment discovery retains metric block locations and clocks.
        stored = read(stored.blocks[0].storage, stored.experiment, stored.name)
        points = stored.points(WALL_METRIC, clock="updates")
    seconds = dict(zip(points.x.tolist(), points.y.tolist(), strict=True))
    updates = tuple(range(CHECKPOINT_EVERY, UPDATES + 1, CHECKPOINT_EVERY))
    checkpoints = run.checkpoints.at("updates", *updates)
    times = [seconds.get(update, math.nan) for update in updates]
    if (
        sorted(checkpoint.at["updates"] for checkpoint in checkpoints) != list(updates)
        or any(
            not (checkpoint.file or "").endswith("-raw.safetensors")
            for checkpoint in checkpoints
        )
        or not all(math.isfinite(t) and t > 0 for t in times)
        or not all(earlier < later for earlier, later in zip(times, times[1:]))
    ):
        raise ValueError(
            f"{run.address} needs one timed raw checkpoint at each milestone"
        )
    return {
        int(record.at["updates"]): TimedCheckpoint(
            record, seconds[int(record.at["updates"])]
        )
        for record in checkpoints
    }


def endpoint(checkpoints: dict[int, TimedCheckpoint], seconds: float) -> int:
    return min(
        checkpoints,
        key=lambda update: (abs(checkpoints[update].seconds - seconds), update),
    )


def comparison_seatings(
    seed: int,
    actor: dict[int, TimedCheckpoint],
    dense: dict[int, TimedCheckpoint],
) -> list[Seating]:
    shared = min(actor[UPDATES].seconds, dense[UPDATES].seconds)
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    seatings: list[Seating] = []
    matchups: dict[tuple[str, str], tuple[str, Opponents, list[str]]] = {}
    for comparison, actor_update, dense_update in (
        ("equal-updates", UPDATES, UPDATES),
        ("equal-time", endpoint(actor, shared), endpoint(dense, shared)),
    ):
        candidate = checkpoint_player(actor[actor_update].record.ref)
        control = checkpoint_player(dense[dense_update].record.ref)
        for label, first, second in (
            ("head-to-head", candidate, control),
            ("actor-heuristic", candidate, heuristic),
            ("dense-heuristic", control, heuristic),
        ):
            key = (
                first.checkpoint.key,
                second.checkpoint.key
                if isinstance(second, CheckpointPlayer)
                else second.name,
            )
            _, _, tags = matchups.setdefault(key, (label, (first, second), []))
            tags.append(f"{comparison}-{seed}")
    for label, players, tags in matchups.values():
        seatings.extend(
            Seating(
                name=f"{tags[0]}-{label}-deal-{deal + 1}",
                players=players,
                config=held_out_deal(deal),
                games=1,
                seeds="one",
                tags=tuple(tags),
            )
            for deal in range(DEALS)
        )
    return seatings


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    finished = [
        run
        for run in state.runs
        if run.launch in UPDATE_MODULE_DIGEST
        and run.seed in SEEDS
        and run.state == "finished"
    ]
    cohort = {(run.launch, run.seed): run for run in finished}
    if len(cohort) != len(finished):
        raise ValueError(
            "the strength trial requires one finished run per arm and seed"
        )
    if len(cohort) != 2 * len(SEEDS):
        return []
    seatings = tuple(
        seating
        for seed in SEEDS
        for seating in comparison_seatings(
            seed,
            checkpoint_times(cohort["actor", seed]),
            checkpoint_times(cohort["dense", seed]),
        )
    )
    pools, _ = inputs()
    return [
        EvalJob(
            play_batch=play_batch,
            tournament=Benchmark(
                name=BENCHMARK,
                environment=Environment(
                    name=BENCHMARK,
                    files=digest_files(
                        tuple(
                            trophies.ROOT / name
                            for name in (
                                "experiments/tla_teacher_actor_rows.py",
                                "manabot/eval/tla_control.py",
                                "manabot/eval/pairing.py",
                                "manabot/eval/batch_play.py",
                                "manabot/recipes/tla_trophy_pools.py",
                            )
                        )
                    ),
                    config={
                        "pools": pools.sha256,
                        "heuristic_version": HEURISTIC_VERSION,
                    },
                ),
                seatings=seatings,
            ),
            inputs=(pools,),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=3,
            max_usd=Decimal("5"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        title="The TLA teacher only needs to see actor rows",
        summary=(
            "Teacher forwarding on actor rows cut time to update 40 by "
            "32.8% and 40.5% across two seeds, with no clear equal-update strength gap."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("throughput", "training", "kickstart", "teacher", "tla"),
        revisit=(
            "Later checkpoints and more seeds can resolve small strength differences.",
            "Teacher precision or the share of selected actor rows changes materially.",
        ),
        lead=Series(
            title="Elapsed time to checkpoint",
            keys=(WALL_METRIC,),
            unit="seconds",
            caption="Actor-row runs got to update 40 sooner on both training seeds.",
        ),
        body=markdown_file("reports/tla_teacher_actor_rows.md"),
        baseline="dense",
        score=Score(table="plays", value="score", reference=0.5, unit="games"),
        evals=tuple(
            Crosstable(
                title=f"{comparison} · seed {seed}",
                matches=Matches(tag=f"{comparison}-{seed}"),
            )
            for comparison in ("equal-updates", "equal-time")
            for seed in SEEDS
        ),
        perf=PERF,
        ml=ML,
    )
