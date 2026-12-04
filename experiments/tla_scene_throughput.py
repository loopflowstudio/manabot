"""Compare raw Scene and v11 policies on deck-disjoint TLA deals.

The 16-stream frontier recipe supplies both learners. Equal-time opponents
come from stored active training clocks before any outcomes are read.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, Code, Match, Seating, checkpoint_player
from etude.eval.result import Emit
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.report import Curve, Matches, Report, Score

from experiments import tla_frontier as frontier
from experiments.tla_scene_timing import timing_job
from manabot.eval.agents import resident_policies
from manabot.eval.batch_play import play_resolved, resolve_pairings
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    trophy_environment,
    trophy_heuristic,
)
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import process_fingerprints
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.training.panels import ML, PERF

type Family = Literal["scene", "v11"]

ARENA = "tla-scene-throughput-agents-v1"
CORPUS_SHA256 = "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb"
DEAL_INDICES = (
    0,
    1,
    2,
    3,
    4,
    7,
    9,
    10,
    11,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    28,
    29,
    31,
    32,
    33,
    34,
    36,
    37,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    66,
    67,
    68,
    69,
    70,
    71,
    72,
    73,
)
FAMILIES: tuple[Family, ...] = ("scene", "v11")
SMOKE_SEED = 60901
SEEDS = (60903, 60904)
ENDPOINT = 400
ANCHORS = (200, ENDPOINT)
PROGRESS = (100, 200, 300, ENDPOINT)
EXPORT_EVERY = 5


def recipe(family: Family, updates: int) -> frontier.FrontierConfig:
    return frontier.FrontierConfig(
        size=frontier.SMALL,
        updates=updates,
        streams=16,
        policy_input=family,
        checkpoint_every=EXPORT_EVERY,
        checkpoint_weights="raw",
        unreadable_threshold=0.01 if family == "scene" else 0,
    )


def training_jobs(
    revision: str = "HEAD",
    scene_updates: int = ENDPOINT,
    stage: Literal["strength", "timing"] = "strength",
) -> list[TrainingJob]:
    if stage == "timing":
        return [timing_job(revision)]
    if scene_updates < ENDPOINT:
        raise ValueError(f"Scene must target at least {ENDPOINT} updates")
    setup = machine_setup(" --extra artifacts")
    smoke_config = recipe("scene", 10)
    return [
        TrainingJob(
            name="scene-smoke",
            train=frontier.train_input_comparison,
            config=smoke_config,
            smoke=recipe("scene", 1).model_copy(
                update={"device": "cpu", "streams": 2, "workers": 2}
            ),
            seeds=(SMOKE_SEED,),
            repo=str(frontier.ROOT),
            revision=revision,
            setup=setup + "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
            "tests/training/test_scene_self_play.py "
            "-k train_mode_collection_and_learner_agree\n",
            max_hours=0.5,
            max_usd=Decimal("0.80"),
            max_attempts=2,
        ),
        *(
            TrainingJob(
                name=family,
                train=frontier.train_input_comparison,
                config=recipe(family, scene_updates if family == "scene" else ENDPOINT),
                smoke=recipe(family, 1).model_copy(
                    update={"device": "cpu", "streams": 2, "workers": 2}
                ),
                seeds=SEEDS,
                repo=str(frontier.ROOT),
                revision=revision,
                setup=setup,
                max_hours=3,
                max_usd=Decimal("2.30"),
                max_attempts=1,
            )
            for family in FAMILIES
        ),
    ]


def active_seconds(checkpoint: CheckpointRecord) -> float | None:
    seconds = checkpoint.at.get("training_seconds")
    return (
        seconds if seconds is not None and isfinite(seconds) and seconds > 0 else None
    )


def equal_time_partner(
    anchor: CheckpointRecord, scene: Sequence[CheckpointRecord]
) -> CheckpointRecord | None:
    """Pick the latest raw milestone in the one-sided 5% window."""
    budget = active_seconds(anchor)
    if budget is None:
        return None
    return max(
        (
            point
            for point in scene
            if (seconds := active_seconds(point)) is not None
            and 0.95 * budget <= seconds <= budget
        ),
        key=frontier.checkpoint_update,
        default=None,
    )


def raw_checkpoints(run: TrainingRunSummary | None) -> tuple[CheckpointRecord, ...]:
    if run is None:
        return ()
    return tuple(
        point
        for point in run.checkpoints
        if point.name.endswith("-raw.safetensors") and point.at.get("updates", 0) > 0
    )


@dataclass(frozen=True)
class Comparison:
    """An expected panel point. An absent checkpoint leaves it unscored."""

    name: str
    tag: str
    candidate: CheckpointRecord | None
    opponent: CheckpointRecord | Code | None

    def seatings(self) -> Iterator[Seating[Deal]]:
        if self.candidate is None or self.opponent is None:
            return
        opponent = (
            self.opponent
            if isinstance(self.opponent, Code)
            else checkpoint_player(self.opponent.ref)
        )
        candidate = checkpoint_player(self.candidate.ref)
        for index in DEAL_INDICES:
            yield Seating(
                name=f"{self.name} deal {index}",
                players=(candidate, opponent),
                config=held_out_deal(index),
                games=1,
                tags=(self.tag,),
                seeds="one",
            )


def comparison_schedule(state: ExperimentState) -> Iterator[Comparison]:
    heuristic = trophy_heuristic("native-v4")
    for seed in SEEDS:
        scene_run = frontier.one_run(state, "scene", seed=seed)
        scene = raw_checkpoints(scene_run)
        by_update = {
            family: {frontier.checkpoint_update(point): point for point in points}
            for family, points in (
                ("scene", scene),
                ("v11", raw_checkpoints(frontier.one_run(state, "v11", seed=seed))),
            )
        }
        partners: dict[int, CheckpointRecord] = {}
        for update in ANCHORS:
            anchor = by_update["v11"].get(update)
            # While Scene is still approaching the budget, wait for its final
            # admissible partner so an incremental eval never seats a provisional one.
            budget = active_seconds(anchor) if anchor is not None else None
            covered = budget is not None and any(
                (seconds := active_seconds(point)) is not None and seconds >= budget
                for point in scene
            )
            partner = (
                equal_time_partner(anchor, scene)
                if anchor is not None and (covered or (scene_run and scene_run.ended))
                else None
            )
            if partner is not None:
                partners[frontier.checkpoint_update(partner)] = partner
            yield Comparison(
                f"seed {seed} equal time v11 u{update}", f"time-{seed}", partner, anchor
            )
        yield Comparison(
            f"seed {seed} equal update u{ENDPOINT}",
            f"update-{seed}",
            by_update["scene"].get(ENDPOINT),
            by_update["v11"].get(ENDPOINT),
        )
        for family in FAMILIES:
            points = {update: by_update[family].get(update) for update in PROGRESS}
            if family == "scene":
                points.update(partners)
            for update, point in sorted(points.items()):
                yield Comparison(
                    f"seed {seed} {family} u{update} vs native-v4",
                    f"native-v4-{family}-{seed}",
                    point,
                    heuristic,
                )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    path = corpus_path()

    def spec_for(match: Match[Deal]) -> PairingSpec:
        return held_out_pairing(
            Deal.model_validate(match.config), path, CORPUS_SHA256, arena=ARENA
        )

    play_resolved(
        resolve_pairings(matches, emit, spec_for),
        emit,
        policies=resident_policies("cpu"),
        slots=VECTOR_SLOTS,
        replay_workers=REPLAY_WORKERS,
        execution={**process_fingerprints(), "backend": "torch", "device": "cpu"},
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    comparisons = [
        point
        for point in comparison_schedule(state)
        if point.candidate is not None and point.opponent is not None
    ]
    if not comparisons:
        return []
    environment = trophy_environment(CORPUS_SHA256)
    checkpoints = {
        policy.key: policy
        for point in comparisons
        for policy in (point.candidate, point.opponent)
        if isinstance(policy, CheckpointRecord)
    }
    return [
        EvalJob(
            tournament=Benchmark(
                name=ARENA,
                environment=environment.model_copy(
                    update={
                        "name": ARENA,
                        "config": {
                            **environment.config,
                            "backend": "torch-cpu-float32",
                        },
                    }
                ),
                seatings=tuple(
                    seating for point in comparisons for seating in point.seatings()
                ),
            ),
            play_batch=play_batch,
            checkpoints=tuple(checkpoints.values()),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=1.75,
            max_usd=Decimal("2.00"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        score=Score(table="plays", value="score", reference=0.5, unit="games"),
        clock="updates",
        evals=tuple(
            curve
            for seed in SEEDS
            for curve in (
                Curve(
                    title=f"Equal active time, seed {seed}",
                    matches=Matches(tag=f"time-{seed}"),
                ),
                Curve(
                    title=f"Equal updates, seed {seed}",
                    matches=Matches(tag=f"update-{seed}"),
                ),
                *(
                    Curve(
                        title=f"{family} vs native-v4, seed {seed}",
                        matches=Matches(tag=f"native-v4-{family}-{seed}"),
                    )
                    for family in FAMILIES
                ),
            )
        ),
        ml=ML,
        perf=PERF,
    )
