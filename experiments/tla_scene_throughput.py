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
type Panel = Literal["time", "updates", "scene", "v11", "partner"]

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
SCENE_CEILING = 500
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
    stage: Literal["strength", "timing"] = "strength",
) -> list[TrainingJob]:
    if stage == "timing":
        return [timing_job(revision)]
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
                config=recipe(family, SCENE_CEILING if family == "scene" else ENDPOINT),
                smoke=recipe(family, 1).model_copy(
                    update={"device": "cpu", "streams": 2, "workers": 2}
                ),
                seeds=SEEDS,
                repo=str(frontier.ROOT),
                revision=revision,
                setup=setup,
                max_hours=3.25,
                max_usd=Decimal("2.45"),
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

    seed: int
    panel: Panel
    update: int
    candidate: CheckpointRecord | None
    opponent: CheckpointRecord | Code | None
    missing_reason: str | None = None
    last_scene_seconds: float | None = None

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
                name=seating_name(self.seed, self.panel, self.update, index),
                players=(candidate, opponent),
                config=held_out_deal(index),
                games=1,
                seeds="one",
            )


def seating_name(seed: int, panel: Panel, update: int, deal: int) -> str:
    point = {
        "time": f"equal time v11 u{update}",
        "updates": f"equal update u{update}",
        "scene": f"scene u{update} vs native-v4",
        "v11": f"v11 u{update} vs native-v4",
        "partner": f"scene partner of v11 u{update} vs native-v4",
    }[panel]
    return f"seed {seed} {point} deal {deal}"


def time_comparison(
    seed: int,
    update: int,
    anchor: CheckpointRecord | None,
    scene: Sequence[CheckpointRecord],
    *,
    ended: bool,
) -> Comparison:
    budget = active_seconds(anchor) if anchor is not None else None
    last = max(
        (seconds for point in scene if (seconds := active_seconds(point)) is not None),
        default=None,
    )
    partner = None
    if anchor is None:
        reason = "v11 raw anchor unavailable"
    elif budget is None:
        reason = "v11 anchor has no active training clock"
    elif not ended and (last is None or last < budget):
        # Wait until no later raw milestone can land inside the budget.
        reason = "Scene still approaching the anchor budget"
    else:
        partner = equal_time_partner(anchor, scene)
        reason = (
            None if partner is not None else "No Scene raw milestone in the 5% window"
        )
    return Comparison(seed, "time", update, partner, anchor, reason, last)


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
            point = time_comparison(
                seed,
                update,
                by_update["v11"].get(update),
                scene,
                ended=scene_run is not None and scene_run.ended,
            )
            if point.candidate is not None:
                partners[update] = point.candidate
            yield point
        yield Comparison(
            seed,
            "updates",
            ENDPOINT,
            by_update["scene"].get(ENDPOINT),
            by_update["v11"].get(ENDPOINT),
        )
        for family in FAMILIES:
            for update in PROGRESS:
                yield Comparison(
                    seed,
                    family,
                    update,
                    by_update[family].get(update),
                    heuristic,
                )
        for anchor, partner in partners.items():
            yield Comparison(seed, "partner", anchor, partner, heuristic)


def clock_label(seconds: float | None) -> str:
    return "Unavailable" if seconds is None else f"{seconds:,.2f} s"


def checkpoint_label(point: CheckpointRecord | Code | None) -> str:
    if isinstance(point, Code):
        return "native-v4"
    if point is None:
        return "Missing"
    return (
        f"u{frontier.checkpoint_update(point)} at {clock_label(active_seconds(point))}, "
        f"`{point.artifact.sha256}`"
    )


def equal_time_table(state: ExperimentState) -> str:
    """Write the admission ledger even when a Scene partner cannot be played."""
    rows = [
        "| Seed | v11 anchor | v11 raw checkpoint | Scene raw checkpoint | Last Scene clock | Admission |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for point in comparison_schedule(state):
        if point.panel == "time":
            rows.append(
                f"| {point.seed} | u{point.update} | {checkpoint_label(point.opponent)} "
                f"| {checkpoint_label(point.candidate)} | {clock_label(point.last_scene_seconds)} "
                f"| {point.missing_reason or 'Admitted'} |"
            )
    return "\n".join(rows)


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


def curve_matches(
    seed: int, panel: Panel, updates: Sequence[int]
) -> tuple[Matches, ...]:
    return tuple(
        Matches(seating=seating_name(seed, panel, update, index))
        for update in updates
        for index in DEAL_INDICES
    )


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
                    matches=curve_matches(seed, "time", ANCHORS),
                ),
                Curve(
                    title=f"Equal updates, seed {seed}",
                    matches=curve_matches(seed, "updates", (ENDPOINT,)),
                ),
                *(
                    Curve(
                        title=f"{family} vs native-v4, seed {seed}",
                        matches=curve_matches(seed, family, PROGRESS)
                        + (
                            curve_matches(seed, "partner", ANCHORS)
                            if family == "scene"
                            else ()
                        ),
                    )
                    for family in FAMILIES
                ),
            )
        ),
        ml=ML,
        perf=PERF,
    )
