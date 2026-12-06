"""Compare raw Scene and v11 policies on deck-disjoint TLA deals.

The 16-stream frontier recipe supplies both learners. Equal-time opponents
come from stored active training clocks before any outcomes are read.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from pathlib import Path
import re
from typing import TYPE_CHECKING, Literal, overload

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.query import read_blobs, statsdb
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Match,
    Seating,
    TournamentRun,
    assemble,
    checkpoint_player,
)
from etude.eval.result import Emit
from etude.experiment import state_of
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.report import Report, Series, markdown_file
from etude.run import RunListing
from etude.storage import Storage, storage_from_uri
from etude.train.read import read_all
import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter

from experiments import tla_frontier as frontier
from experiments.tla_scene_timing import PARITY_CHECK, timing_job
from manabot.env.failures import ActionCutoffCounts
from manabot.eval.agents import resident_policies
from manabot.eval.batch_play import play_resolved, resolve_pairings
from manabot.eval.pairing import PairingSpec
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.tla_control import EndpointDeal, read_endpoint_deals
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
from manabot.sim.card_evidence import (
    EvidenceRef,
    GameEvidence,
    evidence_key,
    read_evidence,
)
from manabot.training.panels import ML, PERF

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

type Family = Literal["scene", "v11"]
type Panel = Literal["time", "updates", "scene", "v11", "partner"]

EXPERIMENT = "tla_scene_throughput"
ARENA = "tla-scene-throughput-agents-v1"
SCORED_RUN = f"{ARENA}-72817fda9529"
CORPUS_SHA256 = "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb"
# These ten held-out deals contain a main deck from the training roster.
DEAL_INDICES = tuple(
    i for i in range(74) if i not in {5, 6, 8, 15, 26, 27, 30, 35, 38, 49}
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

    def job(
        family: Family,
        updates: int,
        *,
        name: str | None = None,
        seeds: tuple[int, ...] = SEEDS,
        hours: float = 3.25,
        usd: str = "2.45",
        attempts: int = 1,
        setup_check: str = "",
    ) -> TrainingJob:
        return TrainingJob(
            name=name or family,
            train=frontier.train_input_comparison,
            config=recipe(family, updates),
            smoke=recipe(family, 1).model_copy(
                update={"device": "cpu", "streams": 2, "workers": 2}
            ),
            seeds=seeds,
            repo=str(frontier.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts") + setup_check,
            max_hours=hours,
            max_usd=Decimal(usd),
            max_attempts=attempts,
        )

    return [
        job(
            "scene",
            10,
            name="scene-smoke",
            seeds=(SMOKE_SEED,),
            hours=0.5,
            usd="0.80",
            attempts=2,
            setup_check=PARITY_CHECK,
        ),
        job("scene", SCENE_CEILING),
        job("v11", ENDPOINT),
    ]


def active_seconds(checkpoint: CheckpointRecord | CheckpointRef) -> float | None:
    seconds = checkpoint.at.get("training_seconds")
    return (
        seconds if seconds is not None and isfinite(seconds) and seconds > 0 else None
    )


def raw_checkpoints(
    run: TrainingRunSummary | None, *, through_update: int | None = None
) -> tuple[CheckpointRecord, ...]:
    if run is None:
        return ()
    points = []
    for point in run.checkpoints:
        update = point.at.get("updates", 0)
        if not point.name.endswith("-raw.safetensors") or update <= 0:
            continue
        if through_update is None or update <= through_update:
            points.append(point)
        if through_update is not None and update >= through_update:
            break
    return tuple(points)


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
        partner = max(
            (
                point
                for point in scene
                if (seconds := active_seconds(point)) is not None
                and 0.95 * budget <= seconds <= budget
            ),
            key=frontier.checkpoint_update,
            default=None,
        )
        reason = (
            None if partner is not None else "No Scene raw milestone in the 5% window"
        )
    return Comparison(seed, "time", update, partner, anchor, reason, last)


def comparison_schedule(
    state: ExperimentState, *, sealed: bool = False
) -> Iterator[Comparison]:
    """Use the available history or stop at the sealed run's final raw updates."""
    heuristic = trophy_heuristic("native-v4")
    for seed in SEEDS:
        scene_run = frontier.one_run(state, "scene", seed=seed)
        scene = raw_checkpoints(
            scene_run, through_update=SCENE_CEILING if sealed else None
        )
        v11 = raw_checkpoints(
            frontier.one_run(state, "v11", seed=seed),
            through_update=ENDPOINT if sealed else None,
        )
        by_update = {
            family: {frontier.checkpoint_update(point): point for point in points}
            for family, points in (("scene", scene), ("v11", v11))
        }
        anchors = [
            time_comparison(
                seed,
                update,
                by_update["v11"].get(update),
                scene,
                ended=sealed or (scene_run is not None and scene_run.ended),
            )
            for update in ANCHORS
        ]
        yield from anchors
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
        for point in anchors:
            yield Comparison(seed, "partner", point.update, point.candidate, heuristic)


def clock_label(seconds: float | None) -> str:
    return "Unavailable" if seconds is None else f"{seconds:,.2f} s"


def checkpoint_label(point: CheckpointRecord | CheckpointRef | None) -> str:
    if point is None:
        return "Missing"
    return (
        f"u{frontier.checkpoint_update(point)} at {clock_label(active_seconds(point))}, "
        f"`{point.artifact.sha256}`"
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


@dataclass(frozen=True)
class GameReceipt:
    replayed: bool
    dropped_actions: int
    unreadable: bool


@dataclass(frozen=True)
class DealGames:
    delivery: EndpointDeal
    scores: list[float | None] = field(default_factory=list)
    receipts: dict[int, GameReceipt] = field(default_factory=dict)

    @property
    def replayed_score(self) -> float | None:
        if self.receipts.keys() == {0, 1, 2, 3} and all(
            game.replayed for game in self.receipts.values()
        ):
            return self.delivery.score
        return None


CUTOFF_COUNTS = TypeAdapter(dict[str, ActionCutoffCounts])


def game_receipt(game: GameEvidence) -> GameReceipt:
    context = game.trace.context
    cutoff = context.policy_action_cutoff
    counts = CUTOFF_COUNTS.validate_python(
        cutoff.get("counts_by_kind") if isinstance(cutoff, dict) else {}
    )
    failure = context.failure
    return GameReceipt(
        replayed=game.replay.get("passed") is True and game.replay.get("games") == 1,
        dropped_actions=sum(count.dropped_actions for count in counts.values()),
        unreadable=isinstance(failure, str)
        and re.search(r"unreadable|SceneReadFailure", failure, re.I) is not None,
    )


def read_deal_games(
    db: DuckDBPyConnection,
    storage: Storage,
    deliveries: Sequence[EndpointDeal],
) -> dict[str, DealGames]:
    """Read outcome counts and Command receipts from the selected deliveries."""
    games = {
        deal.match.key: DealGames(deal) for deal in deliveries if deal.run is not None
    }
    if not games:
        return {}
    tables = {name for (name,) in db.execute("show tables").fetchall()}
    keys = list(games)
    runs = [deal.delivery.run for deal in games.values()]
    held = "(select unnest(?::varchar[]) as run, unnest(?::varchar[]) as match)"
    if "plays" in tables:
        for match, score in db.execute(
            f"""
            select match, case when p.valid then p.score end
            from plays p join {held} held using (run, match)
            where p.seat = 0
            """,
            [runs, keys],
        ).fetchall():
            games[match].scores.append(score)

    if "card_plays" in tables:
        references: dict[str, list[tuple[str, EvidenceRef]]] = defaultdict(list)
        for match, game, digest, size in db.execute(
            f"""
            select distinct match, c.game, c.evidence_sha256, c.evidence_bytes
            from card_plays c join {held} held using (run, match)
            join blobs b using (run, match)
            where c.seat = 0 and c.evidence_sha256 = b.sha256
            """,
            [runs, keys],
        ).fetchall():
            references[digest].append(
                (
                    match,
                    EvidenceRef(
                        path=evidence_key(digest), sha256=digest, bytes=size, game=game
                    ),
                )
            )
        for digest, body in read_blobs(db, storage, references):
            for match, reference in references[digest]:
                game = read_evidence(body, reference)
                deal = games[match]
                expected = Deal.model_validate(deal.delivery.match.config)
                if game.deal != expected.seed or game.leg in deal.receipts:
                    raise ValueError(f"unexpected replay leg {game.game} for {match}")
                deal.receipts[game.leg] = game_receipt(game)
    return games


def raw_update(checkpoint: CheckpointRef | None) -> str:
    return (
        "Missing"
        if checkpoint is None
        else f"u{frontier.checkpoint_update(checkpoint)}"
    )


def score_row(
    matches: Sequence[Match[Deal]],
    games: dict[str, DealGames],
    resamples: NDArray[np.int64],
) -> str:
    if not matches:
        return "— | — | 0/0/0 | — | —"
    complete = []
    scores = []
    receipts = []
    for match in matches:
        played = games.get(match.key)
        if played is None:
            continue
        scores.extend(played.scores)
        receipts.extend(played.receipts.values())
        if (score := played.replayed_score) is not None:
            complete.append(score)
    deals = len(DEAL_INDICES)
    if len(complete) == deals:
        ci = bootstrap_mean_interval(complete, resamples)
        result = f"{ci.mean:.1%} ({ci.lower:.1%}–{ci.upper:.1%})"
    else:
        result = f"Incomplete ({len(complete)}/{deals} deals)"
    outcomes = "/".join(str(scores.count(score)) for score in (1.0, 0.5, 0.0))
    counts = f"{len(scores)}/{len(scores) - scores.count(None)}/{sum(g.replayed for g in receipts)}"
    cutoff = f"{sum(g.dropped_actions > 0 for g in receipts)} ({sum(g.dropped_actions for g in receipts)})"
    unreadable = sum(g.unreadable for g in receipts)
    return f"{result} | {outcomes} | {counts} | {cutoff} | {unreadable}"


@overload
def report() -> Report: ...


@overload
def report(*, source: Path | str) -> str: ...


def report(*, source: Path | str | None = None) -> Report | str:
    """Declare Etude's training panels or render the sealed whole-deal tables."""
    if source is None:
        return Report(
            title="Scene throughput and playing strength on the L4",
            summary=(
                "Eager Scene took 0.837× v11's active time per row on the same L4. "
                "Chunk-wide preparation saved more time, while BF16 critic parity "
                "remained open."
            ),
            tier="experiment",
            verdict="promoted",
            tags=("scene", "tla", "throughput", "l4", "bf16"),
            revisit=(
                "Resolve wide-model BF16 critic parity before timing new kernels.",
                "Complete more late equal-time strength pairs before claiming a playing edge.",
            ),
            lead=Series(
                title="Observation preparation during strength runs",
                keys=("time/collection/observation_preparation",),
                unit="seconds",
                jobs=("scene", "v11"),
                caption="Scene's same-host speed advantage came mostly from inference and action selection, not cheaper preparation.",
            ),
            body=markdown_file("reports/tla_scene_throughput.md"),
            clock="updates",
            evals=(),
            ml=ML,
            perf=PERF,
        )

    storage = storage_from_uri(source)
    listing = RunListing.read(storage)
    state = state_of(
        read_all(listing, EXPERIMENT, metrics=frozenset()), EXPERIMENT, retained=()
    )
    held = [
        key
        for folder in listing.folders.get(SCORED_RUN, ())
        if (key := folder + "tournament.json") in listing.objects
    ]
    if len(held) != 1:
        raise ValueError(
            f"expected one stored tournament for {SCORED_RUN}, found {len(held)}"
        )
    tournament = TournamentRun.model_validate_json(storage.get(held[0]))
    seatings: dict[str, list[Match]] = defaultdict(list)
    for call in assemble([tournament]).schedule():
        assert call.seating is not None
        seatings[call.seating].append(call.match)
    matches = {match.key: match for seating in seatings.values() for match in seating}
    with statsdb(EXPERIMENT, storage) as db:
        deliveries = read_endpoint_deals(
            list(matches.values()),
            db=db,
            environment=tournament.tournament.environment,
            run=SCORED_RUN,
        )
        games = read_deal_games(db, storage, deliveries)

    return strength_tables(comparison_schedule(state, sealed=True), seatings, games)


def strength_tables(
    comparisons: Iterator[Comparison],
    seatings: dict[str, list[Match]],
    games: dict[str, DealGames],
) -> str:
    admission = [
        "### Equal-time admission",
        "",
        "| Seed | v11 anchor | v11 raw checkpoint | Scene raw checkpoint | Last Scene clock | Admission |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    head_to_head = [
        "#### Scene vs v11",
        "",
        "| Seed | Comparison | Scene | v11 | Scene score (95% interval) | W/D/L | Games | Cutoffs (offers) | Unreadable |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    progress = [
        "#### Progress against `native-v4`",
        "",
        "| Seed | Raw policy | Scene partner of | Score (95% interval) | W/D/L | Games | Cutoffs (offers) | Unreadable |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    checkpoints = [
        "#### Scored checkpoints",
        "",
        "| Seed | Raw policy | Active seconds | Raw SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    progress_rows = []
    scored_checkpoints: dict[tuple[int, Family, int], CheckpointRef] = {}
    # Every comparison uses the same resample indices in frozen deal order.
    deals = len(DEAL_INDICES)
    resamples = np.random.default_rng(6510).integers(0, deals, (2000, deals))
    # The schedule supplies expected panel positions, including gaps. Played
    # checkpoints always come from the sealed seating at that position.
    for point in comparisons:
        seed, panel, update = point.seed, point.panel, point.update
        schedule = [
            match
            for index in DEAL_INDICES
            for match in seatings.get(seating_name(seed, panel, update, index), ())
        ]
        if panel == "partner" and not schedule:
            continue
        candidate = opponent = None
        if schedule:
            first, second = schedule[0].players
            assert isinstance(first, CheckpointPlayer)
            candidate = first.checkpoint
            if isinstance(second, CheckpointPlayer):
                opponent = second.checkpoint
        if panel == "time":
            if not schedule:
                assert not isinstance(point.opponent, Code)
                opponent = point.opponent.ref if point.opponent else None
            status = (
                "Admitted"
                if schedule
                else point.missing_reason or "No recorded seating"
            )
            admission.append(
                f"| {seed} | u{update} | {checkpoint_label(opponent)} "
                f"| {checkpoint_label(candidate)} | {clock_label(point.last_scene_seconds)} "
                f"| {status} |"
            )
        row = score_row(schedule, games, resamples)
        if panel in ("time", "updates"):
            comparison = "Equal time" if panel == "time" else "Equal updates"
            head_to_head.append(
                f"| {seed} | {comparison} | {raw_update(candidate)} | {raw_update(opponent)} | {row} |"
            )
        else:
            family = "scene" if panel == "partner" else panel
            anchor = f"v11 u{update}" if panel == "partner" else "—"
            scored_update = (
                frontier.checkpoint_update(candidate) if candidate else update
            )
            if candidate is not None and any(match.key in games for match in schedule):
                scored_checkpoints[seed, family, scored_update] = candidate
            progress_rows.append(
                (
                    seed,
                    family,
                    scored_update,
                    f"| {seed} | {family} {raw_update(candidate)} | {anchor} | {row} |",
                )
            )
    for (seed, family, update), policy in sorted(scored_checkpoints.items()):
        seconds = active_seconds(policy)
        clock = f"{seconds:,.2f}" if seconds is not None else "Unavailable"
        checkpoints.append(
            f"| {seed} | {family} u{update} | {clock} | `{policy.artifact.sha256}` |"
        )
    return "\n\n".join(
        (
            "\n".join(admission),
            "\n".join(head_to_head),
            "\n".join(progress + [row for *_, row in sorted(progress_rows)]),
            "\n".join(checkpoints),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the sealed Scene comparison as Markdown."
    )
    parser.add_argument(
        "--source", required=True, help="Etude results directory or bucket URI"
    )
    args = parser.parse_args()
    print(report(source=args.source))


if __name__ == "__main__":
    main()
