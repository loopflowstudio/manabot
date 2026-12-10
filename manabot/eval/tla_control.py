"""Schedule checkpoint comparisons and build reports for standing TLA trials.

`plan_comparisons` selects whole deal sets and endpoint rows. Etude jobs seat
all candidates paired with the same pin in a shared slot, even at different
updates. Endpoint readouts address those same matches directly.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import islice
import json
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Literal

from etude import Resources
from etude.checkpoints import CheckpointRecord, CheckpointRef, in_role
from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Config,
    Environment,
    Match,
    Seating,
    as_config,
    checkpoint_player,
)
from etude.report import Curve, Include, Matches, Report, Score
from etude.storage import Storage
from pydantic import BaseModel, TypeAdapter

from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import (
    held_out_deal,
    play_batch,
    trophy_environment,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.recipes.tla_trophy_cohort import (
    ControlCheckpoint,
    ControlRun,
    HeuristicEvaluation,
    Preset,
    cohort,
)
from manabot.recipes.tla_trophy_pools import corpus_input
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection
    from etude.jobs import (
        EvalJob,
        ExperimentState,
        TrainingJob,
        TrainingRunSummary,
    )

DEALS = 32
ENDPOINT_DEALS = 160
TIME_TOLERANCE = 0.15
DEFAULT_EVAL_RESOURCES = Resources(vram_gb=6, ram_gb=6, vcpus=6)
type Family = Literal["heuristic", "equal-updates", "equal-time", "anchors"]
type EndpointFamily = Literal["equal-time", "equal-updates"]
type EndpointMissing = Literal[
    "no-training-line",
    "ambiguous-training-line",
    "no-saved-checkpoint",
    "no-final-update",
    "training-in-progress",
    "no-comparable-time",
]


def comparable_time(first: float, second: float) -> bool:
    return abs(first - second) <= TIME_TOLERANCE * max(first, second)


@dataclass(frozen=True)
class TimeComparison:
    candidate: CheckpointRecord
    pins: tuple[ControlCheckpoint, ...]
    endpoint: bool = False


def time_comparisons(
    candidate: Sequence[CheckpointRecord],
    controls: Sequence[ControlRun],
    *,
    ended: bool,
) -> list[TimeComparison]:
    """Keep comparable checkpoints through the one nearest the mean control end.

    Frozen pins make each match stable as the candidate saves more checkpoints.
    The endpoint uses the full eligible grid, including checkpoints off the
    reporting stride.
    """
    timed = sorted(
        (
            record
            for record in candidate
            if record.at.get("updates", 0) > 0
            and record.at.get("training_seconds", 0) > 0
        ),
        key=lambda record: (record.at["training_seconds"], record.at["updates"]),
    )
    if (
        not timed
        or not controls
        or any(not control.checkpoints for control in controls)
    ):
        return []
    control_end = fmean(
        control.checkpoints[-1].training_seconds for control in controls
    )
    comparisons: list[TimeComparison] = []
    for record in timed:
        seconds = record.at["training_seconds"]
        if seconds > control_end and comparisons:
            previous = comparisons[-1].candidate.at["training_seconds"]
            if abs(previous - control_end) <= seconds - control_end:
                # Later saves can only be farther from the control end.
                ended = True
                break
        pins = tuple(
            # Pins are chronological, so min chooses the earlier pin on a tie.
            min(
                control.checkpoints, key=lambda pin: abs(pin.training_seconds - seconds)
            )
            for control in controls
        )
        if all(comparable_time(seconds, pin.training_seconds) for pin in pins):
            comparisons.append(TimeComparison(record, pins))
    if ended and comparisons:
        overlap = min(timed[-1].at["training_seconds"], control_end)
        endpoint = min(
            range(len(comparisons)),
            key=lambda i: abs(
                comparisons[i].candidate.at["training_seconds"] - overlap
            ),
        )
        comparisons[endpoint] = replace(comparisons[endpoint], endpoint=True)
    return comparisons


def family_tag(version: str, preset: Preset, name: str, family: Family) -> str:
    return f"{version}-{preset.name}-{name}-{family}"


def deal_name(tag: str, index: int) -> str:
    return f"{tag}-deal-{index + 1}"


def endpoint_tournament(tag: str) -> str:
    return f"{tag}-endpoint"


def equal_update_target(preset: Preset, control: ControlRun) -> int | None:
    """Find the last control pin on the candidate's checkpoint grid."""
    grid = preset.checkpoint_updates
    return max(
        (pin.updates for pin in control.checkpoints if pin.updates in grid),
        default=None,
    )


type Opponent = Literal["heuristic"] | CheckpointPlayer


@dataclass(frozen=True)
class Comparison[Player: Opponent]:
    family: Family
    candidate: CheckpointRecord
    opponent: Player
    deals: range


@dataclass(frozen=True)
class Endpoint:
    family: EndpointFamily
    seed: int
    control: ControlRun
    comparison: Comparison[CheckpointPlayer] | None
    missing: EndpointMissing | None = None
    competing_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComparisonPlan:
    games: int
    comparisons: tuple[Comparison[Opponent], ...]
    endpoints: tuple[Endpoint, ...]


def recorded_training_config(run: TrainingRunSummary) -> object:
    record = run.stored.file if run.stored is not None else None
    if record is None and run.standing is not None:
        record = run.standing.record
    if record is not None and record.config_json is not None:
        try:
            return json.loads(record.config_json)
        except json.JSONDecodeError:
            pass
    return None


def training_roots[C: BaseModel](
    state: ExperimentState, training: TrainingJob[C]
) -> dict[int, set[str]]:
    """Match stored writers, falling back to smoke only in a smoke store."""
    config = training.config.model_dump(mode="json")
    smoke = (
        training.smoke.model_dump(mode="json") if training.smoke is not None else None
    )
    seeds = set(training.seeds)
    full_roots: dict[int, set[str]] = defaultdict(set)
    smoke_roots: dict[int, set[str]] = defaultdict(set)
    for run in state.runs:
        seed = run.seed
        if (
            seed is None
            or seed not in seeds
            or run.launch != training.name
            or run.continues is not None
        ):
            continue
        if run.stored is None or run.stored.file is None:
            continue
        recorded = recorded_training_config(run)
        if recorded == config:
            full_roots[seed].add(run.line)
        elif smoke is not None and recorded == smoke:
            smoke_roots[seed].add(run.line)

    return full_roots or smoke_roots


def plan_comparisons[C: BaseModel](
    state: ExperimentState,
    *,
    training: TrainingJob[C],
    preset: Preset,
    version: str,
) -> ComparisonPlan:
    """Plan playable pairs in schedule order and endpoint rows in declared seed order."""
    from etude.jobs import Checkpoints

    selected = cohort(version)
    controls = selected.controls(preset)
    roots = training_roots(state, training)
    admitted = {
        root: seed for seed, names in roots.items() if len(names) == 1 for root in names
    }

    lines = state.lines
    candidates = [
        (admitted[root], line)
        for line in lines
        if (root := line.name.removesuffix(in_role("", line.role))) in admitted
    ]
    scopes = {(line.job, line.role) for _, line in candidates if line.checkpoints}
    if len(scopes) > 1:
        raise ValueError(
            f"{training.name}: select candidate checkpoints from one job and role"
        )
    # Etude divides each slot's games across the whole job and role.
    games = sum((line.job, line.role) in scopes for line in lines)

    records = {c.key: c for run in state.runs for c in run.checkpoints}
    base = range(DEALS)
    full = range(ENDPOINT_DEALS)
    top_up = range(DEALS, ENDPOINT_DEALS)
    stride = 2 * preset.checkpoint_every
    comparisons: list[Comparison[Opponent]] = []
    timed: list[tuple[int, TimeComparison]] = []
    saves_at: dict[float, list[tuple[int, CheckpointRecord]]] = defaultdict(list)
    final_saves = []
    for seed, line in candidates:
        saved = Checkpoints(records[ref.key] for ref in line.checkpoints)
        final = saved.at("updates", preset.updates).last
        if final is not None:
            final_saves.append(final)
        for c in saved:
            if (update := c.at.get("updates")) is None:
                continue
            saves_at[update].append((seed, c))
            if update >= 0 and update % preset.checkpoint_every == 0:
                comparisons.append(
                    Comparison(
                        "heuristic", c, "heuristic", full if c is final else base
                    )
                )
            elif c is final:
                comparisons.append(Comparison("heuristic", c, "heuristic", top_up))
        timed.extend(
            (seed, pair)
            for pair in time_comparisons(saved, controls, ended=line.ended)
            if pair.endpoint or pair.candidate.at["updates"] % stride == 0
        )

    # Etude gives the first declaration any pending match shared across families.
    endpoints_at: dict[
        tuple[EndpointFamily, int, int], Comparison[CheckpointPlayer]
    ] = {}
    for index, control in enumerate(controls):
        for seed, pair in timed:
            opponent = control.player(pair.pins[index].updates)
            comparison = Comparison(
                "equal-time", pair.candidate, opponent, full if pair.endpoint else base
            )
            comparisons.append(comparison)
            if pair.endpoint:
                endpoints_at["equal-time", seed, index] = comparison

    for index, control in enumerate(controls):
        target = equal_update_target(preset, control)
        for pin in control.checkpoints:
            update = pin.updates
            held = saves_at.get(update)
            if not held:
                continue
            endpoint = update == target
            if not endpoint and update % stride != 0:
                continue
            # At the endpoint each seed contributes its last save at this update.
            selected_saves = dict(held).items() if endpoint else held
            opponent = control.player(update)
            for seed, save in selected_saves:
                comparison = Comparison(
                    "equal-updates", save, opponent, full if endpoint else base
                )
                comparisons.append(comparison)
                if endpoint:
                    endpoints_at["equal-updates", seed, index] = comparison

    anchor_deals = range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)
    comparisons.extend(
        Comparison("anchors", save, anchor, anchor_deals)
        for anchor in selected.anchors
        for save in final_saves
    )
    by_seed = dict(candidates)
    competing = {
        seed: tuple(sorted(names)) for seed, names in roots.items() if len(names) > 1
    }
    endpoints = []
    families: tuple[EndpointFamily, ...] = ("equal-time", "equal-updates")
    for family in families:
        for seed in training.seeds:
            line = by_seed.get(seed)
            conflicts = competing.get(seed, ())
            missing: EndpointMissing
            if conflicts:
                missing = "ambiguous-training-line"
            elif line is None:
                missing = "no-training-line"
            elif not line.checkpoints:
                missing = "no-saved-checkpoint"
            elif family == "equal-updates":
                missing = "no-final-update"
            else:
                missing = "no-comparable-time" if line.ended else "training-in-progress"
            for index, control in enumerate(controls):
                planned = endpoints_at.get((family, seed, index))
                reason = None if planned else missing
                endpoints.append(
                    Endpoint(family, seed, control, planned, reason, conflicts)
                )

    return ComparisonPlan(games, tuple(comparisons), tuple(endpoints))


def control_evaluations[C: BaseModel](
    state: ExperimentState,
    *,
    training: TrainingJob[C],
    preset: Preset,
    version: str,
    resources: Resources | None = DEFAULT_EVAL_RESOURCES,
) -> list[EvalJob]:
    """Seat the declared training seeds against the comparison cohort."""
    from etude.jobs import EvalJob

    plan = plan_comparisons(state, training=training, preset=preset, version=version)
    if not plan.comparisons:
        return []
    groups: dict[tuple[Family, str], list[Comparison[Opponent]]] = defaultdict(list)
    for comparison in plan.comparisons:
        opponent = comparison.opponent
        # Pin names distinguish tournaments even when they seat the same artifact.
        name = opponent.name if isinstance(opponent, CheckpointPlayer) else opponent
        groups[comparison.family, name].append(comparison)

    pools = corpus_input()
    environment = trophy_environment(pools.sha256)
    setup = machine_setup(" --extra artifacts --extra evaluation")

    def job(
        family: Family,
        opponent: Code | CheckpointPlayer,
        held: Sequence[CheckpointRecord],
        deals: range,
    ) -> EvalJob:
        tag = family_tag(version, preset, training.name, family)
        label = tag
        if isinstance(opponent, CheckpointPlayer):
            label += "-" + opponent.name.replace("/", "-")
        if deals.start == DEALS:
            label = endpoint_tournament(label)
        seatings = tuple(
            Seating(
                name=f"Held-out pair {index + 1}"
                if family == "heuristic"
                else deal_name(tag, index),
                players=(CheckpointSlot(), opponent),
                config=held_out_deal(index),
                games=plan.games,
                tags=(tag,),
                seeds="every",
            )
            for index in deals
        )
        extended = len(deals) > DEALS or len(deals) * len(held) > 4 * DEALS
        return EvalJob(
            play_batch=play_batch,
            checkpoints=held,
            tournament=Benchmark(
                name=label,
                environment=environment,
                seatings=seatings,
                rollups=CARD_ROLLUPS,
            ),
            inputs=(pools,),
            setup=setup,
            extras=("artifacts", "evaluation"),
            resources=resources,
            max_hours=1.0 if extended else 0.5,
            max_usd=Decimal("1.30" if extended else "0.65"),
            max_attempts=1,
        )

    jobs = []
    for (family, _), group in groups.items():
        planned = group[0].opponent
        opponent = (
            trophy_heuristic(HEURISTIC_VERSION) if planned == "heuristic" else planned
        )
        if family in ("heuristic", "equal-time"):
            # Extend a running tournament without redefining its base seatings.
            base = [c.candidate for c in group if c.deals.start == 0]
            top_up = [c.candidate for c in group if c.deals.stop > DEALS]
            if base:
                jobs.append(job(family, opponent, base, range(DEALS)))
            if top_up:
                jobs.append(job(family, opponent, top_up, range(DEALS, ENDPOINT_DEALS)))
        else:
            jobs.append(
                job(family, opponent, [c.candidate for c in group], group[0].deals)
            )
    return jobs


@dataclass(frozen=True)
class EndpointDeal:
    match: Match
    run: str | None
    score: float | None
    execution: Config | None


@dataclass(frozen=True)
class EndpointResult:
    seed: int
    candidate: CheckpointRef | None
    control: ControlRun
    control_pin: CheckpointPlayer | None
    environment: Environment
    deals: tuple[EndpointDeal, ...]
    missing: EndpointMissing | None = None
    competing_lines: tuple[str, ...] = ()

    @property
    def scheduled(self) -> int:
        return len(self.deals)

    @property
    def delivered(self) -> int:
        return sum(deal.run is not None for deal in self.deals)

    @property
    def complete(self) -> int:
        return sum(deal.score is not None for deal in self.deals)

    @property
    def score(self) -> float | None:
        scores = [deal.score for deal in self.deals if deal.score is not None]
        return fmean(scores) if scores else None


def read_endpoint_deals(
    matches: Sequence[Match],
    *,
    db: DuckDBPyConnection,
    environment: Environment,
    run: str | None = None,
) -> list[EndpointDeal]:
    """Attach deliveries from a named run, or the latest in the environment."""
    if not matches:
        return []
    keys = [match.key for match in matches]
    # A store with no published play rows can still have delivered matches.
    columns = db.execute("""
        select count(*) from information_schema.columns
        where table_schema = 'main' and table_name = 'plays'
          and column_name in ('run', 'match', 'seat', 'game', 'valid', 'score')
    """).fetchone()
    join = ""
    score = "null"
    if columns == (6,):
        join = "left join plays p on p.run = m.run and p.match = m.match and p.seat = 0"
        score = """
            case when count(*) = 4 and count(distinct p.game) filter (
                where p.game between 0 and 3 and p.valid and p.score in (0, 0.5, 1)
            ) = 4 then avg(p.score) end
        """
    rows = db.execute(
        f"""
        select m.match, r.name, m.execution, {score}
        from matches m join runs r using (run)
        {join}
        where r.environment = $environment and m.match in (select unnest($keys::varchar[]))
          and case when $run is null then m.newest = 1
                   else (m.run = $run or r.name = $run) and m.state = 'done' end
        group by m.match, m.run, r.name, m.execution, m.wall_ms
        order by m.wall_ms asc, m.run asc
    """,
        {"environment": environment.identity, "keys": keys, "run": run},
    ).fetchall()

    config = TypeAdapter(Config)
    deliveries = {key: (run, score, execution) for key, run, execution, score in rows}
    deals = []
    for key, match in zip(keys, matches, strict=True):
        run, score, execution = deliveries.get(key, (None, None, None))
        deals.append(
            EndpointDeal(
                match,
                run,
                score,
                config.validate_json(execution) if score is not None else None,
            )
        )
    return deals


def planned_matches(comparison: Comparison[CheckpointPlayer]) -> tuple[Match, ...]:
    players = (checkpoint_player(comparison.candidate.ref), comparison.opponent)
    return tuple(
        Match(players=players, config=as_config(held_out_deal(index)), index=0)
        for index in comparison.deals
    )


def endpoint_results[C: BaseModel](
    state: ExperimentState,
    *,
    training: TrainingJob[C],
    preset: Preset,
    version: str,
    family: EndpointFamily = "equal-time",
    source: Storage | Path | str | None = None,
) -> list[EndpointResult]:
    """Read one row per declared training seed and frozen control run.

    Missing endpoints have no candidate checkpoint or control pin. Ambiguous
    seeds list their competing learner roots. Every scheduled deal keeps its
    original match and, if delivered, supplying run.
    A score and its execution receipt require all four valid scored legs. Read
    from the trial's scoring revision and the same source as its state.
    """
    plan = plan_comparisons(state, training=training, preset=preset, version=version)
    endpoints = [endpoint for endpoint in plan.endpoints if endpoint.family == family]
    matches = [
        match
        for endpoint in endpoints
        if endpoint.comparison is not None
        for match in planned_matches(endpoint.comparison)
    ]
    environment = trophy_environment(corpus_input().sha256)
    delivered = []
    if matches:
        with statsdb(state.experiment, source) as db:
            delivered = read_endpoint_deals(matches, db=db, environment=environment)

    deals = iter(delivered)
    return [
        EndpointResult(
            seed=endpoint.seed,
            candidate=pair.candidate.ref if (pair := endpoint.comparison) else None,
            control=endpoint.control,
            control_pin=pair.opponent if pair else None,
            environment=environment,
            deals=tuple(islice(deals, len(pair.deals))) if pair else (),
            missing=endpoint.missing,
            competing_lines=endpoint.competing_lines,
        )
        for endpoint in endpoints
    ]


def heuristic_panel(
    controls: Sequence[ControlRun],
    heuristic_tag: str,
) -> tuple[Curve, tuple[Include, ...]]:
    """Select archived jobs and build the curve from the tournaments they can supply."""
    jobs_by_experiment: dict[str, set[str]] = defaultdict(set)
    archive: dict[str, dict[str, HeuristicEvaluation]] = defaultdict(dict)
    omitted: list[str] = []
    for run in controls:
        jobs_by_experiment[run.experiment].add(run.run.split("@", 1)[0])
        compatible = [
            evaluation
            for evaluation in run.heuristic_evaluations
            if evaluation.version == HEURISTIC_VERSION
        ]
        for evaluation in compatible:
            archive[evaluation.experiment][evaluation.tournament] = evaluation
            jobs_by_experiment.setdefault(evaluation.experiment, set())
        if not compatible:
            omitted.append(f"{run.experiment}/{run.run}")

    # Etude resolves tournaments by name, with the trial's own names first.
    selected_tournaments = {heuristic_tag, endpoint_tournament(heuristic_tag)}
    include: list[Include] = []
    collisions: list[str] = []
    archive_precisions: set[EvalPrecision] = set()
    for experiment, control_jobs in jobs_by_experiment.items():
        tournaments = archive[experiment]
        included = sorted(tournaments.keys() - selected_tournaments)
        archive_precisions.update(tournaments[name].precision for name in included)
        collisions.extend(
            f"{experiment}/{name}"
            for name in sorted(tournaments.keys() & selected_tournaments)
        )
        selected_tournaments.update(tournaments)
        jobs = control_jobs | {tournaments[name].job for name in included}
        if not jobs:
            continue
        include.append(
            Include(
                experiment=experiment,
                jobs=tuple(sorted(jobs)),
                tournaments=tuple(included),
            )
        )
    heuristic_title = "Score against the heuristic (progress history)"
    if archive_precisions:
        heuristic_title += " (source-tournament context, all scored seeds)"
        candidate_precision = held_out_deal(0).precision
        if archive_precisions != {candidate_precision}:
            archive_precision = "/".join(sorted(archive_precisions))
            heuristic_title += (
                f" ({candidate_precision} candidate, {archive_precision} archive)"
            )
    if omitted:
        heuristic_title += (
            f" (no {HEURISTIC_VERSION} evaluation for {', '.join(omitted)})"
        )
    if collisions:
        heuristic_title += f" (duplicate tournament names omit {', '.join(collisions)})"
    heuristic = (
        Matches(tag=heuristic_tag),
        *(
            Matches(tournament=tournament)
            for item in include
            for tournament in item.tournaments
        ),
    )

    return Curve(title=heuristic_title, matches=heuristic), tuple(include)


def control_report(
    name: str,
    preset: Preset,
    *,
    version: str,
    title: str | None = None,
    summary: str | None = None,
    tier: str = "experiment",
    verdict: str | None = None,
    tags: tuple[str, ...] = (),
    sources: tuple[str, ...] = (),
    revisit: tuple[str, ...] = (),
    lead: object | None = None,
    body: tuple[object, ...] = (),
) -> Report:
    from manabot.training.panels import ML, PERF
    from manabot.training.report import head_to_head

    heuristic, include = heuristic_panel(
        cohort(version).controls(preset), family_tag(version, preset, name, "heuristic")
    )

    def comparison_seatings(family: Family) -> tuple[str, ...]:
        tag = family_tag(version, preset, name, family)
        return tuple(deal_name(tag, index) for index in range(ENDPOINT_DEALS))

    editorial: dict[str, object] = {}
    if title is not None:
        editorial["title"] = title
    if summary is not None:
        editorial["summary"] = summary
    if tier != "experiment":
        editorial["tier"] = tier
    if verdict is not None:
        editorial["verdict"] = verdict
    if tags:
        editorial["tags"] = tags
    if sources:
        editorial["sources"] = sources
    if revisit:
        editorial["revisit"] = revisit
    if lead is not None:
        editorial["lead"] = lead
    if body:
        editorial["body"] = body

    return Report(
        **editorial,
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            heuristic,
            head_to_head(
                "Score at equal updates (progress history)",
                comparison_seatings("equal-updates"),
            ),
            head_to_head(
                "Score at equal active training time "
                "(progress history, only under matching training conditions)",
                comparison_seatings("equal-time"),
            ),
            Curve(
                title="Score against the anchors (progress history)",
                matches=Matches(tag=family_tag(version, preset, name, "anchors")),
            ),
        ),
        include=include,
        perf=PERF,
        ml=ML,
    )
