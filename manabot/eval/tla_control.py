"""Schedule checkpoint comparisons and build reports for standing TLA trials.

Each tournament shares a checkpoint slot across candidate seeds. At equal
time, each candidate checkpoint pairs with one pin from every control run.
The slot seats all candidates paired with the same pin, even at different updates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
import json
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRecord, CheckpointRef, in_role
from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Config,
    Environment,
    Line,
    Match,
    Seating,
    assemble,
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
    Cohort,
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
    from etude.jobs import EvalJob, ExperimentState, TrainingJob

DEALS = 32
ENDPOINT_DEALS = 160
TIME_TOLERANCE = 0.15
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
    passed_control_end = False
    for record in timed:
        seconds = record.at["training_seconds"]
        if seconds > control_end and comparisons:
            previous = comparisons[-1].candidate.at["training_seconds"]
            if abs(previous - control_end) <= seconds - control_end:
                passed_control_end = True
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
    if (ended or passed_control_end) and comparisons:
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
    return max(
        (
            pin.updates
            for pin in control.checkpoints
            if 0 < pin.updates <= preset.updates
            and pin.updates % preset.checkpoint_every == 0
        ),
        default=None,
    )


def last_save_at(
    saved: Sequence[CheckpointRecord], update: int | None
) -> CheckpointRecord | None:
    if update is None:
        return None
    return next((c for c in reversed(saved) if c.at.get("updates") == update), None)


@dataclass(frozen=True)
class CandidateCheckpoints:
    line: Line
    saved: tuple[CheckpointRecord, ...]
    final: CheckpointRecord | None
    timed: tuple[TimeComparison, ...]


@dataclass(frozen=True)
class CandidateRoster:
    candidates: list[CandidateCheckpoints]
    competing_lines: dict[int, tuple[str, ...]]


def training_roots[C: BaseModel](
    state: ExperimentState, training: TrainingJob[C]
) -> dict[int, set[str]]:
    """Match the declared config, falling back to smoke only in a smoke store."""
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
        record = run.stored.file if run.stored is not None else None
        if record is None or record.config_json is None:
            continue
        try:
            recorded = json.loads(record.config_json)
        except json.JSONDecodeError:
            continue
        if recorded == config:
            full_roots[seed].add(run.line)
        elif smoke is not None and recorded == smoke:
            smoke_roots[seed].add(run.line)

    return full_roots or smoke_roots


def candidate_roster[C: BaseModel](
    state: ExperimentState,
    lines: Sequence[Line],
    *,
    training: TrainingJob[C],
    preset: Preset,
    controls: Sequence[ControlRun],
    endpoint: EndpointFamily | None,
) -> CandidateRoster:
    """Select checkpoints from a single compatible launch per declared seed."""
    competing_lines: dict[int, tuple[str, ...]] = {}
    admitted: set[str] = set()
    for seed, roots in training_roots(state, training).items():
        if len(roots) > 1:
            competing_lines[seed] = tuple(sorted(roots))
        else:
            admitted.update(roots)

    records = {c.key: c for run in state.runs for c in run.checkpoints}
    candidates = []
    for line in lines:
        # Etude names each role of a root separately and joins its continuations.
        if line.name.removesuffix(in_role("", line.role)) not in admitted:
            continue
        saved = tuple(records[ref.key] for ref in line.checkpoints)
        final = last_save_at(saved, preset.updates)
        timed = (
            ()
            if endpoint == "equal-updates"
            else tuple(time_comparisons(saved, controls, ended=line.ended))
        )
        candidates.append(CandidateCheckpoints(line, saved, final, timed))
    return CandidateRoster(candidates, competing_lines)


def control_evaluations[C: BaseModel](
    state: ExperimentState,
    *,
    training: TrainingJob[C],
    preset: Preset,
    version: str,
    endpoint: EndpointFamily | None = None,
) -> list[EvalJob]:
    """Seat the declared training seeds against the comparison cohort."""
    selected = cohort(version)
    controls = selected.controls(preset)
    lines = state.lines
    roster = candidate_roster(
        state,
        lines,
        training=training,
        preset=preset,
        controls=controls,
        endpoint=endpoint,
    )
    return comparison_jobs(
        lines,
        roster.candidates,
        name=training.name,
        preset=preset,
        selected=selected,
        endpoint=endpoint,
    )


def comparison_jobs(
    lines: Sequence[Line],
    candidates: Sequence[CandidateCheckpoints],
    *,
    name: str,
    preset: Preset,
    selected: Cohort,
    endpoint: EndpointFamily | None,
) -> list[EvalJob]:
    from etude.jobs import EvalJob

    scopes = {(c.line.job, c.line.role) for c in candidates if c.saved}
    if not scopes:
        return []
    if len(scopes) != 1:
        raise ValueError(f"{name}: select candidate checkpoints from one job and role")
    (scope,) = scopes
    # Etude divides each slot's games across the whole job and role, including
    # seed lines that have yet to save a checkpoint.
    games = sum((line.job, line.role) == scope for line in lines)

    stride = 2 * preset.checkpoint_every
    controls = selected.controls(preset)
    checkpoints = [checkpoint for c in candidates for checkpoint in c.saved]
    endpoints = [c.final for c in candidates if c.final is not None]
    timed = [
        pair
        for c in candidates
        for pair in c.timed
        if pair.endpoint
        or (endpoint is None and pair.candidate.at["updates"] % stride == 0)
    ]

    pools = corpus_input()
    environment = trophy_environment(pools.sha256)
    setup = machine_setup(" --extra artifacts --extra evaluation")

    def job(
        family: Family,
        opponent: Code | CheckpointPlayer,
        held: Sequence[CheckpointRecord],
        deals: range,
    ) -> EvalJob:
        tag = family_tag(selected.version, preset, name, family)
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
                games=games,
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
            max_hours=1.0 if extended else 0.5,
            max_usd=Decimal("1.30" if extended else "0.65"),
            max_attempts=1,
        )

    base_deals = range(DEALS)
    full_deals = range(ENDPOINT_DEALS)
    extra_deals = range(DEALS, ENDPOINT_DEALS)
    jobs = []
    if endpoint is None:
        heuristic = trophy_heuristic(HEURISTIC_VERSION)
        progress = [
            c
            for c in checkpoints
            if (updates := c.at.get("updates", -1)) >= 0
            and updates % preset.checkpoint_every == 0
        ]
        if progress:
            jobs.append(job("heuristic", heuristic, progress, base_deals))
        if endpoints:
            jobs.append(job("heuristic", heuristic, endpoints, extra_deals))

    # Etude assigns shared matches to the first tournament that requests them.
    for index, control in enumerate(controls):
        by_pin: dict[int, list[TimeComparison]] = defaultdict(list)
        for pair in timed:
            by_pin[pair.pins[index].updates].append(pair)
        for update, pairs in by_pin.items():
            opponent = control.player(update)
            held = [pair.candidate for pair in pairs]
            jobs.append(job("equal-time", opponent, held, base_deals))
            ending = [pair.candidate for pair in pairs if pair.endpoint]
            if ending:
                jobs.append(job("equal-time", opponent, ending, extra_deals))

    if endpoint != "equal-time":
        by_update: dict[float, list[CheckpointRecord]] = defaultdict(list)
        if endpoint is None:
            for c in checkpoints:
                update = c.at.get("updates")
                if update is not None and update % stride == 0:
                    by_update[update].append(c)
        for control in controls:
            target = equal_update_target(preset, control)
            for pin in control.checkpoints:
                if pin.updates == target:
                    held = [
                        save
                        for candidate in candidates
                        if (save := last_save_at(candidate.saved, target)) is not None
                    ]
                    deals = full_deals
                else:
                    held = by_update.get(pin.updates, [])
                    deals = base_deals
                if held:
                    jobs.append(
                        job("equal-updates", control.player(pin.updates), held, deals)
                    )

    if endpoint is None and endpoints:
        anchor_deals = range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)
        jobs.extend(
            job("anchors", anchor, endpoints, anchor_deals)
            for anchor in selected.anchors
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
    experiment: str,
    environment: Environment,
    source: Storage | Path | str | None,
) -> list[EndpointDeal]:
    """Attach the supplying delivery to each match, preserving schedule order."""
    if not matches:
        return []
    keys = [match.key for match in matches]
    with statsdb(experiment, source) as db:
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
        # `newest` names the delivery Etude credits across tournament families.
        rows = db.execute(
            f"""
            select m.match, m.run, m.execution, {score}
            from matches m join runs r using (run)
            {join}
            where r.environment = ? and m.newest = 1
              and m.match in (select unnest(?::varchar[]))
            group by m.match, m.run, m.execution
        """,
            [environment.identity, keys],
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


def seed_endpoint(
    candidate: CandidateCheckpoints | None,
    family: EndpointFamily,
    *,
    target: int | None,
) -> CheckpointRecord | TimeComparison | EndpointMissing:
    """Report no-final-update until the comparison's last update has a save."""
    if candidate is None:
        return "no-training-line"
    if not candidate.saved:
        return "no-saved-checkpoint"
    if family == "equal-updates":
        return last_save_at(candidate.saved, target) or "no-final-update"
    for pair in candidate.timed:
        if pair.endpoint:
            return pair
    return "no-comparable-time" if candidate.line.ended else "training-in-progress"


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
    selected = cohort(version)
    controls = selected.controls(preset)
    lines = state.lines
    roster = candidate_roster(
        state,
        lines,
        training=training,
        preset=preset,
        controls=controls,
        endpoint=family,
    )
    jobs = comparison_jobs(
        lines,
        roster.candidates,
        name=training.name,
        preset=preset,
        selected=selected,
        endpoint=family,
    )
    environment = (
        jobs[0].tournament.environment
        if jobs
        else trophy_environment(corpus_input().sha256)
    )
    by_seed = {c.line.seed: c for c in roster.candidates}
    matches: list[Match] = []
    for job in jobs:
        resolved, _ = assemble([job.recorded()]).resolve(
            lines, experiment=state.experiment
        )
        matches.extend(scheduled.match for scheduled in resolved.schedule())
    by_pair: dict[tuple[str, str], list[EndpointDeal]] = defaultdict(list)
    for deal in read_endpoint_deals(
        matches, experiment=state.experiment, environment=environment, source=source
    ):
        candidate, control = deal.match.players
        assert isinstance(candidate, CheckpointPlayer) and isinstance(
            control, CheckpointPlayer
        )
        by_pair[candidate.checkpoint.key, control.key].append(deal)

    targets = tuple(equal_update_target(preset, control) for control in controls)
    results = []
    for seed in training.seeds:
        competing_lines = roster.competing_lines.get(seed, ())
        for index, (control, target) in enumerate(zip(controls, targets, strict=True)):
            endpoint = (
                "ambiguous-training-line"
                if competing_lines
                else seed_endpoint(by_seed.get(seed), family, target=target)
            )
            missing: EndpointMissing | None = None
            pin = None
            checkpoint = None
            if isinstance(endpoint, str):
                missing = endpoint
            elif isinstance(endpoint, TimeComparison):
                checkpoint = endpoint.candidate.ref
                pin = control.player(endpoint.pins[index].updates)
            else:
                assert target is not None
                checkpoint = endpoint.ref
                pin = control.player(target)
            deals = (
                tuple(by_pair[checkpoint.key, pin.key])
                if checkpoint is not None and pin is not None
                else ()
            )
            results.append(
                EndpointResult(
                    seed=seed,
                    candidate=checkpoint,
                    control=control,
                    control_pin=pin,
                    environment=environment,
                    deals=deals,
                    missing=missing,
                    competing_lines=competing_lines,
                )
            )

    return results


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


def control_report(name: str, preset: Preset, *, version: str) -> Report:
    from manabot.training.panels import ML, PERF
    from manabot.training.report import head_to_head

    heuristic, include = heuristic_panel(
        cohort(version).controls(preset), family_tag(version, preset, name, "heuristic")
    )

    def comparison_seatings(family: Family) -> tuple[str, ...]:
        tag = family_tag(version, preset, name, family)
        return tuple(deal_name(tag, index) for index in range(ENDPOINT_DEALS))

    return Report(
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
