"""Measure live payment parity and rollout cost on held-out u1868 deals."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import partial
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname
from uuid import uuid4

from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Match,
    Seating,
    TournamentRun,
    assemble,
)
from etude.eval.result import Emit, Result, Tables
from etude.jobs import EvalJob, ExperimentState
from etude.report import Report, Score, markdown_file
from etude.run import RunListing
from etude.spec import Resources, Variable
from etude.storage import Storage, storage_from_uri
import numpy as np

from experiments import eval_throughput, search_u1868_meta as sweep
from experiments.search_ladder import (
    HeldMember,
    held_members,
    retained_allocations,
    smoke_checkpoint,
)
from manabot.eval.agents import PolicyCache, resident_policies
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PARTICIPANTS, PairingSpec
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.search_benchmark import (
    RAW,
    DealResult,
    SearchArm,
    SearchDeliverySource,
    SearchDeployment,
    SearchExecution,
    Timing,
    play_search_match,
    search_environment,
    search_eval_jobs,
    search_results,
)
from manabot.eval.tla_trophy_deals import Deal, held_out_pairing, trophy_heuristic
from manabot.eval.vector import VECTOR_SLOTS
from manabot.experiment.setup import machine_setup
from manabot.sim.card_evidence import GameEvidence, recorded_context
from manabot.sim.heuristic import HEURISTIC_VERSION
from managym import ManaPayment
from managym.recording import GameRecord

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

EXPERIMENT = "search_auto_mana"
HORIZONS = ("depth12", *sweep.TURN_HORIZONS)
SCREEN_BASELINES: dict[tuple[sweep.Population, str], str] = {
    ("tla", "depth12"): "evals-bf31a28af486",
    ("tla", "end-of-turn"): "evals-6c0685f32458",
    ("tla", "full-turn-cycle"): "evals-37ac7a317dbf",
    ("fdn", "depth12"): "evals-e6daa24d6257",
    ("fdn", "end-of-turn"): "evals-8b7a63234b87",
    ("fdn", "full-turn-cycle"): "evals-fa0549bb99e2",
}
MODES: tuple[ManaPayment, ...] = ("auto", "manual")
PLACEMENTS = ("rp-pro6000-s8", "rp-l40s-s6")
WAVES = ("live-parity", "search-tla", "search-fdn", "confirm")
SOURCES = (Path(__file__), Path(sweep.__file__))
RESOURCES = Resources(ram_gb=5, vcpus=2)
EXTRAS = ("artifacts", "evaluation")
CUDA_ENV = (
    Variable(name="MANABOT_EVAL_DEVICE", value="cuda"),
    Variable(name="MANABOT_TORCH_COMPILE", value="0"),
    Variable(name="OMP_NUM_THREADS", value="1"),
    Variable(name="MKL_NUM_THREADS", value="1"),
)
LIVE_MATCHUPS: tuple[tuple[ManaPayment, ManaPayment | None], ...] = (
    ("auto", "manual"),
    ("auto", None),
    ("manual", None),
)


class LiveDeal(Deal):
    population: sweep.Population


def live_pairing(match: Match[LiveDeal]) -> PairingSpec:
    deal = LiveDeal.model_validate(match.config)
    source = sweep.population_input(deal.population)
    if directory := os.environ.get("ETUDE_INPUTS_DIR"):
        path = Path(directory) / source.name
    else:
        path = Path(url2pathname(urlparse(source.uri).path))
    return held_out_pairing(deal, path, source.sha256, arena=EXPERIMENT)


def play_live(
    matches: Sequence[Match[LiveDeal]],
    emit: Emit[LiveDeal],
    *,
    policies: PolicyCache | None = None,
    slots: int = VECTOR_SLOTS,
) -> None:
    """Stream settled deals, attaching the batch clock to the last success."""
    batch = uuid4().hex
    pending: tuple[Match[LiveDeal], Result] | None = None

    def settled(match: Match[LiveDeal], outcome: Tables | Result | Exception) -> None:
        nonlocal pending
        if isinstance(outcome, Result):
            try:
                eval_throughput.completed_games(match, outcome)
            except ValueError as error:
                emit(match, error)
                return
            if pending is not None:
                emit(*pending)
            pending = (
                match,
                replace(outcome, execution={**outcome.execution, "live_batch": batch}),
            )
        else:
            emit(match, outcome)

    report = play_deals(
        matches, settled, live_pairing, policies=policies, slots=slots, replay_workers=1
    )
    if pending is not None:
        match, result = pending
        emit(
            match,
            replace(
                result,
                execution={
                    **result.execution,
                    "live_batch_deals": report.matches,
                    "live_batch_seconds": report.seconds,
                },
            ),
        )


def live_job(
    population: sweep.Population,
    modes: tuple[ManaPayment, ManaPayment | None],
    deployment: SearchDeployment,
    positions: range,
) -> EvalJob:
    def player(mode: ManaPayment) -> CheckpointPlayer:
        return CheckpointPlayer(
            name=mode, checkpoint=deployment.checkpoint, config={"mana_payment": mode}
        )

    first, second = modes
    label = f"{first}-vs-{second or HEURISTIC_VERSION}"
    name = f"u1868-{population}-live-{label}"
    corpus = sweep.population_input(population)
    environment = search_environment(
        extra_sources=(*SOURCES, Path(eval_throughput.__file__)), corpus=corpus
    )
    environment = environment.model_copy(
        update={
            "name": EXPERIMENT,
            "config": {
                **environment.config,
                "decklists": "closed",
                "panel": "live",
                "placement": deployment.search_execution.placement,
                "precision": deployment.precision,
            },
        }
    )
    players = (
        player(first),
        player(second) if second is not None else trophy_heuristic(HEURISTIC_VERSION),
    )
    return EvalJob(
        play_batch=play_live,
        workers=1,
        tournament=Benchmark(
            name=name,
            environment=environment,
            seatings=tuple(
                Seating(
                    name=f"{label}-deal-{index}",
                    players=players,
                    config=LiveDeal(
                        **sweep.population_deal(
                            population, index, deployment.precision
                        ).model_dump(),
                        population=population,
                    ).model_dump(mode="json"),
                    games=1,
                )
                for index in positions
            ),
        ),
        inputs=(corpus,),
        environment=(*CUDA_ENV, Variable(name="MANABOT_AUTO_MANA_SHARD", value=name))
        if deployment.device == "cuda"
        else (),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=EXTRAS,
        resources=RESOURCES,
        max_usd=Decimal("0.30"),
        max_attempts=1,
    )


def horizon_arm(horizon: str) -> SearchArm:
    return (
        sweep.flat(0.05) if horizon == "depth12" else sweep.turn_boundary(0.05, horizon)
    )


def rollout_arm(horizon: str, mode: ManaPayment, *, smoke: bool = False) -> SearchArm:
    arm = sweep.flat(0.05, worlds=2, depth=2) if smoke else horizon_arm(horizon)
    return arm.model_copy(
        update={
            "params": {
                **arm.params,
                "gate": "no_mana_payment",
                "rollout_mana_payment": mode,
            }
        }
    )


def search_job(
    population: sweep.Population,
    panel: Literal["screen", "confirm"],
    label: str,
    arm: SearchArm,
    rival: SearchArm | None,
    deployment: SearchDeployment,
    positions: range,
) -> EvalJob:
    corpus = sweep.population_input(population)
    environment = search_environment(extra_sources=SOURCES, corpus=corpus)
    environment = environment.model_copy(
        update={"config": {**environment.config, "panel": panel}}
    )
    (job,) = search_eval_jobs(
        deployment=deployment,
        environment=environment,
        play=sweep.play_tla if population == "tla" else sweep.play_fdn,
        arms=(arm,),
        opponents=(rival,),
        panel=panel,
        pass_id=label,
        positions=positions,
        eligible=(sweep.SCREEN if panel == "screen" else sweep.CONFIRM)[population],
        deal=partial(sweep.population_deal, population),
        corpus=corpus,
        max_hours=None,
        max_usd=Decimal("0.75" if panel == "screen" else "0.60"),
    )
    return job.model_copy(update={"resources": RESOURCES})


def jobs_for(wave: str, *, placement: str, horizon: str | None) -> list[EvalJob]:
    if wave not in WAVES:
        raise ValueError(f"unknown wave {wave!r}; choose from {', '.join(WAVES)}")
    if placement not in PLACEMENTS:
        raise ValueError(
            f"unknown placement {placement!r}; choose from {', '.join(PLACEMENTS)}"
        )
    jobs = []
    for population in sweep.POPULATIONS:
        if wave.startswith("search-") and wave != f"search-{population}":
            continue
        deployment = SearchDeployment(
            f"u1868-{population}",
            sweep.U1868_CHECKPOINT,
            "bf16",
            "cuda",
            search_execution=SearchExecution(placement=placement, threads=1),
        )
        if wave == "live-parity":
            jobs.extend(
                live_job(population, modes, deployment, range(64))
                for modes in LIVE_MATCHUPS
            )
            continue
        if wave == "confirm":
            if horizon not in HORIZONS:
                raise ValueError(
                    f"set MANABOT_AUTO_MANA_HORIZON to the selected horizon ({', '.join(HORIZONS)})"
                )
            panel, positions = "confirm", sweep.CONFIRM[population]
            auto, manual = (rollout_arm(horizon, mode) for mode in MODES)
            comparisons = [
                (f"{horizon}-auto-vs-manual", auto, manual),
                (f"{horizon}-auto-vs-native-v4", auto, None),
                (f"{horizon}-raw-vs-native-v4", RAW, None),
            ]
        else:
            panel, positions = "screen", sweep.SCREEN[population][:16]
            comparisons = [
                (f"{name}-auto-vs-raw", rollout_arm(name, "auto"), RAW)
                for name in HORIZONS
            ]
        jobs.extend(
            search_job(population, panel, label, arm, rival, deployment, positions)
            for label, arm, rival in comparisons
        )
    return jobs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return jobs_for(
        os.environ.get("MANABOT_AUTO_MANA_WAVE", "live-parity"),
        placement=os.environ.get("MANABOT_AUTO_MANA_PLACEMENT", PLACEMENTS[0]),
        horizon=os.environ.get("MANABOT_AUTO_MANA_HORIZON"),
    )


def report() -> Report:
    return Report(
        title="Automatic mana payment in live play and search",
        summary=(
            "Auto scored 50.4% against matched manual rollouts and used 9% fewer "
            "forward rows per searched root. Flat mirror now defaults to auto rollouts."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("evaluation", "search", "mana-payment", "tla", "fdn"),
        revisit=(
            "Measure held-out strength per training hour when policies learn with automatic payment.",
        ),
        body=markdown_file("reports/search_auto_mana.md"),
        score=Score(table="plays", value="score", reference=0.5, unit="legs"),
    )


@dataclass(frozen=True)
class LiveWork:
    decisions: dict[int, float]
    timed_games: int
    seconds: float


@dataclass(frozen=True)
class PhaseWork:
    seat: int
    phase: str
    roots: int
    commands: int
    forward_rows: int
    total_plies: float
    total_turns: float
    nonterminal_roots: int


@dataclass(frozen=True)
class HeldComparison:
    population: sweep.Population
    panel: str
    label: str
    path: str
    environment: str
    deals: tuple[DealResult, ...]
    live: LiveWork | None = None
    phases: tuple[PhaseWork, ...] = ()
    timing_issues: tuple[str, ...] = ()
    historical: bool = False
    arms: tuple[SearchArm, SearchArm | Code] | None = None


def live_results(
    db: "DuckDBPyConnection",
    store: Storage,
    member: HeldMember,
    held: TournamentRun,
    matches: dict[str, Match],
) -> tuple[tuple[DealResult, ...], LiveWork]:
    from etude.eval.query import read_blobs

    filters = [
        member.name,
        member.name,
        held.tournament.environment.identity,
        list(matches),
    ]
    configs = {
        key: LiveDeal.model_validate(match.config) for key, match in matches.items()
    }
    tables = {row[0] for row in db.execute("show tables").fetchall()}
    scored = {}
    executions = {}
    blob_keys = {}
    if {"plays", "card_plays"} <= tables:
        for key, score, execution, digests in db.execute(
            """
            with complete as (
                select p.run, p.match, avg(p.score) as score
                from plays p join matches m using (run, match) join runs r using (run)
                where (m.run = ? or r.name = ?) and r.environment = ? and p.match = any(?)
                      and m.state = 'done' and p.seat = 0
                group by p.run, p.match
                having count(*) = 4 and count(distinct p.game) filter (
                    where p.game between 0 and 3 and p.valid and p.score in (0, 0.5, 1)
                ) = 4
            )
            select c.match, c.score, m.execution, list(distinct b.sha256)
            from complete c join matches m using (run, match)
            join card_plays p using (run, match)
            join blobs b on (b.run, b.match, b.sha256) = (p.run, p.match, p.evidence_sha256)
            group by c.run, c.match, c.score, m.execution
            having count(distinct b.sha256) = 4
            """,
            filters,
        ).fetchall():
            scored[key] = float(score)
            executions[key] = json.loads(execution)
            for digest in digests:
                if digest in blob_keys:
                    raise ValueError(
                        f"{member.folder}: game evidence shared by two deals"
                    )
                blob_keys[digest] = key

    legs = defaultdict(dict)
    for digest, body in read_blobs(db, store, blob_keys):
        key = blob_keys[digest]
        evidence = GameEvidence.model_validate_json(gzip.decompress(body))
        record = GameRecord.model_validate(evidence.trace.data)
        (game,) = record.games
        context = recorded_context(record)
        cutoff = context.policy_action_cutoff
        truncated = cutoff and any(
            counts["overflows"] for counts in cutoff["counts_by_kind"].values()
        )
        modes = dict(
            zip(evidence.seat_players, evidence.setup.mana_payment, strict=True)
        )
        expected = {
            name: player.config.get("mana_payment", "manual")
            for name, player in zip(PARTICIPANTS, matches[key].players, strict=True)
        }
        if (
            evidence.deal != configs[key].seed
            or evidence.leg in legs[key]
            or not evidence.replay.get("passed")
            or context.failure
            or not context.terminated
            or context.truncated
            or truncated
            or modes != expected
        ):
            raise ValueError(
                f"{member.folder}: invalid live evidence for deal {evidence.deal}, leg {evidence.leg}"
            )
        legs[key][evidence.leg] = len(game.actions)

    decisions = {}
    results = []
    batches = defaultdict(list)
    for key, deal in configs.items():
        complete = set(legs[key]) == set(range(4))
        results.append(
            DealResult(
                seed=deal.seed,
                pools=(deal.first, deal.second),
                score=scored[key] if complete else None,
                missing=None if complete else "no complete replay-verified delivery",
            )
        )
        if complete:
            decisions[deal.seed] = sum(legs[key].values()) / 4
            execution = executions[key]
            batches[execution["live_batch"]].append(execution)

    timed_games = 0
    seconds = 0.0
    for batch in batches.values():
        receipts = [delivery for delivery in batch if "live_batch_seconds" in delivery]
        if len(receipts) == 1 and receipts[0]["live_batch_deals"] == len(batch):
            timed_games += 4 * len(batch)
            seconds += receipts[0]["live_batch_seconds"]
    return tuple(results), LiveWork(decisions, timed_games, seconds)


def search_work(
    db: "DuckDBPyConnection",
    member: HeldMember,
    held: TournamentRun,
    keys: Sequence[str],
) -> tuple[PhaseWork, ...]:
    if not keys:
        return ()
    columns = {
        row[1] for row in db.execute("pragma table_info('search_decisions')").fetchall()
    }
    # Etude omits all-null fields, including evidence when no root is searched.
    evidence = "d.evidence" if "evidence" in columns else "null"
    # Each rollout Command produces a forward row unless it ends that branch.
    rows = db.execute(
        f"""
        with decisions as (
            select d.*, json_extract({evidence}, '$.terminal_frac')::double as terminal,
                json_extract({evidence}, '$.leaf_turns')::double as leaf_turn
            from search_decisions d join matches m using (run, match) join runs r using (run)
            where (d.run = ? or r.name = ?) and r.environment = ?
                  and d.match = any(?) and m.state = 'done'
        )
        select seat, turn_phase, count(*) filter (where reason = 'search'),
            coalesce(sum(commands) filter (where reason = 'search'), 0),
            coalesce(sum(commands - round(root_branches * terminal))
                filter (where reason = 'search'), 0)::bigint,
            sum(mean_leaf_ply) filter (where reason = 'search'),
            coalesce(sum(leaf_turn - turn_number) filter (where reason = 'search'), 0),
            count(leaf_turn) filter (where reason = 'search'),
            sum(root_truncated + truncated_decisions),
            count(*) filter (where reason = 'search' and terminal is null)
        from decisions group by seat, turn_phase
        order by seat, list_position(['mulligan', 'early', 'mid', 'late'], turn_phase)
        """,
        [member.name, member.name, held.tournament.environment.identity, list(keys)],
    ).fetchall()
    phases = []
    for (
        seat,
        phase,
        roots,
        commands,
        forward_rows,
        plies,
        turns,
        nonterminal_roots,
        truncated,
        missing,
    ) in rows:
        if truncated or missing:
            raise ValueError(
                f"{member.folder}: truncated offers or missing search root evidence"
            )
        if roots:
            phases.append(
                PhaseWork(
                    seat,
                    phase,
                    roots,
                    commands,
                    forward_rows,
                    plies,
                    turns,
                    nonterminal_roots,
                )
            )
    return tuple(phases)


def read_member(
    db: "DuckDBPyConnection",
    store: Storage,
    member: HeldMember,
    held: TournamentRun,
    population: sweep.Population,
    allocations: dict[tuple[str, str], str],
    *,
    historical: bool,
) -> HeldComparison:
    environment = held.tournament.environment
    panel = "screen" if historical else environment.config["panel"]
    matches = {call.match.key: call.match for call in assemble([held]).schedule()}
    if panel == "live":
        candidate, rival = next(iter(matches.values())).players
        label = f"{candidate.name}-vs-{rival.config.get('version', rival.name)}"
        deals, live = live_results(db, store, member, held, matches)
        return HeldComparison(
            population,
            panel,
            label,
            member.folder,
            environment.identity,
            deals,
            live,
        )
    run = search_results(
        held,
        [SearchDeliverySource(member.folder, db, member.name, member.launch)],
        allocations=allocations,
    )
    label = run.pass_id
    if historical:
        horizon = run.pass_id.removeprefix("allocation-")
        if horizon == "worlds32":
            horizon = "depth12"
        if (
            horizon not in HORIZONS
            or run.candidate != horizon_arm(horizon)
            or run.opponent != RAW
            or run.checkpoint.artifact != sweep.U1868_CHECKPOINT.artifact
            or environment.config.get("decklists") != "open"
        ):
            raise ValueError(
                f"{member.folder}: expected a held manual horizon baseline"
            )
        label = f"{horizon}-manual-vs-raw"
    done = {deal.seed for deal in run.deals if deal.score is not None}
    keys = [key for key, match in matches.items() if match.config["seed"] in done]
    return HeldComparison(
        population,
        panel,
        label,
        member.folder,
        environment.identity,
        run.deals,
        phases=search_work(db, member, held, keys),
        timing_issues=tuple(
            sorted({deal.timing_issue for deal in run.deals if deal.timing_issue})
        ),
        historical=historical,
        arms=(run.candidate, run.opponent),
    )


def read_runs(
    source: str | Path, runs: Sequence[str], *, experiment: str = EXPERIMENT
) -> list[HeldComparison]:
    from etude.eval.query import statsdb

    storage = storage_from_uri(source)
    scoped = Path(urlparse(str(source)).path).name == experiment
    listing = RunListing.read(storage, experiments=None if scoped else (experiment,))
    members = dict.fromkeys(
        member for run in runs for member in held_members(listing, experiment, run)
    )
    allocations = retained_allocations(
        experiment, {member.launch for member in members if member.launch}
    )
    corpora = {sweep.population_input(p).sha256: p for p in sweep.POPULATIONS}
    scopes = defaultdict(list)
    for member in members:
        scopes[member.scope].append(member)
    results = []
    for scope, group in scopes.items():
        store = storage_from_uri(listing.storage.uri(scope))
        member_listing = RunListing(
            store,
            {
                key.removeprefix(scope): listing.objects[key]
                for key in listing.keys_in([member.folder for member in group])
            },
        )
        with closing(statsdb(experiment, member_listing)) as db:
            for member in group:
                held = TournamentRun.model_validate_json(
                    listing.storage.get(member.folder + "tournament.json")
                )
                population = corpora[held.tournament.environment.config["pools"]]
                results.append(
                    read_member(
                        db,
                        store,
                        member,
                        held,
                        population,
                        allocations,
                        historical=experiment == sweep.EXPERIMENT,
                    )
                )
    return results


def interval_text(values: Sequence[float], *, signed: bool = False) -> str:
    if not values:
        return "unavailable"
    draws = np.random.default_rng(738).integers(len(values), size=(2000, len(values)))
    interval = bootstrap_mean_interval(values, draws)
    fmt = "+.1f" if signed else ".1f"
    return f"{interval.mean:{fmt}} [{interval.lower:{fmt}}, {interval.upper:{fmt}}]"


def live_cost(work: LiveWork) -> str:
    rate = (
        f"{work.timed_games / work.seconds:.2f} games/s"
        if work.seconds > 0
        else "throughput unavailable"
    )
    commands = interval_text(list(work.decisions.values()))
    return f"{commands} decisions/game · {rate} ({work.timed_games} timed games)"


def search_cost(records: Sequence[HeldComparison]) -> list[str]:
    label = records[0].label
    work_by_seat = defaultdict(list)
    for record in records:
        for work in record.phases:
            work_by_seat[work.seat].append(work)
    lines = []
    latencies = {}
    for seat, phases in sorted(work_by_seat.items()):
        mode = MODES[seat] if label.endswith("-auto-vs-manual") else label
        seconds = [
            sample
            for record in records
            for deal in record.deals
            for sample in deal.times[seat]
        ]
        time = Timing.measure(seconds)
        latencies[seat] = time
        lines.append(
            f"  {mode} mean/p95 decision latency {time.mean * 1000:.1f}/{time.p95 * 1000:.1f} ms"
        )
        roots = sum(work.roots for work in phases)
        lines.append(
            f"    {roots} searched roots · {sum(w.commands for w in phases) / roots:.1f} Commands/root"
            f" · {sum(w.forward_rows for w in phases) / roots:.1f} forward rows/root"
        )
        if len(records) == 1:
            by_phase = defaultdict(list)
            for work in phases:
                by_phase[work.phase].append(work)
            for phase, group in by_phase.items():
                phase_roots = sum(work.roots for work in group)
                plies = sum(work.total_plies for work in group) / phase_roots
                nonterminal = sum(work.nonterminal_roots for work in group)
                turns = (
                    f"{sum(work.total_turns for work in group) / nonterminal:.2f} turns"
                    if nonterminal
                    else "no nonterminal leaves"
                )
                lines.append(
                    f"    {phase} ({phase_roots} roots) · {plies:.2f} plies · {turns}"
                )
    if len(latencies) == 2:
        auto, manual = latencies[0], latencies[1]
        lines.append(
            f"  In-duel auto/manual mean {auto.mean / manual.mean:.3f}× · p95 {auto.p95 / manual.p95:.3f}×"
        )
    issues = sorted({issue for record in records for issue in record.timing_issues})
    if issues:
        lines.append(f"  Timing provenance · {', '.join(issues)}")
    return lines


def merge_confirm_retry(
    primary: HeldComparison, retry: HeldComparison
) -> HeldComparison:
    missing = {deal.key for deal in primary.deals if deal.score is None}
    if (
        primary.panel != "confirm"
        or primary.arms is None
        or primary.arms != retry.arms
        or primary.environment != retry.environment
        or not {deal.key for deal in retry.deals} <= missing
    ):
        raise ValueError(
            f"choose one held copy of {primary.population} {primary.panel} {primary.label}"
            f" (found {primary.path} and {retry.path})"
        )
    completed = {deal.key: deal for deal in retry.deals if deal.score is not None}
    return replace(
        primary,
        path=f"{primary.path} · retry {retry.path}",
        deals=tuple(completed.get(deal.key, deal) for deal in primary.deals),
        phases=primary.phases + retry.phases,
        timing_issues=primary.timing_issues + retry.timing_issues,
    )


def summarize(records: Sequence[HeldComparison]) -> str:
    by_arm = defaultdict(dict)
    for record in records:
        key = record.panel, record.label
        if record.population in by_arm[key]:
            earlier = by_arm[key][record.population]
            record = merge_confirm_retry(earlier, record)
        by_arm[key][record.population] = record

    lines = [
        "Scores and intervals resample whole four-leg deals. Search timing across shards reflects shared GPU load."
    ]
    if any(record.historical for record in records):
        lines.append(
            "Screen baselines use the earlier ungated manual revision. "
            "Matched deals hold the opponent and starting deal fixed. "
            "The comparison includes changes in root gating, scoring revision and shared GPU load."
        )
    for (panel, label), group in sorted(by_arm.items()):
        lines.extend(("", f"{panel} · {label}"))
        for population, record in sorted(group.items()):
            lines.append(
                f"  {population.upper()} · {sweep.score_text(record.deals)} · {record.path}"
            )
            if record.live is not None:
                lines.append(f"  {live_cost(record.live)}")
            else:
                lines.extend(search_cost((record,)))

        if len(group) == len(sweep.POPULATIONS):
            pooled = [deal for record in group.values() for deal in record.deals]
            lines.append(f"  Pooled · {sweep.score_text(pooled)}")
            live = [record.live for record in group.values() if record.live is not None]
            if live:
                lines.append(
                    "  Per-worker pooled · "
                    + live_cost(
                        LiveWork(
                            {
                                seed: count
                                for work in live
                                for seed, count in work.decisions.items()
                            },
                            sum(work.timed_games for work in live),
                            sum(work.seconds for work in live),
                        )
                    )
                )
            elif panel == "confirm":
                lines.extend(search_cost(tuple(group.values())))

        stem, separator, opponent = label.rpartition("auto-vs-")
        if not separator or opponent == "manual":
            continue
        control_mode = "raw" if panel == "confirm" else "manual"
        control = by_arm.get((panel, f"{stem}{control_mode}-vs-{opponent}"), {})
        trial_deals = []
        control_deals = []
        decisions_delta = []
        populations = sorted(group.keys() & control.keys())
        for population in populations:
            a, b = group[population], control[population]
            if (a.environment != b.environment and not b.historical) or {
                d.key for d in a.deals
            } != {d.key for d in b.deals}:
                raise ValueError(
                    f"{population} {label}: paired arms disagree on environment or held deals"
                )
            lines.append(
                f"  {population.upper()} paired auto − {control_mode} · "
                f"{sweep.score_text(a.deals, b.deals)}"
            )
            trial_deals.extend(a.deals)
            control_deals.extend(b.deals)
            if a.live is not None and b.live is not None:
                delta = [
                    a.live.decisions[seed] - b.live.decisions[seed]
                    for seed in sorted(
                        a.live.decisions.keys() & b.live.decisions.keys()
                    )
                ]
                decisions_delta.extend(delta)
                lines.append(
                    f"  {population.upper()} paired decisions/game · {interval_text(delta, signed=True)}"
                )
        if len(populations) == len(sweep.POPULATIONS):
            lines.append(
                f"  Pooled paired auto − {control_mode} · "
                f"{sweep.score_text(trial_deals, control_deals)}"
            )
            if decisions_delta:
                lines.append(
                    f"  Pooled paired decisions/game · {interval_text(decisions_delta, signed=True)}"
                )
    return "\n".join(lines)


def smoke(population: sweep.Population, deals: int) -> str:
    from etude.eval.tournament import evaluating
    import torch

    if deals != 1:
        raise ValueError("the local smoke is one deal per population")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory(prefix="search-auto-mana-") as directory:
            root = Path(directory)
            track = root / "track"
            deployment = SearchDeployment(
                f"smoke-{population}",
                smoke_checkpoint(root / "fixture.safetensors"),
                "float32",
                "cpu",
            )
            # FDN deal 0 exhausted the random policy fixture's stack capacity.
            live_index = 0 if population == "tla" else 1
            live = live_job(
                population,
                ("auto", "manual"),
                deployment,
                range(live_index, live_index + deals),
            )
            search = search_job(
                population,
                "screen",
                "depth12-auto-vs-manual",
                rollout_arm("depth12", "auto", smoke=True),
                rollout_arm("depth12", "manual", smoke=True),
                deployment,
                sweep.SCREEN[population][:deals],
            )
            policies = resident_policies("cpu")
            with evaluating(
                live.tournament,
                experiment=EXPERIMENT,
                directory=track,
                run="smoke-live",
            ) as evaluation:

                def store(
                    match: Match[LiveDeal], outcome: Tables | Result | Exception
                ) -> None:
                    if isinstance(outcome, Exception):
                        evaluation.fail(match, outcome)
                    evaluation.store(match, outcome)

                play_live(evaluation.matches, store, policies=policies, slots=1)
            with evaluating(
                search.tournament,
                experiment=EXPERIMENT,
                directory=track,
                run="smoke-search",
            ) as evaluation:
                for match in evaluation.matches:
                    result = play_search_match(
                        match,
                        policies=policies,
                        pairing=partial(sweep.pairing, population=population),
                    )
                    evaluation.store(match, sweep.require_full_offers(result))
            records = read_runs(track, ("smoke-live", "smoke-search"))
            for record in records:
                if len(record.deals) != deals or any(
                    deal.score is None for deal in record.deals
                ):
                    raise ValueError(f"{record.path}: incomplete replay evidence")
                if record.live is not None and record.live.timed_games != 4 * deals:
                    raise ValueError(f"{record.path}: incomplete live timing receipt")
                if record.panel == "screen" and {
                    phase.seat for phase in record.phases
                } != {0, 1}:
                    raise ValueError(
                        f"{record.path}: both rollout arms must retain searched roots"
                    )
            return f"{population.upper()} · {4 * deals} replay-verified legs per matchup · zero truncations\n\n{summarize(records)}"
    finally:
        torch.set_num_threads(threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("smoke")
    local.add_argument("--population", choices=sweep.POPULATIONS, required=True)
    local.add_argument("--deals", type=int, default=1)
    read = commands.add_parser("summarize")
    read.add_argument(
        "--input", required=True, help="Etude runs directory or bucket URI"
    )
    read.add_argument(
        "--run", required=True, action="append", help="Held run or grouped launch ID"
    )
    args = parser.parse_args()
    if args.command == "smoke":
        print(smoke(args.population, args.deals))
    else:
        records = read_runs(args.input, args.run)
        baseline_runs = [
            SCREEN_BASELINES[
                (record.population, record.label.removesuffix("-auto-vs-raw"))
            ]
            for record in records
            if record.panel == "screen" and record.label.endswith("-auto-vs-raw")
        ]
        if baseline_runs:
            records.extend(
                read_runs(args.input, baseline_runs, experiment=sweep.EXPERIMENT)
            )
        print(summarize(records))


if __name__ == "__main__":
    main()
