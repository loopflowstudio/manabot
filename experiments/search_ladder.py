"""Declare the TLA search ladder and read its Etude deliveries offline.

A stage file selects a deployment, panel, and measured or frozen comparison
budgets. Keep the same file when retrying a delivery and use a fresh pass ID
for a deliberate remeasurement.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from decimal import Decimal
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.errors import EtudeError, LauncherError
from etude.eval.records import Code, Environment, Match, TournamentRun
from etude.eval.result import Result
from etude.jobs import EvalJob, ExperimentState
from etude.records import ArtifactRef
from etude.run import RunListing
from etude.storage import storage_from_uri
from pydantic import Field, JsonValue, field_validator

from manabot.eval.agents import resident_policies
from manabot.eval.pairing import PairingSpec
from manabot.eval.search_benchmark import (
    BUILT_IN_CHOOSERS,
    CONFIRM,
    HISTORICAL_TIMING,
    RAW,
    SCREEN,
    STANDARD_ANCHORS,
    BudgetTiming,
    DealResult,
    DecisionContext,
    SearchArm,
    SearchChoice,
    SearchDeal,
    SearchDeliverySource,
    SearchDeployment,
    SearchExecution,
    SearchRun,
    Timing,
    calibrate_budget,
    play_search_match,
    raw_choice,
    score_interval,
    search_environment,
    search_eval_jobs,
    search_results,
    search_tournament_name,
)
from manabot.eval.tla_trophy_deals import held_out_deal
from manabot.infra.identity import StrictModel
from manabot.sim.matchup import DeckMatchup
import managym

EXPERIMENT = "search_ladder"
STAGE_FILE = "MANABOT_SEARCH_STAGE"
L40S = SearchExecution(placement="rp-l40s-s6", threads=1)
W64_DEPLOYMENT = SearchDeployment(
    "w64",
    CheckpointRef(
        experiment="tla_trophies_floor",
        job="tau-x2",
        seed=40902,
        name="out/policies/00001000-raw.safetensors",
        at={"updates": 1000},
        artifact=ArtifactRef(
            uri="r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors",
            sha256="e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd",
            size_bytes=5671666,
        ),
    ),
    "float32",
    "cuda",
    search_execution=L40S,
)
W384_DEPLOYMENT = SearchDeployment(
    "w384l8",
    CheckpointRef(
        experiment="tla_fdn_champion",
        job="w384l8",
        seed=65501,
        name="out/policies/00000800-raw.safetensors",
        at={"updates": 800},
        artifact=ArtifactRef(
            uri="r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors",
            sha256="07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b",
            size_bytes=106746778,
        ),
    ),
    "bf16",
    "cuda",
    search_execution=L40S,
)
CHAMPION_DEPLOYMENT = SearchDeployment(
    "w384l8-g4",
    CheckpointRef(
        experiment="g4_champion_credit",
        job="champion-u4000",
        seed=65501,
        name="out/policies/00001600-raw.safetensors",
        at={"updates": 1600},
        artifact=ArtifactRef(
            uri="r2://manabot/jobs/g4_champion_credit/champion-u4000@65501/out/policies/00001600-raw.safetensors",
            sha256="71c317f6796c133c38cc3b9107aa528200661f24fd9af5060ba53478ae9cdbba",
            size_bytes=121280178,
        ),
    ),
    "bf16",
    "cuda",
    search_execution=L40S,
)
DEPLOYMENTS = {
    deployment.name: deployment
    for deployment in (W64_DEPLOYMENT, W384_DEPLOYMENT, CHAMPION_DEPLOYMENT)
}


class FrozenBudget(StrictModel):
    """An integer budget frozen from a measured calibration screen, keyed in `FROZEN`."""

    algorithm: str
    budget: int = Field(gt=0)
    screen: str
    observed_seconds: float = Field(gt=0, allow_inf_nan=False)
    params: dict[str, JsonValue] = Field(default_factory=dict)


# (deployment, target seconds, algorithm) -> budget from a measured Etude screen.
FROZEN: dict[tuple[str, float, str], FrozenBudget] = {
    ("w384l8", 0.5, "flat_mirror"): FrozenBudget(
        algorithm="flat_mirror",
        budget=96,
        screen="search_ladder/evals-9158db38e629",
        observed_seconds=0.3527,
        params={"beta": 1.0},
    ),
    ("w384l8", 0.5, "mirror_tree"): FrozenBudget(
        algorithm="mirror_tree",
        budget=256,
        screen="search_ladder/evals-6be22bce9279",
        observed_seconds=0.3747,
        params={"beta": 1.0},
    ),
}


def frozen_arm(deployment: str, target: float, algorithm: str) -> SearchArm:
    frozen = FROZEN[(deployment, target, algorithm)]
    return SearchArm(
        algorithm=frozen.algorithm,
        budget=frozen.budget,
        params=dict(frozen.params),
    )


class Comparison(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9-]+$")
    candidate: SearchArm
    opponent: SearchArm | Literal["anchors"] | None = "anchors"
    target_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @property
    def opponents(self) -> tuple[SearchArm | None, ...]:
        if self.opponent != "anchors":
            return (self.opponent,)
        return (None,) if self.candidate == RAW else STANDARD_ANCHORS


class Stage(StrictModel):
    deployment: str = "w64"
    panel: Literal["screen", "confirm"] = "screen"
    pass_id: str = Field(default="initial", pattern=r"^[a-z0-9-]+$")
    workers: int = Field(default=1, gt=0)
    compiled: bool = False
    search_execution: SearchExecution = L40S
    deals: int | None = Field(default=None, gt=0)
    positions: tuple[int, ...] | None = Field(default=None, min_length=1)
    comparisons: tuple[Comparison, ...] = Field(min_length=1)
    max_hours_per_job: float = Field(default=2, gt=0, allow_inf_nan=False)
    max_usd_per_job: Decimal | None = Field(default=Decimal("2.50"), gt=0)

    @field_validator("deployment")
    @classmethod
    def known_deployment(cls, name: str) -> str:
        if name not in DEPLOYMENTS:
            raise ValueError(f"deployment must be one of {sorted(DEPLOYMENTS)}")
        return name


INITIAL = Stage(
    comparisons=(
        Comparison(name="raw", candidate=RAW),
        Comparison(
            name="flat", candidate=SearchArm(algorithm="flat_mirror", budget=32)
        ),
        Comparison(
            name="tree", candidate=SearchArm(algorithm="mirror_tree", budget=128)
        ),
    )
)


def read_stage(path: Path | None) -> Stage:
    return INITIAL if path is None else Stage.model_validate_json(path.read_bytes())


def play(match: Match[SearchDeal]) -> Result:
    return play_search_match(match)


def stage_positions(stage: Stage) -> Sequence[int]:
    defaults = SCREEN if stage.panel == "screen" else CONFIRM
    positions = defaults if stage.positions is None else stage.positions
    if stage.deals is not None and stage.deals > len(positions):
        raise ValueError(f"{stage.panel} has {len(positions)} deals")
    return positions[: stage.deals]


def jobs_for(stage: Stage) -> list[EvalJob]:
    from experiments.search_ladder import play as canonical_play

    deployment = replace(
        DEPLOYMENTS[stage.deployment],
        workers=stage.workers,
        search_execution=stage.search_execution,
        compiled=stage.compiled,
    )
    positions = stage_positions(stage)
    if len({comparison.name for comparison in stage.comparisons}) != len(
        stage.comparisons
    ):
        raise ValueError("comparison names must be distinct in a stage")
    if (
        stage.max_usd_per_job is not None
        and stage.max_usd_per_job * sum(len(c.opponents) for c in stage.comparisons)
        > 20
    ):
        raise ValueError("stage exceeds the USD 20 study cap")
    environment = search_environment()
    return [
        job
        for comparison in stage.comparisons
        for job in search_eval_jobs(
            deployment=deployment,
            environment=environment,
            play=canonical_play,
            arms=(comparison.candidate,),
            panel=stage.panel,
            opponents=comparison.opponents,
            pass_id=f"{stage.pass_id}-{comparison.name}",
            positions=positions,
            max_hours=stage.max_hours_per_job,
            max_usd=stage.max_usd_per_job,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    path = os.environ.get(STAGE_FILE)
    return jobs_for(read_stage(Path(path) if path else None))


@dataclass(frozen=True)
class MeasuredComparison:
    label: str
    run: SearchRun
    target: float | None = None


@dataclass(frozen=True)
class HeldMember:
    folder: str
    launch: str | None

    @property
    def name(self) -> str:
        return self.folder.rstrip("/").rsplit("/", 1)[-1]

    @property
    def scope(self) -> str:
        return self.folder.removesuffix(self.name + "/")


def held_members(listing: RunListing, experiment: str, run: str) -> list[HeldMember]:
    found = []
    for folder in listing.folders.get(run, ()):
        declaration = listing.declaration(folder)
        if declaration is None or declaration.experiment != experiment:
            continue
        if declaration.members is not None:
            prefixes = [folder + member + "/" for member in declaration.members]
            launch = declaration.id
        else:
            prefixes = [folder]
            parent_prefix = folder.removesuffix(declaration.id + "/")
            parent = (
                listing.declaration(parent_prefix) if parent_prefix != folder else None
            )
            launch = (
                parent.id
                if parent and declaration.id in (parent.members or ())
                else None
            )
        found.extend(
            HeldMember(prefix, launch)
            for prefix in prefixes
            if prefix + "tournament.json" in listing.objects
        )
    if not found:
        raise ValueError(f"{experiment}/{run}: no held Etude tournament manifests")
    if len(found) != len({member.name for member in found}):
        raise ValueError(
            f"{experiment}/{run}: multiple held copies; name the grouped launch"
        )
    return found


def retained_allocations(
    experiment: str, launches: set[str]
) -> dict[tuple[str, str], str]:
    """Join the exact worker attempt to the launcher's assigned machine class."""
    if not launches:
        return {}
    from etude.launch.client import standing

    try:
        rows = standing(experiment)
    except (EtudeError, LauncherError, OSError):
        return {}
    allocations = {}
    for row in rows:
        record, status = row.record, row.status
        if record.id not in launches or not status.attempt or not status.machine:
            continue
        launch = record.launch
        if launch.rent and re.fullmatch(
            re.escape(launch.rent) + r"-[a-f0-9]+", status.machine
        ):
            placement = launch.rent
        else:
            placement = launch.pool
        if placement:
            allocations[record.id, status.attempt] = placement
    return allocations


def held_comparisons(
    listing: RunListing,
    experiment: str,
    runs: Sequence[str],
    stage: Stage | None,
    retries: Sequence[str] = (),
) -> tuple[list[MeasuredComparison], list[str]]:
    from etude.eval.query import statsdb

    originals = list(
        dict.fromkeys(
            member for run in runs for member in held_members(listing, experiment, run)
        )
    )
    retry_members = list(
        dict.fromkeys(
            member
            for retry in retries
            for member in held_members(listing, experiment, retry)
            if member not in originals
        )
    )
    manifests = {
        member: TournamentRun.model_validate_json(
            listing.storage.get(member.folder + "tournament.json")
        )
        for member in originals
    }
    uses_placement = any(
        "placement" in held.tournament.environment.config.get("execution", {})
        for held in manifests.values()
    )
    members = [*originals, *retry_members]
    launches = {member.launch for member in members if member.launch is not None}
    allocations = retained_allocations(experiment, launches) if uses_placement else {}

    # Etude can reuse a member name when a second launch retries the exact
    # same set of keys. Scope each index to its physical launch before reading.
    by_scope: dict[str, list[str]] = {}
    counts = Counter(member.name for member in members)
    for member in members:
        by_scope.setdefault(member.scope, []).append(member.folder)
    with ExitStack() as stack:
        databases = {}
        for scope, folders in by_scope.items():
            scoped = RunListing(
                storage_from_uri(listing.storage.uri(scope)),
                {
                    key.removeprefix(scope): listing.objects[key]
                    for key in listing.keys_in(folders)
                },
            )
            databases[scope] = stack.enter_context(statsdb(experiment, scoped))

        sources = {
            member: SearchDeliverySource(
                member.name if counts[member.name] == 1 else member.folder.rstrip("/"),
                databases[member.scope],
                member.name,
                member.launch,
            )
            for member in members
        }
        records = [
            search_results(
                held,
                [sources[member], *(sources[retry] for retry in retry_members)],
                allocations=allocations,
            )
            for member, held in manifests.items()
        ]
    if stage is None:
        comparisons = [MeasuredComparison(record.name, record) for record in records]
        return comparisons, []
    if not any(record.pass_id.startswith(stage.pass_id + "-") for record in records):
        raise ValueError(
            f"{experiment}: no tournaments held for stage {stage.pass_id} in {', '.join(runs)}"
        )

    by_name = {record.name: record for record in records}
    comparisons = []
    missing = []
    for comparison in stage.comparisons:
        pass_id = f"{stage.pass_id}-{comparison.name}"
        for opponent in comparison.opponents:
            name = search_tournament_name(
                stage.deployment, stage.panel, pass_id, comparison.candidate, opponent
            )
            label = comparison.name
            if comparison.opponent == "anchors" and opponent is None:
                label += " / heuristic"
            if (record := by_name.pop(name, None)) is None:
                missing.append(label)
            else:
                comparisons.append(
                    MeasuredComparison(label, record, comparison.target_seconds)
                )
    # Labels must never hide a held schedule.
    comparisons.extend(
        MeasuredComparison(record.name, record) for record in by_name.values()
    )
    return comparisons, missing


def direct_delta(deals: Sequence[DealResult]) -> str:
    # Candidate minus opponent in the very same games: s - (1 - s).
    return paired_delta(
        deals,
        [
            replace(deal, score=None if deal.score is None else 1 - deal.score)
            for deal in deals
        ],
    )


def paired_delta(
    deals: Sequence[DealResult],
    control: Sequence[DealResult],
    *,
    mark_preliminary: bool = False,
) -> str:
    common = {deal.key for deal in deals} & {deal.key for deal in control}
    paired = {deal.key for deal in deals if deal.score is not None} & {
        deal.key for deal in control if deal.score is not None
    }
    suffix = " preliminary" if mark_preliminary and len(paired) < len(CONFIRM) else ""
    counts = f"{len(paired)}/{len(common)}"
    if (delta := score_interval(deals, control)) is None:
        return f"— ({counts}){suffix}"
    return (
        f"{100 * delta.mean:+.1f} pp [{100 * delta.lower:+.1f}, "
        f"{100 * delta.upper:+.1f}] ({counts}){suffix}"
    )


def diagnostics(
    deals: Sequence[DealResult], deliveries: Sequence[DealResult]
) -> list[str]:
    work = [deal.work for deal in deals if deal.work is not None]
    n = sum(len(deal.times[0]) for deal in deals if deal.work is not None)
    cells = (
        [
            *(
                f"{sum(getattr(row, field) for row in work) / n:.2f}"
                for field in (
                    "depth",
                    "leaf_ply",
                    "branches",
                    "commands",
                )
            ),
            f"{sum(row.skips for row in work) / n:.1%}",
            f"{sum(row.root_truncated for row in work)} / {sum(row.simulated_truncated for row in work)}",
        ]
        if n
        else ["—"] * 6
    )
    runtimes = set()
    starts: dict[str, list[int]] = {}
    rss = []
    cuda = []
    for deal in deals:
        execution = deal.execution or {}
        inference = execution.get("inference")
        search = execution.get("search")
        if isinstance(inference, dict):
            layout = inference.get("layout")
            description = (
                f"{layout.get('attention')}/{layout.get('facts')}"
                f"{'/bucketed' if layout.get('bucketed_shapes') else ''}"
                if isinstance(layout, dict)
                else "no layout"
            )
            runtimes.add(
                f"{inference.get('backend')} {inference.get('device')} "
                f"{inference.get('precision')} {description}"
                f"{' compiled' if inference.get('compiled') else ''}"
                + (
                    f", {search['placement']} / {search['threads']} native thread(s)"
                    if isinstance(search, dict) and "placement" in search
                    else ""
                )
            )
        if isinstance(search, dict):
            started = search.get("started_ms")
            if deal.run and isinstance(started, int):
                starts.setdefault(deal.run, []).append(started)
            for key, values in (
                ("peak_rss_bytes", rss),
                ("peak_cuda_reserved_bytes", cuda),
            ):
                value = search.get(key)
                if isinstance(value, int):
                    values.append(value)
    ends: dict[str, int] = {}
    for deal in deliveries:
        if deal.run and deal.delivered_ms is not None:
            ends[deal.run] = max(ends.get(deal.run, 0), deal.delivered_ms)
    elapsed = (
        sum(ends[run] - min(times) for run, times in starts.items() if run in ends)
        / 3_600_000
    )
    return cells + [
        f"{4 * len(deals) / elapsed:.0f}" if elapsed > 0 else "—",
        ", ".join(sorted(runtimes)) or "—",
        " / ".join(
            f"{max(values) / 2**30:.2f}" if values else "—" for values in (rss, cuda)
        ),
    ]


def score_text(deals: Sequence[DealResult]) -> str:
    interval = score_interval(deals)
    if interval is None:
        return "—"
    return f"{interval.mean:.1%} [{interval.lower:.1%}, {interval.upper:.1%}]"


def opponent_label(opponent: SearchArm | Code) -> str:
    if isinstance(opponent, SearchArm):
        return opponent.algorithm
    return str(opponent.config.get("version", opponent.name))


def anchor_scores(raw: MeasuredComparison, heuristic: MeasuredComparison) -> str:
    raw_deals = {deal.key: deal for deal in raw.run.deals}
    heuristic_deals = {deal.key: deal for deal in heuristic.run.deals}
    shared = raw_deals.keys() & heuristic_deals.keys()
    complete = {
        key
        for key in shared
        if raw_deals[key].score is not None and heuristic_deals[key].score is not None
    }
    raw_score = score_text([raw_deals[key] for key in complete])
    heuristic_score = score_text([heuristic_deals[key] for key in complete])
    return (
        f"| {raw.label} | {opponent_label(heuristic.run.opponent)} | "
        f"{len(complete)}/{len(shared)} | {raw_score} | {heuristic_score} |"
    )


def raw_identity_anchor(heuristic: MeasuredComparison) -> str:
    deals = heuristic.run.deals
    complete = [deal for deal in deals if deal.score is not None]
    label = heuristic.label.removesuffix(" / heuristic")
    return (
        f"| {label} | {opponent_label(heuristic.run.opponent)} | "
        f"{len(complete)}/{len(deals)} | 50.0% (identity) | {score_text(complete)} |"
    )


def anchor_rows(comparisons: Sequence[MeasuredComparison]) -> list[str]:
    raw_comparisons = [c for c in comparisons if c.run.opponent == RAW]
    rows = []
    for comparison in comparisons:
        run = comparison.run
        if not (isinstance(run.opponent, Code) and run.opponent.name == "heuristic"):
            continue
        raw_match = next(
            (
                other
                for other in raw_comparisons
                if other.run.checkpoint == run.checkpoint
                and other.run.environment.identity == run.environment.identity
                and other.run.pass_id == run.pass_id
                and other.run.candidate == run.candidate
            ),
            None,
        )
        if raw_match is not None:
            rows.append(anchor_scores(raw_match, comparison))
        elif run.candidate == RAW:
            rows.append(raw_identity_anchor(comparison))
    return rows


def paired_rows(comparisons: Sequence[MeasuredComparison]) -> list[str]:
    rows = []
    for i, high in enumerate(comparisons):
        for low in comparisons[:i]:
            if (
                high.run.checkpoint != low.run.checkpoint
                or high.run.environment.identity != low.run.environment.identity
                or high.run.opponent != low.run.opponent
                or not high.run.timing_fingerprint
                or high.run.timing_fingerprint != low.run.timing_fingerprint
            ):
                continue
            delta = paired_delta(high.run.deals, low.run.deals, mark_preliminary=True)
            rows.append(f"| {high.label} − {low.label} | {delta} |")
    return rows


def render_results(
    title: str,
    comparisons: Sequence[MeasuredComparison],
    unheld: Sequence[str] = (),
) -> str:
    lines = [
        f"## {title}",
        "",
        "| Comparison | Target (s) | Budget | Mean / Median / p95 (s) | Target met | Deals | Score (95% CI) | Candidate − opponent (95% CI, paired/scheduled) | Incumbent mean / p95 (s) | Time ratio |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- | ---: |",
    ]
    work = []
    missing = []
    retry_notes = []
    timing_notes = []
    runs = set()
    for comparison in comparisons:
        run = comparison.run
        deals = run.deals
        complete = [deal for deal in deals if deal.score is not None]
        target = comparison.target
        rival = opponent_label(run.opponent)
        first = f"{run.candidate.algorithm} vs {rival} ({comparison.label})"
        counts = f"{len(complete)}/{len(deals)}"
        if len(complete) < len(CONFIRM):
            counts += " preliminary"
        cells = [
            first,
            "—" if target is None else f"{target:.2f}",
            str(run.candidate.budget or "—"),
        ]
        if not complete:
            cells.extend(["—", "—", counts, "—", direct_delta(deals), "—", "—"])
        else:
            fingerprint = run.timing_fingerprint
            issues = {deal.timing_issue for deal in complete if deal.timing_issue}
            historical = issues == {HISTORICAL_TIMING}
            if fingerprint is None:
                timing_notes.append(
                    f"- {comparison.label}: {', '.join(sorted(issues)) or 'mixed or missing inference execution'}"
                )
            timing = (
                Timing.measure([time for deal in complete for time in deal.times[0]])
                if fingerprint or historical
                else None
            )
            compliance = "—"
            if timing and target is not None and fingerprint:
                compliance = "yes" if timing.meets(target) else "missed"
            opponent_timing = "—"
            ratio = "—"
            if timing and isinstance(run.opponent, SearchArm) and run.opponent != RAW:
                other = Timing.measure(
                    [time for deal in complete for time in deal.times[1]]
                )
                opponent_timing = f"{other.mean:.4f} / {other.p95:.4f}"
                if target is not None and fingerprint:
                    opponent_timing += " (met)" if other.meets(target) else " (missed)"
                ratio_value = timing.mean / other.mean
                ratio_band = "matched" if 0.90 <= ratio_value <= 1.10 else "unmatched"
                ratio = f"{ratio_value:.2f}× ({ratio_band})"
            cells.extend(
                [
                    f"{timing.mean:.4f} / {timing.median:.4f} / {timing.p95:.4f}"
                    if timing
                    else "—",
                    compliance,
                    counts,
                    score_text(complete),
                    direct_delta(deals),
                    opponent_timing,
                    ratio,
                ]
            )
            work.append(
                "| "
                + " | ".join([comparison.label, *diagnostics(complete, deals)])
                + " |"
            )
        lines.append("| " + " | ".join(cells) + " |")
        for deal in deals:
            if deal.run:
                runs.add(deal.run)
            if deal.missing:
                detail = " ".join(deal.missing.split())
                missing.append(f"- {comparison.label}, deal {deal.seed}: {detail}")
            if deal.original_failure and deal.original_failure != "no delivery":
                detail = " ".join(deal.original_failure.split())
                retry_notes.append(
                    f"- {comparison.label}, deal {deal.seed}: {detail} (replayed in `{deal.run}`)"
                )
    if work:
        lines.extend(
            [
                "",
                "| Work per candidate decision | Depth | Leaf ply | Root branches | Commands | Skip rate | Truncated root / sim (count) | Verified legs / observed job h | Actual inference | Peak RSS / CUDA reserved (GiB) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
                *work,
                "",
                "Observed job hours sum the first-start to last-delivery windows per supplying run. They exclude gaps between retries, provisioning, and teardown.",
            ]
        )
    anchors = anchor_rows(comparisons)
    if anchors:
        lines.extend(
            [
                "",
                "| Candidate | Heuristic | Complete / shared deals | vs raw (95% CI) | vs heuristic (95% CI) |",
                "| --- | --- | ---: | --- | --- |",
                *anchors,
            ]
        )
    paired = paired_rows(comparisons)
    if paired:
        lines.extend(
            [
                "",
                "| Comparison against the same opponent | Difference (95% CI, paired/scheduled) |",
                "| --- | --- |",
                *paired,
            ]
        )
    if runs:
        lines.extend(
            ["", "Deliveries: " + ", ".join(f"`{run}`" for run in sorted(runs))]
        )
    if unheld:
        lines.extend(["", "Not yet held: " + ", ".join(unheld)])
    if missing:
        lines.extend(["", "### Missing deals", "", *missing])
    if retry_notes:
        lines.extend(["", "### Recovered deals", "", *retry_notes])
    if timing_notes:
        lines.extend(["", "### Timing provenance", "", *timing_notes])
    return "\n".join(lines)


def summarize(
    experiment: str,
    runs: Sequence[str],
    source: str | Path,
    stage: Stage | None = None,
    retries: Sequence[str] = (),
) -> str:
    listing = RunListing.read(storage_from_uri(source))
    results, unheld = held_comparisons(listing, experiment, runs, stage, retries)
    return render_results(
        ", ".join(f"{experiment}/{run}" for run in runs), results, unheld
    )


def calibrate(
    experiment: str,
    runs: Sequence[tuple[str, Stage | None]],
    source: str | Path,
    comparison: str,
    target: float,
    retries: Sequence[str] = (),
) -> str:
    if not isfinite(target) or target <= 0:
        raise ValueError("calibration target must be a positive number of seconds")
    history = []
    raw_fallback: float | None = None
    in_match_raw: float | None = None
    original = None
    deployment = None
    listing = RunListing.read(storage_from_uri(source))
    expected = {(d.seed, (d.first, d.second)) for d in map(held_out_deal, SCREEN)}
    for run, stage in runs:
        measurements, _ = held_comparisons(listing, experiment, (run,), stage, retries)
        for row in measurements:
            record = row.run
            if record.opponent != RAW:
                continue
            raw = record.candidate == RAW
            if (
                not raw
                and row.label != comparison
                and record.pass_id != comparison
                and record.candidate.algorithm != comparison
            ):
                continue
            deals = record.deals
            if len(deals) != len(SCREEN) or {deal.key for deal in deals} != expected:
                raise ValueError(
                    f"{record.name} needs exact screen membership (192–207)"
                )
            if any(deal.score is None for deal in deals):
                raise ValueError(
                    f"{record.name} needs all {len(SCREEN)} replayed screen deals"
                )
            fingerprint = record.timing_fingerprint
            if fingerprint is None:
                detail = next(
                    (deal.timing_issue for deal in deals if deal.timing_issue), None
                )
                raise ValueError(
                    f"{record.name}: {detail or 'mixed or missing inference execution'}"
                )
            runtime = (record.checkpoint, record.environment.identity, fingerprint)
            if deployment is not None and runtime != deployment:
                raise ValueError(
                    "calibration requires one deployment and the same screen execution settings, including placement and native threads"
                )
            deployment = runtime
            first_times = [time for deal in deals for time in deal.times[0]]
            if raw:
                # Fallback for held stages that seated raw vs raw.
                raw_fallback = raw_fallback or (sum(first_times) / len(first_times))
                continue
            # The raw opponent's seat in this same match shares its machine load.
            in_match = [time for deal in deals for time in deal.times[1]]
            if in_match:
                in_match_raw = sum(in_match) / len(in_match)
            arm = record.candidate
            settings = (arm.algorithm, arm.params)
            if original is None:
                original = settings
            if settings != original or arm.budget is None:
                raise ValueError(
                    "calibration history must vary only the candidate's integer budget"
                )
            history.append(BudgetTiming(arm.budget, Timing.measure(first_times)))
    raw_seconds = in_match_raw if in_match_raw is not None else raw_fallback
    if raw_seconds is None or not history:
        raise ValueError(
            "calibration needs a candidate-vs-raw screen with raw-seat times"
            " (or a held raw vs raw screen) and a measured search budget"
        )
    measured = calibrate_budget(history, raw_seconds=raw_seconds, target=target)
    return json.dumps(
        {
            "target_seconds": target,
            "raw_seconds": raw_seconds,
            "closest_budget": measured.closest.budget,
            "closest_mean_seconds": measured.closest.timing.mean,
            "next_budget": measured.next_budget,
            "reason": measured.reason,
        },
        indent=2,
    )


def fixture_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    return replace(raw_choice(ctx, arm), reason="registered-smoke")


def smoke_pairing(deal: SearchDeal) -> PairingSpec:
    # Bounded games of land plays and deck exhaustion exercise native
    # offers, hidden hands, search, and terminal replay without the corpus.
    matchup = DeckMatchup(
        population_sha256="0" * 64,
        entries=("mountains", "forests"),
        lists=(managym.Deck({"Mountain": 40}), managym.Deck({"Forest": 40})),
        decklists="open",
    )
    return PairingSpec(matchup, deal.seed, "cross", 120, "search-smoke")


def smoke_checkpoint(path: Path) -> CheckpointRef:
    import torch

    from experiments.eval_throughput import checkpoint_ref
    from manabot.backends.torch.checkpoint import save_checkpoint
    from manabot.backends.torch.policy import ActorCritic
    from manabot.env.observation import ObservationSpace
    from manabot.infra.config import ModelConfig

    space = ObservationSpace()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(738)
        policy = ActorCritic(
            space,
            ModelConfig(
                hidden_dim=8,
                num_attention_heads=2,
                value_kind="categorical_wdl",
                world=managym.WORLD_SETUP,
            ),
        )
    save_checkpoint(policy, space, path, player_configs=None)
    return checkpoint_ref(path, EXPERIMENT)


def smoke(deals: int) -> str:
    import torch

    if not 1 <= deals <= len(SCREEN):
        raise ValueError(f"smoke needs 1–{len(SCREEN)} deals")
    choosers = {**BUILT_IN_CHOOSERS, "fixture": fixture_choice}
    arms = (
        RAW,
        SearchArm(algorithm="flat_mirror", budget=2, params={"depth": 1}),
        SearchArm(algorithm="mirror_tree", budget=2, params={"depth": 1, "worlds": 1}),
        SearchArm(algorithm="fixture", budget=1),
    )
    lines = [
        "arm           legs verified  mean_s  p95_s  skip%  depth  commands  next_budget(0.5s)"
    ]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory(prefix="search-smoke-") as directory:
            checkpoint = smoke_checkpoint(Path(directory) / "smoke.safetensors")
            deployment = SearchDeployment("smoke", checkpoint, "float32", "cpu")
            policies = resident_policies("cpu")
            jobs = search_eval_jobs(
                deployment=deployment,
                environment=Environment(name="search-smoke", files="0" * 64),
                play=play,
                arms=arms,
                panel="screen",
                opponents=(RAW,),
                positions=SCREEN[:deals],
                pass_id="smoke",
            )
            raw_seconds = 0.0
            for arm, job in zip(arms, jobs, strict=True):
                rows = []
                verified = 0
                for seating in job.tournament.seatings:
                    (match,) = seating.matches()
                    result = play_search_match(
                        match,
                        choosers=choosers,
                        policies=policies,
                        pairing=smoke_pairing,
                    )
                    verified += len(result.blobs)
                    rows.extend(
                        row
                        for row in result.tables["search_decisions"]
                        if row["seat"] == 0
                    )
                timing = Timing.measure([float(row["seconds"]) for row in rows])
                if arm.budget is None:
                    raw_seconds = timing.mean
                    proposal = "—"
                else:
                    calibration = calibrate_budget(
                        [BudgetTiming(arm.budget, timing)],
                        raw_seconds=raw_seconds,
                        target=0.5,
                    )
                    proposal = (
                        str(calibration.next_budget or calibration.closest.budget)
                        + f" ({calibration.reason})"
                    )
                skips = sum(bool(row["skipped"]) for row in rows) / len(rows)
                depth = sum(int(row["depth"]) for row in rows) / len(rows)
                commands = sum(int(row["commands"]) for row in rows) / len(rows)
                lines.append(
                    f"{arm.algorithm:<13} {verified:>4} {verified:>8} {timing.mean:>7.4f} {timing.p95:>7.4f} {skips:>6.1%} {depth:>6.1f} {commands:>9.1f}  {proposal}"
                )
    finally:
        torch.set_num_threads(threads)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("smoke")
    local.add_argument("--deals", type=int, default=1)
    report = commands.add_parser("summarize")
    report.add_argument(
        "--input", required=True, help="Etude runs directory or bucket URI"
    )
    report.add_argument("--stage", type=Path)
    report.add_argument("--experiment", default=EXPERIMENT)
    report.add_argument(
        "--run",
        required=True,
        action="append",
        help="Held Etude run or grouped launch ID (repeat for shards of one stage)",
    )
    calibration = commands.add_parser("calibrate")
    calibration.add_argument(
        "--input", required=True, help="Etude runs directory or bucket URI"
    )
    calibration.add_argument("--stage", action="append", metavar="FILE")
    calibration.add_argument("--experiment", default=EXPERIMENT)
    calibration.add_argument(
        "--run",
        required=True,
        action="append",
        help="Held Etude run or grouped launch ID, in measurement order",
    )
    calibration.add_argument("--comparison", required=True)
    calibration.add_argument("--target", type=float, required=True)
    for reader in (report, calibration):
        reader.add_argument(
            "--retry-run",
            action="append",
            default=[],
            help="Read missing replays from this held run or grouped launch ID",
        )
    args = parser.parse_args()
    if args.command == "smoke":
        print(smoke(args.deals))
    elif args.command == "calibrate":
        if args.stage and len(args.stage) != len(args.run):
            parser.error("supply one --stage per --run, or omit --stage")
        stages = (
            [
                read_stage(None if path == "initial" else Path(path))
                for path in args.stage
            ]
            if args.stage
            else [None] * len(args.run)
        )
        print(
            calibrate(
                args.experiment,
                list(zip(args.run, stages, strict=True)),
                args.input,
                args.comparison,
                args.target,
                args.retry_run,
            )
        )
    else:
        print(
            summarize(
                args.experiment,
                args.run,
                args.input,
                read_stage(args.stage) if args.stage else None,
                args.retry_run,
            )
        )


if __name__ == "__main__":
    main()
