"""Held-out deals and checkpoint comparisons for standing TLA trophy trials.

Each tournament shares a checkpoint slot across candidate seeds. At equal
time, each candidate checkpoint pairs with one pin from every control run.
The slot seats all candidates paired with the same pin, even at different updates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Environment,
    Match,
    Seating,
)
from etude.eval.result import Emit
from etude.eval.source import digest_files
from etude.report import Curve, Include, Matches, Report, Score
from pydantic import Field

from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.pairing import PairingSpec
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel
from manabot.pools import Pool
from manabot.recipes.tla_trophy_cohort import (
    ControlCheckpoint,
    ControlRun,
    Preset,
    cohort,
)
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, deck, playable
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import EvalPrecision

if TYPE_CHECKING:
    from etude.jobs import EvalJob, ExperimentState

DEALS = 32
ENDPOINT_DEALS = 160
TIME_TOLERANCE = 0.15
HEURISTIC: dict[str, str | int] = {
    "kind": "heuristic",
    "max_actions": 64,
    "action_overflow": "first-legal",
}
type Family = Literal["heuristic", "equal-updates", "equal-time", "anchors"]


class Deal(StrictModel):
    first: int
    second: int
    seed: int
    # Keep float32's stored seating keys stable.
    precision: EvalPrecision = Field(
        default="float32", exclude_if=lambda value: value == "float32"
    )


def held_out_deal(index: int, precision: EvalPrecision = "float32") -> Deal:
    return Deal(
        first=index * 2, second=index * 2 + 1, seed=40900 + index, precision=precision
    )


def held_out_pairing(
    deal: Deal,
    pools: tuple[Pool, ...],
    corpus_sha256: str,
    *,
    arena: str = "tla-trophies",
) -> PairingSpec:
    first, second = pools[deal.first], pools[deal.second]
    matchup = DeckMatchup(
        population_sha256=corpus_sha256,
        entries=(first.id, second.id),
        lists=(deck(first), deck(second)),
        decklists="closed",
    )
    return PairingSpec(
        matchup=matchup,
        deal=deal.seed,
        matchup_mode="cross",
        game_seconds=120,
        arena=arena,
        precision=deal.precision,
    )


def trophy_heuristic(version: str | None) -> Code:
    config = HEURISTIC if version is None else {**HEURISTIC, "version": version}
    return Code(name="heuristic", source=heuristic_source_paths(), config=config)


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    return held_out_pairing(
        Deal.model_validate(match.config),
        playable("held_out"),
        corpus_input().sha256,
        arena="tla-trophy-standing",
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)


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


def control_evaluations(
    state: ExperimentState,
    *,
    name: str,
    preset: Preset,
    version: str,
) -> list[EvalJob]:
    """Seat a job's learner lines against the declared comparison cohort."""
    from etude.jobs import EvalJob

    selected = cohort(version)
    controls = selected.controls(preset)
    stride = 2 * preset.checkpoint_every
    lines = state.lines
    candidates = [line for line in lines if line.launch == name and line.checkpoints]
    if not candidates:
        return []

    # Etude divides each slot's games across the whole job and role, including
    # seed lines that have yet to save a checkpoint.
    scopes = {(line.job, line.role) for line in candidates}
    if len(scopes) != 1:
        raise ValueError(f"{name}: select candidate checkpoints from one job and role")
    (scope,) = scopes
    games = sum((line.job, line.role) == scope for line in lines)

    records = {c.key: c for run in state.runs for c in run.checkpoints}
    checkpoints: list[CheckpointRecord] = []
    timed: list[TimeComparison] = []
    for line in candidates:
        saved = [records[ref.key] for ref in line.checkpoints]
        checkpoints.extend(saved)
        timed.extend(
            pair
            for pair in time_comparisons(saved, controls, ended=line.ended)
            if pair.endpoint or pair.candidate.at["updates"] % stride == 0
        )

    pools = corpus_input()
    environment = Environment(
        name="tla-trophy-standing",
        files=digest_files(
            (
                Path(__file__),
                ROOT / "manabot/eval/pairing.py",
                ROOT / "manabot/eval/batch_play.py",
                ROOT / "manabot/recipes/tla_trophy_pools.py",
            )
        ),
        config={"pools": pools.sha256, "heuristic_version": HEURISTIC_VERSION},
    )
    setup = machine_setup(" --extra artifacts --extra evaluation")

    def job(
        family: Family,
        opponent: Code | CheckpointPlayer,
        held: Sequence[CheckpointRecord],
        deals: range,
    ) -> EvalJob:
        tag = family_tag(version, preset, name, family)
        label = tag
        if isinstance(opponent, CheckpointPlayer):
            label += "-" + opponent.name.replace("/", "-")
        if deals.start == DEALS:
            label += "-endpoint"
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
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    heuristic_checkpoints = [
        c
        for c in checkpoints
        if (updates := c.at.get("updates")) is not None
        and updates >= 0
        and updates % preset.checkpoint_every == 0
    ]
    jobs = []
    if heuristic_checkpoints:
        jobs.append(job("heuristic", heuristic, heuristic_checkpoints, base_deals))
    endpoints = [c for c in checkpoints if c.at.get("updates") == preset.updates]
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

    for control in controls:
        for pin in control.checkpoints:
            update = pin.updates
            if update % stride and update != preset.updates:
                continue
            held = [c for c in checkpoints if c.at.get("updates") == update]
            if held:
                deals = full_deals if update == preset.updates else base_deals
                jobs.append(job("equal-updates", control.player(update), held, deals))

    if endpoints:
        anchor_deals = range(ENDPOINT_DEALS, ENDPOINT_DEALS + DEALS)
        jobs.extend(
            job("anchors", anchor, endpoints, anchor_deals)
            for anchor in selected.anchors
        )
    return jobs


def control_report(name: str, preset: Preset, *, version: str) -> Report:
    from manabot.training.panels import ML, PERF
    from manabot.training.report import head_to_head

    selected = cohort(version)
    controls = selected.controls(preset)
    jobs_by_experiment: dict[str, set[str]] = defaultdict(set)
    tournaments_by_experiment: dict[str, set[str]] = defaultdict(set)
    omitted: list[str] = []
    for run in controls:
        jobs_by_experiment[run.experiment].add(run.run.split("@", 1)[0])
        compatible = {
            tournament
            for evaluation in run.heuristic_evaluations
            if evaluation.version == HEURISTIC_VERSION
            for tournament in evaluation.tournaments
        }
        tournaments_by_experiment[run.experiment].update(compatible)
        if not compatible:
            omitted.append(f"{run.experiment}/{run.run}")

    include = tuple(
        Include(
            experiment=experiment,
            jobs=tuple(sorted(jobs)),
            tournaments=tuple(sorted(tournaments_by_experiment[experiment])),
        )
        for experiment, jobs in jobs_by_experiment.items()
    )
    heuristic_title = "Score against the heuristic"
    if omitted:
        heuristic_title += (
            f" (no {HEURISTIC_VERSION} evaluation for {', '.join(omitted)})"
        )
    heuristic = (
        Matches(tag=family_tag(version, preset, name, "heuristic")),
        *(
            Matches(tournament=tournament)
            for tournament in dict.fromkeys(
                name for item in include for name in item.tournaments
            )
        ),
    )

    def comparison_seatings(family: Family) -> tuple[str, ...]:
        tag = family_tag(version, preset, name, family)
        return tuple(deal_name(tag, index) for index in range(ENDPOINT_DEALS))

    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title=heuristic_title, matches=heuristic),
            head_to_head(
                "Score at equal updates",
                comparison_seatings("equal-updates"),
            ),
            head_to_head(
                "Score at equal active training time",
                comparison_seatings("equal-time"),
            ),
            Curve(
                title="Score against the anchors",
                matches=Matches(tag=family_tag(version, preset, name, "anchors")),
            ),
        ),
        include=include,
        perf=PERF,
        ml=ML,
    )
