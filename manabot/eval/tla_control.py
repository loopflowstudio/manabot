"""Held-out deals and checkpoint comparisons for standing TLA trophy trials.

Each tournament shares a checkpoint slot across candidate seeds. At equal
time, each candidate checkpoint pairs with one pin from every control run.
The slot seats all candidates paired with the same pin, even at different updates.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
import json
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
    LARGE,
    MEDIUM,
    RECIPE_VERSION,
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
    from etude.jobs import EvalJob, ExperimentState, TrainingRunSummary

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


def nearest_index(times: Sequence[float], target: float) -> int:
    """Index of the closest sorted time, preferring the earlier one on a tie."""
    after = bisect_left(times, target)
    if after == 0:
        return after
    before = times[after - 1]
    if after == len(times) or target - before <= times[after] - target:
        return bisect_left(times, before)
    return after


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
    control_times = [
        [pin.training_seconds for pin in control.checkpoints] for control in controls
    ]
    control_end = fmean(times[-1] for times in control_times)
    comparisons: list[TimeComparison] = []
    for record in timed:
        seconds = record.at["training_seconds"]
        if seconds > control_end and comparisons:
            previous = comparisons[-1].candidate.at["training_seconds"]
            if abs(previous - control_end) <= seconds - control_end:
                break
        pins = tuple(
            control.checkpoints[nearest_index(times, seconds)]
            for control, times in zip(controls, control_times, strict=True)
        )
        if all(comparable_time(seconds, pin.training_seconds) for pin in pins):
            comparisons.append(TimeComparison(record, pins))
    if ended and comparisons:
        overlap = min(timed[-1].at["training_seconds"], control_end)
        endpoint = nearest_index(
            [pair.candidate.at["training_seconds"] for pair in comparisons], overlap
        )
        comparisons[endpoint] = replace(comparisons[endpoint], endpoint=True)
    return comparisons


def family_tag(version: str, preset: Preset, name: str, family: Family) -> str:
    return f"{version}-{preset.name}-{name}-{family}"


def deal_names(tag: str, count: int) -> tuple[str, ...]:
    return tuple(f"{tag}-deal-{index + 1}" for index in range(count))


def large_line(
    runs: Sequence[TrainingRunSummary], checkpoints: Sequence[CheckpointRecord]
) -> bool:
    if any(c.at.get("updates", 0) > MEDIUM.updates for c in checkpoints):
        return True
    for run in runs:
        record = run.stored.file if run.stored is not None else None
        if record and record.config_json:
            config = json.loads(record.config_json)
            updates = config.get("updates") if isinstance(config, dict) else None
            if isinstance(updates, int) and updates >= LARGE.updates:
                return True
    return False


def control_evaluations(
    state: ExperimentState,
    *,
    name: str,
    preset: Preset,
    version: str = RECIPE_VERSION,
    seeds: Sequence[int] | None = None,
) -> list[EvalJob]:
    """Seat the job's checkpoints against the cohort, optionally selecting seeds."""
    from etude.jobs import EvalJob

    selected = cohort(version)
    controls = selected.controls(preset)
    stride = 2 * preset.checkpoint_every
    by_line: dict[str, list[TrainingRunSummary]] = defaultdict(list)
    for run in state.runs:
        by_line[run.line].append(run)
    checkpoints: list[CheckpointRecord] = []
    timed: list[TimeComparison] = []
    for line, runs in by_line.items():
        first = next((run for run in runs if run.name == line), runs[0])
        if first.launch != name or (seeds is not None and first.seed not in seeds):
            continue
        saved = [checkpoint for run in runs for checkpoint in run.checkpoints]
        if seeds is None and preset.name == "large" and not large_line(runs, saved):
            continue
        within = [c for c in saved if c.at.get("updates", 0) <= preset.updates]
        ended = len(within) < len(saved) or all(run.ended for run in runs)
        checkpoints.extend(within)
        timed.extend(
            pair
            for pair in time_comparisons(within, controls, ended=ended)
            if pair.endpoint or pair.candidate.at["updates"] % stride == 0
        )
    if not checkpoints:
        return []

    # Etude divides each slot's games across every line in the held checkpoint's
    # job and role, including lines with no checkpoint in this tournament.
    lines = state.lines
    held_keys = {checkpoint.key for checkpoint in checkpoints}
    scopes = {
        (line.job, line.role)
        for line in lines
        if any(ref.key in held_keys for ref in line.checkpoints)
    }
    if len(scopes) != 1:
        raise ValueError(f"{name}: select candidate checkpoints from one job and role")
    (scope,) = scopes
    games = sum((line.job, line.role) == scope for line in lines)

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
        label: str,
        seatings: tuple[Seating[Deal], ...],
        held: Sequence[CheckpointRecord],
    ) -> EvalJob:
        extended = len(seatings) > DEALS or len(seatings) * len(held) > 4 * DEALS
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

    def comparison(
        opponent: CheckpointPlayer,
        tag: str,
        count: int,
        *,
        held: Sequence[CheckpointRecord],
        start: int = 0,
    ) -> EvalJob:
        label = opponent.name.replace("/", "-")
        if start:
            label = f"{label}-endpoint"
        return job(
            f"{tag}-{label}",
            tuple(
                Seating(
                    name=seat_name,
                    players=(CheckpointSlot(), opponent),
                    config=held_out_deal(index),
                    games=games,
                    tags=(tag,),
                    seeds="every",
                )
                for index, seat_name in enumerate(deal_names(tag, count)[start:], start)
            ),
            held,
        )

    heuristic_tag = family_tag(version, preset, name, "heuristic")
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    heuristic_seatings = tuple(
        Seating(
            name=f"Held-out pair {index + 1}",
            players=(CheckpointSlot(), heuristic),
            config=held_out_deal(index),
            games=games,
            tags=(heuristic_tag,),
            seeds="every",
        )
        for index in range(ENDPOINT_DEALS)
    )
    heuristic_checkpoints = [
        c
        for c in checkpoints
        if (updates := c.at.get("updates")) is not None
        and updates >= 0
        and updates % preset.checkpoint_every == 0
    ]
    jobs = []
    if heuristic_checkpoints:
        jobs.append(
            job(heuristic_tag, heuristic_seatings[:DEALS], heuristic_checkpoints)
        )
    endpoints = tuple(c for c in checkpoints if c.at.get("updates") == preset.updates)
    if endpoints:
        jobs.append(
            job(
                f"{heuristic_tag}-endpoint",
                heuristic_seatings[DEALS:],
                endpoints,
            )
        )

    time_tag = family_tag(version, preset, name, "equal-time")
    for index, control in enumerate(controls):
        # A pin's endpoint deals apply only to the checkpoints ending there.
        base: dict[int, list[CheckpointRecord]] = defaultdict(list)
        extra: dict[int, list[CheckpointRecord]] = defaultdict(list)
        for pair in timed:
            update = pair.pins[index].updates
            base[update].append(pair.candidate)
            if pair.endpoint:
                extra[update].append(pair.candidate)
        for update, held in base.items():
            opponent = control.player(update)
            jobs.append(comparison(opponent, time_tag, DEALS, held=held))
            if update in extra:
                jobs.append(
                    comparison(
                        opponent,
                        time_tag,
                        ENDPOINT_DEALS,
                        held=extra[update],
                        start=DEALS,
                    )
                )
    # Etude assigns shared matches to the first tournament that requests them.
    update_tag = family_tag(version, preset, name, "equal-updates")
    for control in controls:
        for pin in control.checkpoints:
            update = pin.updates
            if update % stride and update != preset.updates:
                continue
            held = tuple(c for c in checkpoints if c.at.get("updates") == update)
            if held:
                jobs.append(
                    comparison(
                        control.player(update),
                        update_tag,
                        ENDPOINT_DEALS if update == preset.updates else DEALS,
                        held=held,
                    )
                )

    if endpoints:
        anchor_tag = family_tag(version, preset, name, "anchors")
        jobs.extend(
            comparison(anchor, anchor_tag, DEALS, held=endpoints)
            for anchor in selected.anchors
        )
    return jobs


def control_report(
    name: str, preset: Preset, *, version: str = RECIPE_VERSION
) -> Report:
    from manabot.training.panels import ML, PERF
    from manabot.training.report import head_to_head

    selected = cohort(version)
    controls = selected.controls(preset)
    by_experiment: dict[str, list[ControlRun]] = defaultdict(list)
    for run in controls:
        by_experiment[run.experiment].append(run)

    include = tuple(
        Include(
            experiment=experiment,
            jobs=tuple(sorted({run.run.split("@", 1)[0] for run in runs})),
            tournaments=(
                tuple(
                    sorted({name for run in runs for name in run.heuristic_tournaments})
                )
                if selected.heuristic_version == HEURISTIC_VERSION
                else ()
            ),
        )
        for experiment, runs in by_experiment.items()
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
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title="Score against the heuristic", matches=heuristic),
            head_to_head(
                "Score at equal updates",
                deal_names(
                    family_tag(version, preset, name, "equal-updates"), ENDPOINT_DEALS
                ),
            ),
            head_to_head(
                "Score at equal active training time",
                deal_names(
                    family_tag(version, preset, name, "equal-time"), ENDPOINT_DEALS
                ),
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
