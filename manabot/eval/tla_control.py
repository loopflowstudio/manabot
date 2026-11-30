"""Held-out deals and checkpoint comparisons for standing TLA trophy trials.

Heuristic panels use Etude's checkpoint slot across seeds. Head-to-head
panels seat exact checkpoint pairs, so each deal is played once per pair.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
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
    checkpoint_player,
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
from manabot.recipes.tla_trophy import (
    RECIPE_VERSION,
    ROOT,
    Preset,
    corpus_input,
    deck,
    playable,
)
from manabot.recipes.tla_trophy_cohort import ControlCheckpoint, ControlRun, cohort
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import EvalPrecision
from manabot.training.report import head_to_head

if TYPE_CHECKING:
    from etude.jobs import EvalJob, TrainingRunSummary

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
    after = min(bisect_left(times, target), len(times) - 1)
    before = max(0, after - 1)
    return min((before, after), key=lambda i: (abs(times[i] - target), i))


def comparable_time(first: float, second: float) -> bool:
    return abs(first - second) <= TIME_TOLERANCE * max(first, second)


@dataclass(frozen=True)
class TimePair:
    candidate: CheckpointRecord
    control: ControlCheckpoint
    endpoint: bool = False


def time_comparisons(
    candidate: Sequence[CheckpointRecord], control: ControlRun, *, ended: bool
) -> list[TimePair]:
    """Pair over the observed overlap and include the nearest shorter endpoint.

    Once a running candidate passes a control time, its ordinary pairing is
    stable. At a terminal candidate's shorter endpoint, the nearest control
    may sit just past it. Both readings still use the same tolerance.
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
    if not timed or not control.checkpoints:
        return []
    times = [record.at["training_seconds"] for record in timed]
    final_control = control.checkpoints[-1]
    pairs: dict[tuple[str, int], TimePair] = {}
    for pin in control.checkpoints:
        if pin.training_seconds > times[-1]:
            break
        index = nearest_index(times, pin.training_seconds)
        if comparable_time(times[index], pin.training_seconds):
            checkpoint = timed[index]
            pairs[checkpoint.key, pin.updates] = TimePair(
                checkpoint, pin, pin == final_control
            )

    if ended and times[-1] < final_control.training_seconds:
        control_times = [pin.training_seconds for pin in control.checkpoints]
        pin = control.checkpoints[nearest_index(control_times, times[-1])]
        if comparable_time(times[-1], pin.training_seconds):
            checkpoint = timed[-1]
            pairs[checkpoint.key, pin.updates] = TimePair(
                checkpoint, pin, endpoint=True
            )
    return list(pairs.values())


def equal_time_pairs(
    candidate: Sequence[CheckpointRecord], control: ControlRun, *, ended: bool
) -> list[tuple[CheckpointRecord, ControlCheckpoint]]:
    return [
        (pair.candidate, pair.control)
        for pair in time_comparisons(candidate, control, ended=ended)
    ]


def family_tag(version: str, name: str, family: Family) -> str:
    return f"{version}-{name}-{family}"


def deal_names(tag: str, count: int) -> tuple[str, ...]:
    return tuple(f"{tag}-deal-{index + 1}" for index in range(count))


def paired_seatings(
    candidate: CheckpointRecord,
    opponent: CheckpointPlayer,
    *,
    count: int,
    tag: str,
) -> tuple[Seating[Deal], ...]:
    players = (checkpoint_player(candidate.ref), opponent)
    return tuple(
        Seating(
            name=name,
            players=players,
            config=held_out_deal(index),
            games=1,
            tags=(tag,),
            seeds="every",
        )
        for index, name in enumerate(deal_names(tag, count))
    )


def control_evaluations(
    runs: Sequence[TrainingRunSummary],
    *,
    name: str,
    preset: Preset,
    version: str = RECIPE_VERSION,
) -> list[EvalJob]:
    from etude.jobs import EvalJob

    selected = cohort(version)
    controls = selected.controls(preset)
    checkpoints = tuple(checkpoint for run in runs for checkpoint in run.checkpoints)
    if not checkpoints:
        return []

    pools = corpus_input()
    environment = Environment(
        name="tla-trophy-standing",
        files=digest_files(
            (
                Path(__file__),
                ROOT / "manabot/eval/pairing.py",
                ROOT / "manabot/eval/batch_play.py",
            )
        ),
        config={"pools": pools.sha256, "heuristic_version": HEURISTIC_VERSION},
    )
    setup = machine_setup(" --extra artifacts --extra evaluation")

    def benchmark(label: str, seatings: Sequence[Seating[Deal]]) -> Benchmark:
        return Benchmark(
            name=label,
            environment=environment,
            seatings=tuple(seatings),
            rollups=CARD_ROLLUPS,
        )

    def job(
        tournament: Benchmark,
        held: Sequence[CheckpointRecord] = (),
        *,
        hours: float,
        usd: Decimal,
    ) -> EvalJob:
        return EvalJob(
            play_batch=play_batch,
            checkpoints=held,
            tournament=tournament,
            inputs=(pools,),
            setup=setup,
            extras=("artifacts", "evaluation"),
            max_hours=hours,
            max_usd=usd,
            max_attempts=1,
        )

    def paired_benchmark(
        candidate: CheckpointRecord, opponent: CheckpointPlayer, tag: str, count: int
    ) -> Benchmark:
        update = int(candidate.at["updates"])
        opponent_label = opponent.name.replace("/", "-")
        label = f"{tag}-{candidate.run}-u{update}-vs-{opponent_label}"
        return benchmark(
            label, paired_seatings(candidate, opponent, count=count, tag=tag)
        )

    heuristic_tag = family_tag(version, name, "heuristic")
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    games = len({run.seed for run in runs})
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
    jobs = [
        job(
            benchmark(heuristic_tag, heuristic_seatings[:DEALS]),
            checkpoints,
            hours=1,
            usd=Decimal("1.30"),
        )
    ]
    endpoints = tuple(c for c in checkpoints if c.at.get("updates") == preset.updates)
    if endpoints:
        jobs.append(
            job(
                benchmark(f"{heuristic_tag}-endpoint", heuristic_seatings[DEALS:]),
                endpoints,
                hours=1,
                usd=Decimal("1.30"),
            )
        )

    update_tag = family_tag(version, name, "equal-updates")
    time_tag = family_tag(version, name, "equal-time")
    anchor_tag = family_tag(version, name, "anchors")
    by_family: dict[str, list[Benchmark]] = defaultdict(list)
    stride = 2 * preset.checkpoint_every
    for control in controls:
        for pin in control.checkpoints:
            update = pin.updates
            if update % stride and update != preset.updates:
                continue
            opponent = control.player(update)
            for checkpoint in checkpoints:
                if checkpoint.at.get("updates") == update:
                    by_family[update_tag].append(
                        paired_benchmark(
                            checkpoint,
                            opponent,
                            update_tag,
                            ENDPOINT_DEALS if update == preset.updates else DEALS,
                        )
                    )

    by_seed = {run.seed: run for run in controls}
    by_line: dict[str, list[TrainingRunSummary]] = defaultdict(list)
    for run in runs:
        by_line[run.line].append(run)
    for lineage in by_line.values():
        control = by_seed.get(lineage[0].seed, controls[0])
        saved = [checkpoint for run in lineage for checkpoint in run.checkpoints]
        for pair in time_comparisons(
            saved, control, ended=all(run.ended for run in lineage)
        ):
            by_family[time_tag].append(
                paired_benchmark(
                    pair.candidate,
                    control.player(pair.control.updates),
                    time_tag,
                    ENDPOINT_DEALS if pair.endpoint else DEALS,
                )
            )
    for checkpoint in endpoints:
        for anchor in selected.anchors:
            by_family[anchor_tag].append(
                paired_benchmark(checkpoint, anchor, anchor_tag, DEALS)
            )

    # Etude adds caps when grouping jobs. Allocate the family's $3.90 in
    # whole cents by deal count, using cumulative shares to keep the exact cap.
    for tournaments in by_family.values():
        total = sum(len(tournament.seatings) for tournament in tournaments)
        deals = cents = 0
        for tournament in tournaments:
            count = len(tournament.seatings)
            deals += count
            through = 390 * deals // total
            jobs.append(
                job(
                    tournament,
                    hours=3 * count / total,
                    usd=Decimal(through - cents) / 100,
                )
            )
            cents = through
    return jobs


def control_report(
    name: str, preset: Preset, *, version: str = RECIPE_VERSION
) -> Report:
    from manabot.training.panels import ML, PERF

    selected = cohort(version)
    controls = selected.controls(preset)
    control_jobs: dict[str, set[str]] = defaultdict(set)
    for run in controls:
        control_jobs[run.experiment].add(run.run.split("@", 1)[0])

    included = (
        tuple(
            item
            for item in selected.heuristic_tournaments
            if item.experiment in control_jobs
        )
        if selected.heuristic_version == HEURISTIC_VERSION
        else ()
    )
    tournaments = {item.experiment: item.tournaments for item in included}
    heuristic = (
        Matches(tag=family_tag(version, name, "heuristic")),
        *(
            Matches(tournament=tournament)
            for item in included
            for tournament in item.tournaments
        ),
    )
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title="Score against the heuristic", matches=heuristic),
            head_to_head(
                "Score at equal updates",
                deal_names(family_tag(version, name, "equal-updates"), ENDPOINT_DEALS),
            ),
            head_to_head(
                "Score at equal active training time",
                deal_names(family_tag(version, name, "equal-time"), ENDPOINT_DEALS),
            ),
            Curve(
                title="Score against the anchors",
                matches=Matches(tag=family_tag(version, name, "anchors")),
            ),
        ),
        include=tuple(
            Include(
                experiment=experiment,
                jobs=tuple(sorted(jobs)),
                tournaments=tournaments.get(experiment, ()),
            )
            for experiment, jobs in control_jobs.items()
        ),
        perf=PERF,
        ml=ML,
    )
