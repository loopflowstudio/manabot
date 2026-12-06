"""Held-out deals shared by the continuous deck schedule screens."""

from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from functools import cache
from itertools import combinations
import json
import os
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Aligned,
    Benchmark,
    CheckpointSlot,
    Code,
    Environment,
    Match,
    Seating,
)
from etude.eval.result import Emit
from etude.jobs import EvalJob, ExperimentState, TrainingRunSummary
from etude.report import Curve, Matches, Report, Score
from etude.spec import Input

from manabot.data import load_manifest
from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal as TrophyDeal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes.tla_trophy_pools import (
    POOLS,
    ROOT,
    corpus_input as tla_corpus_input,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.panels import self_play_report
import managym

type Population = Literal["FDN", "VOW", "FRA", "TLA"]
POPULATIONS: tuple[Population, ...] = ("FDN", "VOW", "FRA", "TLA")
CORPORA: dict[Population, str] = {
    "FDN": "experiments/data/mtg540/pools-v1/corpus.json",
    "VOW": "experiments/data/vow/pools-v1/corpus.json",
    "FRA": "experiments/data/fra/pools-v1/corpus.json",
    "TLA": POOLS,
}
DEAL_SEEDS: dict[Population, int] = {
    "FDN": 54000,
    "VOW": 58200,
    "FRA": 71600,
    "TLA": 40900,
}
SEEDS = (40901, 40902)
CHECKPOINT_EVERY = 100
BASE_DEALS = range(32)
EXTRA_DEALS = range(32, 160)


@cache
def corpus_input(population: Population) -> Input:
    if population == "TLA":
        return tla_corpus_input()
    path = CORPORA[population]
    entry = load_manifest().files[path]
    return Input(
        name=f"{population.lower()}_pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / path).as_uri(),
    )


def corpus_path(population: Population) -> Path:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    if directory:
        return Path(directory) / corpus_input(population).name
    return ROOT / CORPORA[population]


class Deal(TrophyDeal):
    population: Population


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    deal = Deal.model_validate(match.config)
    return held_out_pairing(
        deal,
        corpus_path(deal.population),
        corpus_input(deal.population).sha256,
        arena=f"deck-schedule-{deal.population.lower()}",
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)


def _job(
    name: str,
    population: Population,
    source: Input,
    environment: Environment,
    checkpoint: CheckpointRecord,
    deals: range,
    opponent: Code | Aligned,
    games: int,
) -> EvalJob:
    return EvalJob(
        play_batch=play_batch,
        checkpoints=(checkpoint,),
        tournament=Benchmark(
            name=name,
            environment=environment,
            seatings=tuple(
                Seating(
                    name=f"{name} deal {i + 1}",
                    players=(CheckpointSlot(), opponent),
                    config=Deal(
                        population=population,
                        first=i * 2,
                        second=i * 2 + 1,
                        seed=DEAL_SEEDS[population] + i,
                    ),
                    games=games,
                    tags=(f"{population.lower()}-native-v4",)
                    if isinstance(opponent, Code)
                    else (),
                )
                for i in deals
            ),
            rollups=CARD_ROLLUPS,
        ),
        inputs=(source,),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=2.5 if deals == EXTRA_DEALS else 1.5,
        max_usd=Decimal("1.30"),
        max_attempts=1,
    )


def _target(run: TrainingRunSummary, default: int) -> int:
    record = run.stored.file if run.stored is not None else None
    if record is not None and record.config_json is not None:
        return int(json.loads(record.config_json)["updates"])
    return default


def held_out_jobs(
    state: ExperimentState,
    *,
    populations: Sequence[Population],
    arms: Sequence[str],
    default_updates: int,
    ladder: Sequence[int],
) -> list[EvalJob]:
    """Score the held-out ladder and paired endpoints, including cross-seed controls."""
    runs = [run for run in state.runs if run.launch in arms and run.seed in SEEDS]
    targets = {
        run.line: _target(run, default_updates) for run in runs if run.continues is None
    }
    checkpoints: list[tuple[str, CheckpointRecord]] = []
    endpoints: dict[tuple[int, str, int], tuple[str, CheckpointRecord]] = {}
    for run in runs:
        limit = targets.get(run.line, default_updates)
        for checkpoint in run.checkpoints:
            update = checkpoint.at.get("updates", 0)
            if update == limit or (update < limit and update in ladder):
                checkpoints.append((run.job, checkpoint))
            if update == limit and run.seed is not None:
                endpoints[limit, run.launch, run.seed] = (run.job, checkpoint)
    if not checkpoints:
        return []

    # Etude splits games among the held job's lines, including running lines
    # without a checkpoint yet. Budget one per line so every selected seed
    # sees the same deal, even if only one checkpoint has arrived.
    line_count = Counter(line.job for line in state.lines if line.role == "policy")
    files = source_bundle_sha256([*scoring_sources(), Path(__file__).resolve()])
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    card_digest = managym.world_identity()["card_digest"]
    jobs: list[EvalJob] = []
    for population in populations:
        prefix = population.lower()
        source = corpus_input(population)
        environment = Environment(
            name=f"deck-schedule-{prefix}",
            files=files,
            config={
                "population": population,
                "pools": source.sha256,
                "heuristic_version": HEURISTIC_VERSION,
                "card_digest": card_digest,
            },
        )
        for job, checkpoint in checkpoints:
            update = int(checkpoint.at["updates"])
            jobs.append(
                _job(
                    f"{prefix}-native-v4-32-{checkpoint.run}-u{update}",
                    population,
                    source,
                    environment,
                    checkpoint,
                    BASE_DEALS,
                    heuristic,
                    line_count[job],
                )
            )
        for (limit, arm, seed), (job, checkpoint) in endpoints.items():
            jobs.append(
                _job(
                    f"{prefix}-native-v4-extra-128-{arm}-{seed}-u{limit}",
                    population,
                    source,
                    environment,
                    checkpoint,
                    EXTRA_DEALS,
                    heuristic,
                    line_count[job],
                )
            )

        for limit in sorted({key[0] for key in endpoints}):
            pairs = [
                ((left, seed), (right, seed))
                for left, right in combinations(arms, 2)
                for seed in SEEDS
            ] + [((arm, SEEDS[0]), (arm, SEEDS[1])) for arm in arms]
            for (left, seed), (right, other_seed) in pairs:
                anchor = endpoints.get((limit, left, seed))
                rival = endpoints.get((limit, right, other_seed))
                if anchor is None or rival is None:
                    continue
                job, checkpoint = anchor
                jobs.append(
                    _job(
                        f"{prefix}-h2h-{left}-{seed}-vs-{right}-{other_seed}-u{limit}",
                        population,
                        source,
                        environment,
                        checkpoint,
                        BASE_DEALS,
                        Aligned(
                            clock="updates",
                            job=rival[0],
                            seed=other_seed,
                            role="policy",
                        ),
                        line_count[job],
                    )
                )
    return jobs


def screen_report(populations: Sequence[Population]) -> Report:
    return self_play_report(other_metrics=True).model_copy(
        update={
            # Without a score the card rollups make a behaviour count the default.
            "score": Score(table="plays", value="score", reference=0.5, range=(0, 1)),
            "evals": tuple(
                Curve(
                    title=f"{population} held-out score against native-v4",
                    matches=Matches(tag=f"{population.lower()}-native-v4"),
                )
                for population in populations
            ),
        }
    )
