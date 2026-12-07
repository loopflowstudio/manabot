"""E3: matched 2×2 expansion of Limited sets and color-pair guilds.

The training rosters use only the train split. Held-out deals are shared across
arms and seeds, with each deal played in both deck and player orientations.
"""

import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from itertools import combinations
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Aligned,
    Benchmark,
    CheckpointSlot,
    Code,
    Environment,
    Seating,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report
from etude.train.tracking import track
import numpy as np

from experiments import deck_schedule_eval
from experiments.deck_schedule_eval import (
    BASE_DEALS,
    DEAL_SEEDS,
    EXTRA_DEALS,
    POPULATIONS,
    SEEDS,
    Deal,
    Population,
    corpus_input,
    corpus_path,
    play_batch,
    screen_report,
)
from manabot.backends.torch.runtime import admit_execution
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_stats import deck_stats, summarize
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.study_scores import Study, read_scores, render_readout
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.files import atomic_json
from manabot.infra.provenance import source_bundle_sha256
from manabot.pools import Pool
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck, read_pools
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.decks import UniformDecks
from manabot.training.guild_curriculum import (
    ARMS,
    Arm,
    GuildCurriculum,
    build_2x2_curriculum,
)
from manabot.training.loops.self_play import CLOCKS, self_play
import managym

UPDATES = 600
CHECKPOINT_EVERY = 200
SCORED_UPDATES = (1, *range(CHECKPOINT_EVERY, UPDATES + 1, CHECKPOINT_EVERY))
EXPERIMENT = "curriculum_2x2"


class Config(tla_trophy.Config):
    arm: Arm
    updates: int = UPDATES
    checkpoint_every: int = CHECKPOINT_EVERY
    workers: int = 1
    threads: int = 1


def _training_pools() -> dict[str, tuple[Pool, ...]]:
    pools = {}
    for population in POPULATIONS:
        path = corpus_path(population)
        try:
            pools[population] = read_pools(
                path, corpus_input(population).sha256, "train"
            )
        except FileNotFoundError as error:
            raise ValueError(f"missing {population} training corpus: {path}") from error
    return pools


def _profiles(pools: Mapping[str, tuple[Pool, ...]]) -> dict[str, np.ndarray]:
    profiles = {}
    for population, rows in pools.items():
        cards = format_cards(managym.format.Limited.of_boosters([population.lower()]))
        names = set(cards.names)
        counts = np.empty((len(rows), len(names)), dtype=np.float32)
        for i, pool in enumerate(rows):
            if missing := pool.human_build.keys() - names:
                raise ValueError(
                    f"{population} pool {pool.id} has cards outside the profile: {sorted(missing)}"
                )
            counts[i] = cards.counts(pool.human_build)
        profiles[population] = summarize(deck_stats(cards), counts)
    return profiles


def _roster(
    curriculum: GuildCurriculum, pools: Mapping[str, tuple[Pool, ...]]
) -> UniformDecks:
    populations = {
        name: tuple(deck(pool) for pool in rows) for name, rows in pools.items()
    }
    return UniformDecks(
        decks=tuple(
            populations[group.population][i]
            for group in curriculum.groups
            for i in group.members
        ),
        entry_ids=tuple(
            f"{group.name}:{pools[group.population][i].id}"
            for group in curriculum.groups
            for i in group.members
        ),
        group_sizes=tuple(len(group.members) for group in curriculum.groups),
        sampling="uniform-independent-v1",
        decklists="closed",
    )


def _write_audit(path: Path, curriculum: GuildCurriculum) -> None:
    atomic_json(
        path,
        {
            "guild_order": curriculum.guild_order,
            "cell_counts": curriculum.cell_counts,
            "group_sizes": {
                group.name: len(group.members) for group in curriculum.groups
            },
            "schedule": curriculum.schedule.model_dump(mode="json"),
        },
    )


def verify_all_arms_admission(directory: Path = Path("out/curriculum_2x2")) -> None:
    """Admit the full native rosters and write one audit per arm."""
    pools = _training_pools()
    profiles = _profiles(pools)
    for arm in ARMS:
        curriculum = build_2x2_curriculum(arm, profiles, UPDATES)
        roster = _roster(curriculum, pools)
        roster.check()
        path = directory / arm / "curriculum-audit.json"
        _write_audit(path, curriculum)
        print(f"{arm}: admitted {len(roster.decks):,} decks, {path}")


def train(config: Config) -> None:
    pools = _training_pools()
    curriculum = build_2x2_curriculum(config.arm, _profiles(pools), config.updates)
    settings = tla_trophy.settings(
        config,
        deck_source=_roster(curriculum, pools),
        deck_schedule=curriculum.schedule,
    )
    admit_execution(settings.device)
    with track(clocks=CLOCKS, config=config) as run:
        _write_audit(run.out / "curriculum-audit.json", curriculum)
        self_play(settings, run, updates=config.updates)


def training_jobs(
    revision: str | None = None,
    hours: float = 20.0,
    usd_per_run: float = 2.0,
) -> list[TrainingJob[Config]]:
    preset = replace(
        MEDIUM,
        updates=UPDATES,
        checkpoint_every=CHECKPOINT_EVERY,
        max_hours=hours,
        max_usd=Decimal(str(usd_per_run)),
        max_attempts=6,
    )
    return [
        tla_trophy.training_job(
            arm,
            preset=preset,
            train=train,
            config=Config(arm=arm),
            smoke=tla_trophy.smoke_config(Config, arm=arm),
            revision=revision,
            seeds=SEEDS,
            inputs=tuple(corpus_input(pop) for pop in POPULATIONS if pop != "TLA"),
        )
        for arm in ARMS
    ]


def _held_out_deal(population: Population, index: int, update: int) -> Deal:
    return Deal(
        population=population,
        first=2 * index,
        second=2 * index + 1,
        seed=DEAL_SEEDS[population] + index,
        precision="float32" if update == 1 else "bf16",
    )


def _job(
    name: str,
    population: Population,
    environment: Environment,
    checkpoint: CheckpointRecord,
    deals: range,
    opponent: Code | Aligned,
    games: int,
) -> EvalJob:
    update = int(checkpoint.at["updates"])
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
                    config=_held_out_deal(population, i, update),
                    games=games,
                    tags=(f"{population.lower()}-native-v4",)
                    if isinstance(opponent, Code)
                    else (),
                )
                for i in deals
            ),
            rollups=CARD_ROLLUPS,
        ),
        inputs=(corpus_input(population),),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        workers=1,
        max_hours=2.0,
        max_usd=Decimal("0.15") if deals == EXTRA_DEALS else Decimal("0.06"),
        max_attempts=1,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    checkpoints: dict[tuple[str, int, int], tuple[str, CheckpointRecord]] = {}
    for run in state.runs:
        if run.launch not in ARMS or run.seed not in SEEDS:
            continue
        for checkpoint in run.checkpoints:
            update = int(checkpoint.at.get("updates", 0))
            if update in SCORED_UPDATES:
                checkpoints[run.launch, run.seed, update] = run.job, checkpoint
    if not checkpoints:
        return []

    # With seeds="every", Etude divides games between the anchor job's lines.
    line_count = Counter(line.job for line in state.lines if line.role == "policy")
    files = source_bundle_sha256(
        [*scoring_sources(), Path(deck_schedule_eval.__file__).resolve()]
    )
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    card_digest = managym.world_identity()["card_digest"]
    pairs = [
        ((left, seed), (right, seed))
        for left, right in combinations(ARMS, 2)
        for seed in SEEDS
    ] + [((arm, SEEDS[0]), (arm, SEEDS[1])) for arm in ARMS]
    jobs: list[EvalJob] = []
    for population in POPULATIONS:
        prefix = population.lower()
        environment = Environment(
            name=f"curriculum-2x2-{prefix}",
            files=files,
            config={
                "population": population,
                "pools": corpus_input(population).sha256,
                "heuristic_version": HEURISTIC_VERSION,
                "card_digest": card_digest,
            },
        )
        for (arm, seed, update), (job, checkpoint) in checkpoints.items():
            smoke = update == 1
            jobs.append(
                _job(
                    f"{prefix}-native-v4-{'smoke' if smoke else '32'}-{checkpoint.run}-u{update}",
                    population,
                    environment,
                    checkpoint,
                    range(1) if smoke else BASE_DEALS,
                    heuristic,
                    line_count[job],
                )
            )
            if update == UPDATES:
                jobs.append(
                    _job(
                        f"{prefix}-native-v4-extra-128-{arm}-{seed}-u{update}",
                        population,
                        environment,
                        checkpoint,
                        EXTRA_DEALS,
                        heuristic,
                        line_count[job],
                    )
                )

        for (left, seed), (right, other_seed) in pairs:
            anchor = checkpoints.get((left, seed, UPDATES))
            rival = checkpoints.get((right, other_seed, UPDATES))
            if anchor is None or rival is None:
                continue
            job, checkpoint = anchor
            rival_job, _ = rival
            jobs.append(
                _job(
                    f"{prefix}-h2h-{left}-{seed}-vs-{right}-{other_seed}-u{UPDATES}",
                    population,
                    environment,
                    checkpoint,
                    BASE_DEALS,
                    Aligned(
                        clock="updates",
                        job=rival_job,
                        seed=other_seed,
                        role="policy",
                    ),
                    line_count[job],
                )
            )
    return jobs


def report() -> Report:
    return screen_report(POPULATIONS).model_copy(update={"baseline": "flat-all"})


def _locate_deal(config: Mapping[str, object], update: int) -> tuple[str, int]:
    deal = Deal.model_validate(config)
    index = deal.seed - DEAL_SEEDS[deal.population]
    if deal != _held_out_deal(deal.population, index, update):
        raise ValueError(f"unexpected deal for {deal.population} index {index}")
    return deal.population, index


STUDY = Study(
    label="E3",
    experiment=EXPERIMENT,
    environment_prefix="curriculum-2x2-",
    populations=POPULATIONS,
    arms=ARMS,
    seeds=SEEDS,
    updates=SCORED_UPDATES,
    endpoint=UPDATES,
    base_deals=len(BASE_DEALS),
    endpoint_deals=EXTRA_DEALS.stop,
    locate_deal=_locate_deal,
    contrasts={
        "Set expansion": (-0.5, 0.5, -0.5, 0.5),
        "Guild expansion": (-0.5, -0.5, 0.5, 0.5),
        "Interaction": (1.0, -1.0, -1.0, 1.0),
    },
    fixture_update=1,
    readout_note="u1 is a software fixture. u200, u400 and head-to-heads are preliminary.",
)


def verify_smoke_evaluation(track_dir: Path) -> None:
    """Reopen one local u1 checkpoint and replay-check a deal per set in-process."""
    from etude.eval.result import Result
    from etude.eval.tournament import evaluating
    from etude.experiment import observe

    state = observe(track_dir, EXPERIMENT)
    jobs = [job for job in eval_jobs(state) if job.checkpoints[0].at["updates"] == 1]
    if len(jobs) != len(POPULATIONS):
        raise ValueError("use a temporary track with exactly one E3 smoke checkpoint")
    for job in jobs:
        with evaluating(
            job.tournament,
            experiment=EXPERIMENT,
            checkpoints=job.recorded().checkpoints,
            directory=track_dir,
            lines=state.lines,
        ) as run:
            (match,) = run.matches
            outcomes: list[Result | Exception] = []
            play_batch((match,), lambda _, outcome: outcomes.append(outcome))
            (outcome,) = outcomes
            if isinstance(outcome, Exception):
                raise outcome
            plays = [row for row in outcome.tables["plays"] if row["seat"] == 0]
            if {row["game"] for row in plays if row["valid"]} != set(range(4)):
                failures = [row["failure"] for row in plays if not row["valid"]]
                raise ValueError(
                    f"{job.name}: smoke did not score all four replayed legs: {failures}"
                )
            run.store(match, outcome)
        print(f"{job.name}: 4 replay-verified games")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Read scored E3 deals without running games."
    )
    parser.add_argument(
        "--source", required=True, help="Etude track directory or bucket"
    )
    parser.add_argument(
        "runs", nargs="+", help="physical tournament or launch paths relative to source"
    )
    args = parser.parse_args()
    print(render_readout(STUDY, read_scores(STUDY, args.source, args.runs)))
