"""E3: matched 2×2 expansion of Limited sets and color-pair guilds.

The training rosters use only the train split. Held-out deals are shared across
arms and seeds, with each deal played in both deck and player orientations.
"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import combinations
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.eval.query import statsdb
from etude.eval.records import (
    Aligned,
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Environment,
    Seating,
    TournamentRun,
    assemble,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.report import Report
from etude.run import RunListing
from etude.storage import storage_from_uri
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
from manabot.eval.deal_scores import done_deal_scores, stratified_mean_interval
from manabot.eval.results import RateInterval
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.files import atomic_json
from manabot.infra.provenance import source_bundle_sha256
from manabot.pools import Pool
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck, read_pools
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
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


def _job(
    name: str,
    population: Population,
    environment: Environment,
    checkpoint: CheckpointRecord,
    deals: range,
    opponent: Code | Aligned,
    games: int,
    precision: EvalPrecision,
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
                        precision=precision,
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
        inputs=(corpus_input(population),),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        workers=1,
        max_hours=2.0,
        max_usd=Decimal("0.15") if deals == EXTRA_DEALS else Decimal("0.06"),
        max_attempts=1,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    checkpoints: dict[
        tuple[str, int, int], tuple[TrainingRunSummary, CheckpointRecord]
    ] = {}
    for run in state.runs:
        if run.launch not in ARMS or run.seed not in SEEDS:
            continue
        for checkpoint in run.checkpoints:
            update = int(checkpoint.at.get("updates", 0))
            if update in (1, *range(CHECKPOINT_EVERY, UPDATES + 1, CHECKPOINT_EVERY)):
                checkpoints[run.launch, run.seed, update] = run, checkpoint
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
        for (arm, seed, update), (run, checkpoint) in checkpoints.items():
            smoke = update == 1
            jobs.append(
                _job(
                    f"{prefix}-native-v4-{'smoke' if smoke else '32'}-{checkpoint.run}-u{update}",
                    population,
                    environment,
                    checkpoint,
                    range(1) if smoke else BASE_DEALS,
                    heuristic,
                    line_count[run.job],
                    "float32" if smoke else "bf16",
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
                        line_count[run.job],
                        "bf16",
                    )
                )

        for (left, seed), (right, other_seed) in pairs:
            anchor = checkpoints.get((left, seed, UPDATES))
            rival = checkpoints.get((right, other_seed, UPDATES))
            if anchor is None or rival is None:
                continue
            run, checkpoint = anchor
            jobs.append(
                _job(
                    f"{prefix}-h2h-{left}-{seed}-vs-{right}-{other_seed}-u{UPDATES}",
                    population,
                    environment,
                    checkpoint,
                    BASE_DEALS,
                    Aligned(
                        clock="updates",
                        job=rival[0].job,
                        seed=other_seed,
                        role="policy",
                    ),
                    line_count[run.job],
                    "bf16",
                )
            )
    return jobs


def report() -> Report:
    return screen_report(POPULATIONS).model_copy(update={"baseline": "flat-all"})


@dataclass(frozen=True, order=True)
class Policy:
    arm: str
    seed: int
    update: int

    @classmethod
    def at_checkpoint(cls, player: CheckpointPlayer) -> "Policy":
        checkpoint = player.checkpoint
        policy = checkpoint.policy
        update = checkpoint.at.get("updates")
        if (
            policy is None
            or policy.experiment != EXPERIMENT
            or policy.job not in ARMS
            or policy.seed not in SEEDS
            or (policy.role or "policy") != "policy"
            or update not in (1, 200, 400, UPDATES)
        ):
            raise ValueError(f"not an E3 policy at a scored update: {checkpoint.key}")
        return cls(policy.job, policy.seed, int(update))

    def __str__(self) -> str:
        return f"{self.arm} @{self.seed}"


@dataclass(frozen=True)
class Comparison:
    population: Population
    candidate: Policy
    opponent: Policy | None  # None is the native-v4 anchor.


@dataclass(frozen=True)
class DealScore:
    match: str
    delivered: bool
    score: float | None


type StudyScores = dict[Comparison, dict[int, DealScore]]


def read_scores(source: Path | str, runs: Sequence[str]) -> StudyScores:
    """Read only the named physical tournament folders or their enclosing launches."""
    storage = storage_from_uri(source)
    prefixes = tuple(dict.fromkeys(run.rstrip("/") + "/" for run in runs))
    listing = RunListing(
        storage,
        {
            key: version
            for prefix in prefixes
            for key, version in storage.versions(prefix).items()
        },
    )
    by_scope: dict[str, list[str]] = defaultdict(list)
    for prefix in prefixes:
        folders = [prefix]
        if prefix + "tournament.json" not in listing.objects:
            declaration = listing.declaration(prefix)
            if (
                declaration is None
                or declaration.experiment != EXPERIMENT
                or not declaration.members
            ):
                raise ValueError(f"no stored E3 tournament or launch at {prefix}")
            folders = [f"{prefix}{member}/" for member in declaration.members]
        for folder in folders:
            scope, _, _ = folder.rstrip("/").rpartition("/")
            by_scope[scope + "/" if scope else ""].append(folder)

    pins: dict[Policy, tuple[str, str | None]] = {}
    environments: dict[Population, str] = {}
    native_key: str | None = None
    results: StudyScores = {}
    for scope, selected in by_scope.items():
        schedule: dict[tuple[str, str], tuple[Comparison, int]] = {}
        folders = list(dict.fromkeys(selected))
        for folder in folders:
            member = folder.rstrip("/").rsplit("/", 1)[-1]
            held = TournamentRun.model_validate_json(
                storage.get(folder + "tournament.json")
            )
            environment = held.tournament.environment
            for call in assemble([held]).schedule():
                match = call.match
                deal = Deal.model_validate(match.config)
                index = deal.seed - DEAL_SEEDS[deal.population]
                candidate, opponent = match.players
                if not isinstance(candidate, CheckpointPlayer):
                    raise ValueError(f"{folder} has no seat-0 checkpoint")
                left = Policy.at_checkpoint(candidate)
                right = None
                if isinstance(opponent, CheckpointPlayer):
                    right = Policy.at_checkpoint(opponent)
                    if left.update != UPDATES or right.update != left.update:
                        raise ValueError(
                            f"{folder} does not pair u{UPDATES} checkpoints"
                        )
                elif (
                    not isinstance(opponent, Code)
                    or opponent.config.get("version") != "native-v4"
                ):
                    raise ValueError(
                        f"{folder} does not play native-v4 or an E3 checkpoint"
                    )
                else:
                    native_key = native_key or opponent.key
                    if opponent.key != native_key:
                        raise ValueError(f"{folder} changes the native-v4 opponent")
                if (
                    not 0 <= index < _target(left.update, right)
                    or (deal.first, deal.second) != (2 * index, 2 * index + 1)
                    or deal.precision != ("float32" if left.update == 1 else "bf16")
                    or environment.name != f"curriculum-2x2-{deal.population.lower()}"
                ):
                    raise ValueError(
                        f"{folder} has an unexpected held-out deal: {deal}"
                    )
                if (
                    environments.setdefault(deal.population, environment.identity)
                    != environment.identity
                ):
                    raise ValueError(
                        f"{folder} changes the scoring environment for {deal.population}"
                    )
                for policy, player in ((left, candidate), (right, opponent)):
                    if policy is not None and isinstance(player, CheckpointPlayer):
                        pin = (player.key, player.checkpoint.artifact.sha256)
                        if pins.setdefault(policy, pin) != pin:
                            raise ValueError(
                                f"{folder} changes the checkpoint for {policy} u{policy.update}"
                            )
                schedule[member, match.key] = (
                    Comparison(deal.population, left, right),
                    index,
                )

        # The same member name can recur under another physical launch. Never
        # let its blocks or match statuses enter this launch's stats snapshot.
        scoped = RunListing(
            storage_from_uri(storage.uri(scope)),
            {
                key.removeprefix(scope): listing.objects[key]
                for key in listing.keys_in(folders)
            },
        )
        with statsdb(EXPERIMENT, scoped) as db:
            delivered = done_deal_scores(db, tuple(schedule))
        for key, (comparison, index) in schedule.items():
            cell = results.setdefault(comparison, {})
            found = DealScore(key[1], key in delivered, delivered.get(key))
            if index in cell:
                prior = cell[index]
                if prior.match != found.match:
                    raise ValueError(
                        f"different matches for {comparison}, deal {index + 1}"
                    )
                if (
                    prior.score is not None
                    and found.score is not None
                    and prior.score != found.score
                ):
                    raise ValueError(
                        f"conflicting scored deliveries for {comparison}, deal {index + 1}"
                    )
                if prior.score is not None or (prior.delivered and found.score is None):
                    continue
            cell[index] = found
    return results


def _paired(
    cells: Sequence[Mapping[int, DealScore]], weights: Sequence[float]
) -> tuple[list[float], int]:
    shared = sorted(set.intersection(*(set(cell) for cell in cells)))
    blocks = []
    for index in shared:
        scores = [score for cell in cells if (score := cell[index].score) is not None]
        if len(scores) == len(cells):
            blocks.append(
                sum(w * score for w, score in zip(weights, scores, strict=True))
            )
    return blocks, len(shared)


CONTRASTS = {
    "Set expansion": (-0.5, 0.5, -0.5, 0.5),
    "Guild expansion": (-0.5, -0.5, 0.5, 0.5),
    "Interaction": (1.0, -1.0, -1.0, 1.0),
}


def _score_text(interval: RateInterval | None, *, delta: bool = False) -> str:
    if interval is None:
        return "—"
    if delta:
        return f"{interval.mean * 100:+.2f} pp [{interval.lower * 100:+.2f}, {interval.upper * 100:+.2f}]"
    return f"{interval.mean:.2%} [{interval.lower:.2%}, {interval.upper:.2%}]"


def _target(update: int, opponent: Policy | None) -> int:
    if update == 1:
        return 1
    return (
        EXTRA_DEALS.stop if update == UPDATES and opponent is None else len(BASE_DEALS)
    )


def render_readout(scores: StudyScores) -> str:
    """Summarize delivered scores and pair native-v4 deals before bootstrapping."""
    lines = [
        "## E3 held-out strength",
        "",
        "Scores use four replay-verified legs per deal. Intervals measure deal noise only.",
        "u1 is a software fixture. u200, u400 and head-to-heads are preliminary.",
        "",
        "| Update | Format | Candidate | Opponent | Score (95% CI) | Complete / delivered / scheduled / target |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    if not scores:
        return "\n".join(
            lines[:5] + ["", "No scheduled E3 deals in the selected tournaments."]
        )

    def emit(
        update: int,
        group: str,
        label: str,
        opponent: str,
        cells: Sequence[dict[int, DealScore]],
        target: int,
    ) -> None:
        strata = [
            [v.score for _, v in sorted(cell.items()) if v.score is not None]
            for cell in cells
        ]
        rate = _score_text(stratified_mean_interval(strata))
        counts = (
            sum(map(len, strata)),
            sum(v.delivered for cell in cells for v in cell.values()),
            sum(map(len, cells)),
            target * len(cells),
        )
        lines.append(
            f"| u{update} | {group} | {label} | {opponent} | {rate} | {' / '.join(map(str, counts))} |"
        )

    pooled: set[tuple[int, str, str, bool]] = set()
    updates = sorted({comparison.candidate.update for comparison in scores})
    for comparison in sorted(
        scores,
        key=lambda c: (c.candidate.update, c.population, c.candidate, str(c.opponent)),
    ):
        left, right = comparison.candidate, comparison.opponent
        emit(
            left.update,
            comparison.population,
            str(left),
            str(right or "native-v4"),
            [scores[comparison]],
            _target(left.update, right),
        )
        if left.update != 1:
            pooled.add(
                (
                    left.update,
                    left.arm,
                    right.arm if right else "native-v4",
                    bool(right and right.seed != left.seed),
                )
            )

    for update, left_arm, right_arm, cross_seed in sorted(pooled):
        candidate_seeds = SEEDS[:1] if cross_seed else SEEDS
        opponents = [
            None
            if right_arm == "native-v4"
            else Policy(right_arm, SEEDS[1] if cross_seed else seed, update)
            for seed in candidate_seeds
        ]
        by_set = {
            pop: [
                scores.get(
                    Comparison(pop, Policy(left_arm, seed, update), opponent), {}
                )
                for seed, opponent in zip(candidate_seeds, opponents, strict=True)
            ]
            for pop in POPULATIONS
        }
        left_label = f"{left_arm} @{SEEDS[0]}" if cross_seed else left_arm
        right_label = f"{right_arm} @{SEEDS[1]}" if cross_seed else right_arm
        target = _target(update, opponents[0])
        if not cross_seed:
            for pop, cells in by_set.items():
                emit(update, pop, left_label, right_label, cells, target)
        emit(
            update,
            "Four-set",
            left_label,
            right_label,
            [cell for cells in by_set.values() for cell in cells],
            target,
        )

    if updates == [1]:
        lines.extend(["", "No factorial estimates from the one-arm CPU fixture."])
        return "\n".join(lines)

    lines.extend(
        [
            "",
            "### Paired native-v4 effects",
            "",
            "Four-set estimates weight each format and training seed equally.",
            "Compare the effects with the paired seed gaps below and the same-arm head-to-heads above.",
            "An effect inside that spread does not establish a curriculum gain, even if its deal interval excludes zero.",
            "",
            "| Update | Contrast | Difference (95% CI) | Paired / jointly scheduled / target |",
            "| --- | --- | --- | --- |",
        ]
    )

    def cell(
        population: Population, arm: str, seed: int, update: int
    ) -> dict[int, DealScore]:
        return scores.get(Comparison(population, Policy(arm, seed, update), None), {})

    def emit_paired(
        update: int, label: str, pairs: Sequence[tuple[list[float], int]]
    ) -> None:
        strata, scheduled = zip(*pairs, strict=True)
        rate = _score_text(stratified_mean_interval(strata), delta=True)
        lines.append(
            f"| u{update} | {label} | {rate} | {sum(map(len, strata))} / {sum(scheduled)} / {_target(update, None) * len(strata)} |"
        )

    for update in updates:
        if update == 1:
            continue
        for label, weights in CONTRASTS.items():
            emit_paired(
                update,
                label,
                [
                    _paired([cell(pop, arm, seed, update) for arm in ARMS], weights)
                    for pop in POPULATIONS
                    for seed in SEEDS
                ],
            )
        for arm in ARMS:
            emit_paired(
                update,
                f"{arm} seed gap ({SEEDS[1]} − {SEEDS[0]})",
                [
                    _paired([cell(pop, arm, seed, update) for seed in SEEDS], (-1, 1))
                    for pop in POPULATIONS
                ],
            )
    return "\n".join(lines)


def verify_smoke_evaluation(track_dir: Path) -> None:
    """Reopen one local u1 checkpoint and replay-check a deal per set in-process."""
    from etude.eval.result import Result
    from etude.eval.tournament import evaluating
    from etude.experiment import observe

    experiment = EXPERIMENT
    state = observe(track_dir, experiment)
    jobs = [job for job in eval_jobs(state) if job.checkpoints[0].at["updates"] == 1]
    if len(jobs) != len(POPULATIONS):
        raise ValueError("use a temporary track with exactly one E3 smoke checkpoint")
    for job in jobs:
        with evaluating(
            job.tournament,
            experiment=experiment,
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
    print(render_readout(read_scores(args.source, args.runs)))
