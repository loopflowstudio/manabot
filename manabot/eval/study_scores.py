"""Read stored curriculum deals by physical launch, then pool matched comparisons."""

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from etude.eval.query import statsdb
from etude.eval.records import CheckpointPlayer, Code, TournamentRun, assemble
from etude.run import RunListing, run_key
from etude.storage import storage_from_uri, with_versions

from manabot.eval.deal_scores import done_deal_scores, stratified_mean_interval
from manabot.eval.results import RateInterval
from manabot.infra.confidence import wilson_interval


@dataclass(frozen=True)
class Study:
    label: str
    experiment: str
    environment_prefix: str
    populations: Sequence[str]
    arms: Sequence[str]
    seeds: tuple[int, int]
    updates: Sequence[int]
    endpoint: int
    base_deals: int
    endpoint_deals: int
    locate_deal: Callable[[Mapping[str, object], int], tuple[str, int]]
    contrasts: Mapping[str, tuple[float, ...]]
    fixture_update: int | None = None
    readout_note: str = ""
    consolidation_from: int | None = None
    wilson: bool = False

    def target(self, update: int, *, native: bool) -> int:
        if update == self.fixture_update:
            return 1
        return (
            self.endpoint_deals
            if update == self.endpoint and native
            else self.base_deals
        )


@dataclass(frozen=True, order=True)
class Policy:
    arm: str
    seed: int
    update: int

    @classmethod
    def at_checkpoint(cls, player: CheckpointPlayer, study: Study) -> "Policy":
        checkpoint = player.checkpoint
        policy = checkpoint.policy
        update = checkpoint.at.get("updates")
        if (
            policy is None
            or policy.experiment != study.experiment
            or policy.job not in study.arms
            or policy.seed not in study.seeds
            or (policy.role or "policy") != "policy"
            or update not in study.updates
        ):
            raise ValueError(
                f"not a {study.label} policy at a scored update: {checkpoint.key}"
            )
        return cls(policy.job, policy.seed, int(update))

    def __str__(self) -> str:
        return f"{self.arm} @{self.seed}"


@dataclass(frozen=True)
class Comparison:
    population: str
    candidate: Policy
    opponent: Policy | None  # None is the native-v4 anchor.


@dataclass(frozen=True)
class DealScore:
    match: str
    delivered: bool
    score: float | None


type DealCell = dict[int, DealScore]
type StudyScores = dict[Comparison, DealCell]


def _selected_tournaments(
    study: Study, source: Path | str, runs: Sequence[str]
) -> Iterator[tuple[RunListing, list[str]]]:
    """Scope each listing to the selected members of one physical launch."""
    storage = storage_from_uri(source)
    prefixes = tuple(dict.fromkeys(run.rstrip("/") + "/" for run in runs))
    root = f"{study.experiment}/"
    versions = {
        key: version
        for prefix in prefixes or (root,)
        for key, version in storage.versions(prefix).items()
    }
    listing = RunListing(with_versions(storage, versions), versions)
    stored = {
        key.removesuffix("tournament.json")
        for key in listing.keys
        if key.endswith("/tournament.json")
    }
    selected = set() if runs else stored.copy()
    launches = prefixes or (
        key.removesuffix("run.json")
        for key in listing.keys
        if key.startswith(root + "evals-")
        and key.count("/") == 2
        and key.endswith("/run.json")
    )
    for prefix in launches:
        if prefix in stored:
            selected.add(prefix)
            continue
        declaration = listing.declaration(prefix)
        if (
            declaration is None
            or declaration.experiment != study.experiment
            or not declaration.members
        ):
            raise ValueError(
                f"no stored {study.label} tournament or launch at {prefix}"
            )
        selected.update(f"{prefix}{member}/" for member in declaration.members)

    held = selected & stored
    # A retry can supply a missing member. Its physical name includes the schedule digest.
    held_names = {PurePosixPath(folder).name for folder in held}
    for folder in sorted(selected - held):
        if PurePosixPath(folder).name not in held_names:
            raise FileNotFoundError(storage.uri(folder + "tournament.json"))

    # Retries may reuse member names. Keep their stats databases separate.
    by_scope: dict[str, list[str]] = defaultdict(list)
    for folder in sorted(held):
        parent, separator, _ = folder.rstrip("/").rpartition("/")
        by_scope[parent + separator].append(folder)
    for scope, folders in by_scope.items():
        versions = {
            key.removeprefix(scope): listing.objects[key]
            for key in listing.keys_in(folders)
        }
        scoped_storage = with_versions(storage_from_uri(storage.uri(scope)), versions)
        scoped = RunListing(scoped_storage, versions)
        yield scoped, [folder.removeprefix(scope).rstrip("/") for folder in folders]


def read_scores(
    study: Study, source: Path | str, runs: Sequence[str] = ()
) -> StudyScores:
    """Union selected physical tournaments, or discover them within the study store."""
    pins: dict[Policy, tuple[str, str | None]] = {}

    def pinned_policy(player: CheckpointPlayer) -> Policy:
        policy = Policy.at_checkpoint(player, study)
        pin = (player.key, player.checkpoint.artifact.sha256)
        if pins.setdefault(policy, pin) != pin:
            raise ValueError(
                f"{player.key} changes the checkpoint for {policy} u{policy.update}"
            )
        return policy

    environments: dict[str, str] = {}
    native_key: str | None = None
    results: StudyScores = {}
    for listing, members in _selected_tournaments(study, source, runs):
        schedule: dict[tuple[str, str], tuple[Comparison, int]] = {}
        for member in members:
            folder = listing.storage.uri(member)
            declaration = listing.declaration(f"{member}/")
            run = member if declaration is None else run_key(declaration)
            held = TournamentRun.model_validate_json(
                listing.storage.get(f"{member}/tournament.json")
            )
            environment = held.tournament.environment
            for call in assemble([held]).schedule():
                match = call.match
                candidate, opponent = match.players
                if not isinstance(candidate, CheckpointPlayer):
                    raise ValueError(f"{folder} has no seat-0 checkpoint")
                left = pinned_policy(candidate)
                right = None
                if isinstance(opponent, CheckpointPlayer):
                    right = pinned_policy(opponent)
                    if left.update != study.endpoint or right.update != left.update:
                        raise ValueError(
                            f"{folder} does not pair u{study.endpoint} checkpoints"
                        )
                elif (
                    not isinstance(opponent, Code)
                    or opponent.config.get("version") != "native-v4"
                ):
                    raise ValueError(
                        f"{folder} does not play native-v4 or a {study.label} checkpoint"
                    )
                else:
                    native_key = native_key or opponent.key
                    if opponent.key != native_key:
                        raise ValueError(f"{folder} changes the native-v4 opponent")
                try:
                    population, index = study.locate_deal(match.config, left.update)
                except ValueError as error:
                    raise ValueError(
                        f"{folder} has an unexpected held-out deal: {match.config}"
                    ) from error
                if (
                    population not in study.populations
                    or not 0 <= index < study.target(left.update, native=right is None)
                    or environment.name
                    != f"{study.environment_prefix}{population.lower()}"
                ):
                    raise ValueError(
                        f"{folder} has an unexpected held-out deal: {match.config}"
                    )
                if (
                    environments.setdefault(population, environment.identity)
                    != environment.identity
                ):
                    raise ValueError(
                        f"{folder} changes the scoring environment for {population}"
                    )
                schedule[run, match.key] = (
                    Comparison(population, left, right),
                    index,
                )

        with statsdb(study.experiment, listing) as db:
            delivered = done_deal_scores(db)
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
    # A contrast needs complete deals only in arms with a nonzero weight.
    terms = [
        (cell, weight) for cell, weight in zip(cells, weights, strict=True) if weight
    ]
    shared = sorted(set.intersection(*(set(cell) for cell, _ in terms)))
    blocks = []
    for index in shared:
        weighted = [
            weight * score
            for cell, weight in terms
            if (score := cell[index].score) is not None
        ]
        if len(weighted) == len(terms):
            blocks.append(sum(weighted))
    return blocks, len(shared)


def _score_text(interval: RateInterval | None, *, delta: bool = False) -> str:
    if interval is None:
        return "—"
    if delta:
        return f"{interval.mean * 100:+.2f} pp [{interval.lower * 100:+.2f}, {interval.upper * 100:+.2f}]"
    return f"{interval.mean:.2%} [{interval.lower:.2%}, {interval.upper:.2%}]"


def render_readout(study: Study, scores: StudyScores) -> str:
    """Summarize delivered scores and pair native-v4 deals before bootstrapping."""
    lines = [
        f"## {study.label} held-out strength",
        "",
        "Scores use four replay-verified legs per deal. Intervals measure deal noise only.",
    ]
    if study.readout_note:
        lines.append(study.readout_note)
    lines.append("")
    if not scores:
        return "\n".join(
            [
                *lines,
                "",
                f"No scheduled {study.label} deals in the selected tournaments.",
            ]
        )
    if study.wilson:
        scheduled = sum(map(len, scores.values()))
        delivered = sum(
            deal.delivered for cell in scores.values() for deal in cell.values()
        )
        complete = sum(
            deal.score is not None for cell in scores.values() for deal in cell.values()
        )
        lines.extend(
            [
                f"Complete / delivered / scheduled: {complete:,} / {delivered:,} / {scheduled:,} deals ({4 * complete:,} games in complete, replay-verified deals).",
                "The game-pooled Wilson interval treats individual legs as independent. Use the whole-deal intervals for inference.",
                "",
            ]
        )
    header = "| Update | Format | Candidate | Opponent | Score (95% CI) | Complete / delivered / scheduled / target |"
    rule = "| --- | --- | --- | --- | --- | --- |"
    if study.wilson:
        header += " Game-pooled Wilson (95% CI) |"
        rule += " --- |"
    lines.extend([header, rule])

    def emit(
        update: int,
        group: str,
        label: str,
        opponent: str,
        cells: Sequence[DealCell],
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
        row = f"| u{update} | {group} | {label} | {opponent} | {rate} | {' / '.join(map(str, counts))} |"
        if study.wilson:
            if counts[0]:
                lower, upper = wilson_interval(4 * sum(map(sum, strata)), 4 * counts[0])
                row += f" [{lower:.2%}, {upper:.2%}] |"
            else:
                row += " — |"
        lines.append(row)

    def base(cell: DealCell) -> DealCell:
        return {index: deal for index, deal in cell.items() if index < study.base_deals}

    pooled: dict[tuple[int, str, str, bool], dict[tuple[str, int], DealCell]] = (
        defaultdict(dict)
    )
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
            study.target(left.update, native=right is None),
        )
        if left.update != study.fixture_update:
            cross_seed = right is not None and right.seed != left.seed
            key = (
                left.update,
                left.arm,
                right.arm if right else "native-v4",
                cross_seed,
            )
            pooled[key][comparison.population, left.seed] = scores[comparison]

    for (update, left_arm, right_arm, cross_seed), cells in sorted(pooled.items()):
        seeds = study.seeds[:1] if cross_seed else study.seeds
        by_set = {
            pop: [cells.get((pop, seed), {}) for seed in seeds]
            for pop in study.populations
        }
        left_label = f"{left_arm} @{study.seeds[0]}" if cross_seed else left_arm
        right_label = f"{right_arm} @{study.seeds[1]}" if cross_seed else right_arm
        target = study.target(update, native=right_arm == "native-v4")
        all_cells = [cell for seed_cells in by_set.values() for cell in seed_cells]
        if not cross_seed:
            for pop, seed_cells in by_set.items():
                emit(update, pop, left_label, right_label, seed_cells, target)
        if (
            study.consolidation_from is not None
            and update == study.endpoint
            and right_arm == "native-v4"
        ):
            for group, group_cells in (*by_set.items(), ("Four-set", all_cells)):
                emit(
                    update,
                    f"{group} (base {study.base_deals})",
                    left_label,
                    right_label,
                    [base(cell) for cell in group_cells],
                    study.base_deals,
                )
            for seed in seeds:
                emit(
                    update,
                    "Four-set",
                    f"{left_label} @{seed}",
                    right_label,
                    [cells.get((pop, seed), {}) for pop in study.populations],
                    target,
                )
        emit(update, "Four-set", left_label, right_label, all_cells, target)

    lines.extend(_paired_effects(study, scores))
    return "\n".join(lines)


def _paired_effects(study: Study, scores: StudyScores) -> list[str]:
    updates = sorted({c.candidate.update for c in scores} - {study.fixture_update})
    if not updates:
        return ["", "No factorial estimates from the one-arm CPU fixture."]

    columns = [
        "| Update | Contrast | Difference (95% CI) | Paired / jointly scheduled / target |",
        "| --- | --- | --- | --- |",
    ]
    lines = [
        "",
        "### Paired native-v4 effects",
        "",
        "Four-set estimates weight each format and training seed equally.",
        "Compare the effects with the paired seed gaps below and the same-arm head-to-heads above.",
        "An effect inside that spread does not establish a curriculum gain, even if its deal interval excludes zero.",
        "",
        *columns,
    ]

    def cell(population: str, arm: str, seed: int, update: int) -> DealCell:
        return scores.get(Comparison(population, Policy(arm, seed, update), None), {})

    def emit_paired(
        update: int, label: str, pairs: Sequence[tuple[list[float], int]], target: int
    ) -> None:
        strata, scheduled = zip(*pairs, strict=True)
        rate = _score_text(stratified_mean_interval(strata), delta=True)
        lines.append(
            f"| u{update} | {label} | {rate} | {sum(map(len, strata))} / {sum(scheduled)} / {target * len(strata)} |"
        )

    for update in updates:
        target = study.target(update, native=True)
        for label, weights in study.contrasts.items():
            emit_paired(
                update,
                label,
                [
                    _paired(
                        [cell(pop, arm, seed, update) for arm in study.arms], weights
                    )
                    for pop in study.populations
                    for seed in study.seeds
                ],
                target,
            )
        for arm in study.arms:
            emit_paired(
                update,
                f"{arm} seed gap ({study.seeds[1]} − {study.seeds[0]})",
                [
                    _paired(
                        [cell(pop, arm, seed, update) for seed in study.seeds], (-1, 1)
                    )
                    for pop in study.populations
                ],
                target,
            )
    if (start := study.consolidation_from) is not None:
        lines.extend(
            [
                "",
                "### Consolidation on matched base deals",
                "",
                *columns,
            ]
        )
        for arm in study.arms:
            emit_paired(
                study.endpoint,
                f"{arm} u{study.endpoint} − u{start}",
                [
                    _paired(
                        [
                            cell(pop, arm, seed, start),
                            cell(pop, arm, seed, study.endpoint),
                        ],
                        (-1, 1),
                    )
                    for pop in study.populations
                    for seed in study.seeds
                ],
                study.base_deals,
            )
    return lines


def print_readout(study: Study, *, discover: bool = False) -> None:
    parser = argparse.ArgumentParser(
        description=f"Read scored {study.label} deals without running games."
    )
    parser.add_argument(
        "--source", required=True, help="Etude track directory or bucket"
    )
    parser.add_argument(
        "runs",
        nargs="*" if discover else "+",
        help="physical tournament or launch paths relative to source",
    )
    args = parser.parse_args()
    print(render_readout(study, read_scores(study, args.source, args.runs)))
