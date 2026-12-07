"""Read stored curriculum deals by physical launch, then pool matched comparisons."""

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
    if not prefixes:
        prefixes = tuple(
            key.removesuffix("tournament.json")
            for key in listing.keys
            if key.endswith("/tournament.json")
        ) + tuple(
            key.removesuffix("run.json")
            for key in listing.keys
            if key.startswith(root + "evals-")
            and key.count("/") == 2
            and key.endswith("/run.json")
        )

    by_scope: dict[str, set[str]] = defaultdict(set)
    missing: list[str] = []
    for prefix in prefixes:
        folders = [prefix]
        if prefix + "tournament.json" not in listing.objects:
            declaration = listing.declaration(prefix)
            if (
                declaration is None
                or declaration.experiment != study.experiment
                or not declaration.members
            ):
                raise ValueError(
                    f"no stored {study.label} tournament or launch at {prefix}"
                )
            folders = [f"{prefix}{member}/" for member in declaration.members]
        for folder in folders:
            if folder + "tournament.json" not in listing.objects:
                missing.append(folder)
                continue
            parent, separator, _ = folder.rstrip("/").rpartition("/")
            by_scope[parent + separator].add(folder)

    # Etude's physical member name includes a digest of its scheduled tournament.
    held_names = {
        PurePosixPath(folder).name
        for folders in by_scope.values()
        for folder in folders
    }
    for folder in missing:
        if PurePosixPath(folder).name not in held_names:
            raise FileNotFoundError(storage.uri(folder + "tournament.json"))

    # Retries may reuse member names. Keep their stats databases separate.
    for scope, selected in by_scope.items():
        folders = sorted(selected)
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
    shared = sorted(set.intersection(*(set(cell) for cell in cells)))
    blocks = []
    for index in shared:
        scores = [score for cell in cells if (score := cell[index].score) is not None]
        if len(scores) == len(cells):
            blocks.append(
                sum(w * score for w, score in zip(weights, scores, strict=True))
            )
    return blocks, len(shared)


def _score_text(interval: RateInterval | None, *, delta: bool = False) -> str:
    if interval is None:
        return "—"
    if delta:
        return f"{interval.mean * 100:+.2f} pp [{interval.lower * 100:+.2f}, {interval.upper * 100:+.2f}]"
    return f"{interval.mean:.2%} [{interval.lower:.2%}, {interval.upper:.2%}]"


def render_readout(study: Study, scores: StudyScores, *, wilson: bool = False) -> str:
    """Summarize delivered scores and pair native-v4 deals before bootstrapping."""
    lines = [
        f"## {study.label} held-out strength",
        "",
        "Scores use four replay-verified legs per deal. Intervals measure deal noise only.",
        "",
    ]
    if study.readout_note:
        lines[-1:] = [study.readout_note, ""]
    if not scores:
        return "\n".join(
            [
                *lines,
                "",
                f"No scheduled {study.label} deals in the selected tournaments.",
            ]
        )
    if wilson:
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
    if wilson:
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
        if wilson:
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
        if not cross_seed:
            for pop, seed_cells in by_set.items():
                emit(update, pop, left_label, right_label, seed_cells, target)
        if (
            study.consolidation_from is not None
            and update == study.endpoint
            and right_arm == "native-v4"
        ):
            for pop, seed_cells in by_set.items():
                emit(
                    update,
                    f"{pop} (base {study.base_deals})",
                    left_label,
                    right_label,
                    [base(cell) for cell in seed_cells],
                    study.base_deals,
                )
            emit(
                update,
                f"Four-set (base {study.base_deals})",
                left_label,
                right_label,
                [base(cell) for seed_cells in by_set.values() for cell in seed_cells],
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
        emit(
            update,
            "Four-set",
            left_label,
            right_label,
            [cell for seed_cells in by_set.values() for cell in seed_cells],
            target,
        )

    if updates == [study.fixture_update]:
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
        if update == study.fixture_update:
            continue
        target = study.target(update, native=True)
        for label, weights in study.contrasts.items():
            terms = tuple(
                (arm, weight)
                for arm, weight in zip(study.arms, weights, strict=True)
                if weight
            )
            emit_paired(
                update,
                label,
                [
                    _paired(
                        [cell(pop, arm, seed, update) for arm, _ in terms],
                        [weight for _, weight in terms],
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
                "| Update | Contrast | Difference (95% CI) | Paired / jointly scheduled / target |",
                "| --- | --- | --- | --- |",
            ]
        )
        for arm in study.arms:
            emit_paired(
                study.endpoint,
                f"{arm} u{study.endpoint} − u{start}",
                [
                    _paired(
                        [
                            base(cell(pop, arm, seed, update))
                            for update in (start, study.endpoint)
                        ],
                        (-1, 1),
                    )
                    for pop in study.populations
                    for seed in study.seeds
                ],
                study.base_deals,
            )
    return "\n".join(lines)
