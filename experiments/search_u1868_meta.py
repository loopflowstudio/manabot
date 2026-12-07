"""Compare u1868 test-time search on matched open-deck TLA and FDN deals."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import Code, Match, TournamentRun, assemble
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.records import ArtifactRef
from etude.report import Report, Score, markdown_file
from etude.run import RunListing
from etude.spec import Input, Resources
from etude.storage import storage_from_uri

from experiments.search_ladder import (
    held_members,
    retained_allocations,
    smoke_checkpoint,
)
from manabot.data import load_manifest
from manabot.eval.agents import resident_policies
from manabot.eval.pairing import PairingSpec
from manabot.eval.root_attribution import attribute_root
from manabot.eval.search_benchmark import (
    END_OF_TURN_SEARCH,
    RAW,
    DealResult,
    SearchArm,
    SearchDeal,
    SearchDeliverySource,
    SearchDeployment,
    SearchExecution,
    SearchRun,
    Timing,
    play_search_match,
    score_interval,
    search_environment,
    search_eval_jobs,
    search_pairing,
    search_results,
)
from manabot.eval.tla_trophy_deals import Deal, held_out_deal
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, corpus_path
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.decision_bucket import SEARCH_GATES
from manabot.sim.search.flat_mirror import RootEvidence

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

EXPERIMENT = "search_u1868_meta"
CHECKPOINT_FILE = "out/policies/00000200-raw.safetensors"
U1868_CHECKPOINT = CheckpointRef(
    experiment="g4_champion_credit",
    job="champion-u4000",
    seed=65501,
    name=CHECKPOINT_FILE,
    at={"updates": 1868},
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/g4_champion_credit/champion-u4000@65501/{CHECKPOINT_FILE}",
        sha256="c827da827a485f2965bbdbeddf2f554bd9b64f154842acef62daee502eaf05ef",
        size_bytes=121_280_170,
    ),
)
type Population = Literal["tla", "fdn"]
POPULATIONS: tuple[Population, ...] = ("tla", "fdn")
SCREEN = {"tla": range(380, 404), "fdn": range(200, 224)}
CONFIRM = {"tla": range(404, 436), "fdn": range(224, 256)}
FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"
BETAS = (0.02, 0.05, 0.1, 0.25, 0.5)
RAW_GREEDY = SearchArm(algorithm="raw", params={"greedy": True})
TURN_HORIZONS = {"end-of-turn": (1, 48), "full-turn-cycle": (2, 64)}


def population_input(population: Population) -> Input:
    if population == "tla":
        return corpus_input()
    entry = load_manifest().files[FDN_POOLS]
    return Input(
        name="fdn_pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / FDN_POOLS).as_uri(),
    )


def population_deal(
    population: Population, index: int, precision: EvalPrecision
) -> Deal:
    if population == "tla":
        return held_out_deal(index, precision)
    return Deal(
        first=2 * index, second=2 * index + 1, seed=54000 + index, precision=precision
    )


def pairing(deal: SearchDeal, population: Population) -> PairingSpec:
    source = population_input(population)
    if population == "tla":
        path = corpus_path()
    elif directory := os.environ.get("ETUDE_INPUTS_DIR"):
        path = Path(directory) / source.name
    else:
        path = ROOT / FDN_POOLS
    return search_pairing(deal, corpus=source, path=path)


def require_full_offers(result: Result) -> Result:
    if any(
        row["root_truncated"] or row["truncated_decisions"]
        for row in result.tables["search_decisions"]
    ):
        raise ValueError(
            "search attribution requires every native offer at roots and rollout steps"
        )
    return result


def play_tla(match: Match[SearchDeal]) -> Result:
    return require_full_offers(
        play_search_match(match, pairing=partial(pairing, population="tla"))
    )


def play_fdn(match: Match[SearchDeal]) -> Result:
    return require_full_offers(
        play_search_match(match, pairing=partial(pairing, population="fdn"))
    )


def flat(beta: float, *, worlds: int = 32, depth: int = 12) -> SearchArm:
    return SearchArm(
        algorithm="flat_mirror", params={"beta": beta, "worlds": worlds, "depth": depth}
    )


def turn_boundary(beta: float, horizon: str, *, worlds: int = 32) -> SearchArm:
    turns, cap = TURN_HORIZONS[horizon]
    arm = flat(beta, worlds=worlds, depth=cap)
    return arm.model_copy(update={"params": {**arm.params, "turns": turns}})


def incumbent(beta: float = 0.02) -> SearchArm:
    return SearchArm(
        algorithm="flat_mirror", budget=96, params={"beta": beta, "depth": 12}
    )


@dataclass(frozen=True)
class Comparison:
    label: str
    arm: SearchArm
    opponents: tuple[SearchArm | None, ...] = (RAW,)
    cap: str = "0.40"


def comparisons(wave: str) -> tuple[Comparison, ...]:
    if wave == "beta":
        return (
            *(Comparison(f"b{beta:g}", flat(beta)) for beta in BETAS),
            Comparison("greedy", RAW_GREEDY),
        )
    if wave == "horizons":
        beta = float(os.environ["MANABOT_SEARCH_BETA"])
        return tuple(
            Comparison(
                f"{horizon}-vs-depth{depth}",
                turn_boundary(beta, horizon),
                (flat(beta, depth=depth),),
            )
            for horizon in TURN_HORIZONS
            for depth in (12, 24)
        )
    if wave == "allocation":
        beta = float(os.environ["MANABOT_SEARCH_BETA"])
        commands = int(os.environ.get("MANABOT_SEARCH_TREE_COMMANDS", "1536"))
        tree = SearchArm(
            algorithm="mirror_tree",
            budget=commands,
            params={"beta": beta, "worlds": 4, "depth": 24, "confidence_skip": True},
        )
        return (
            Comparison("worlds32", flat(beta)),
            Comparison("rollouts96", incumbent(beta)),
            Comparison("worlds128", flat(beta, worlds=128)),
            Comparison("depth6", flat(beta, depth=6)),
            Comparison("depth24", flat(beta, depth=24)),
            *(
                Comparison(horizon, turn_boundary(beta, horizon))
                for horizon in TURN_HORIZONS
            ),
            Comparison("tree", tree),
        )
    if wave not in ("confirm", "gates"):
        raise ValueError(
            "MANABOT_SEARCH_WAVE must be beta, allocation, horizons, confirm or gates"
        )
    winner_override = os.environ.get("MANABOT_SEARCH_WINNER")
    winner = (
        SearchArm.model_validate_json(winner_override)
        if winner_override
        else END_OF_TURN_SEARCH
    )
    if wave == "confirm":
        candidates = {
            "greedy": RAW_GREEDY,
            "rollouts96-b0.02": incumbent(),
            "worlds32-b0.02": flat(0.02),
        }
        return (
            Comparison("raw", RAW, (None,)),
            *(
                Comparison(label, arm, (RAW, None))
                for label, arm in candidates.items()
                if arm != winner
            ),
            Comparison("winner", winner, (RAW, None)),
        )
    return tuple(
        Comparison(
            gate.replace("_", "-"),
            winner.model_copy(update={"params": {**winner.params, "gate": gate}}),
        )
        for gate in SEARCH_GATES
        if gate != "all"
    )


def jobs_for(
    population: Population,
    wave: str,
    deployment: SearchDeployment,
    positions: range | None = None,
) -> list[EvalJob]:
    confirm = wave in ("confirm", "gates")
    panel = "confirm" if confirm else "screen"
    eligible = CONFIRM[population] if confirm else SCREEN[population]
    default = eligible[
        : {"beta": 16, "allocation": 16, "horizons": 16, "confirm": 32, "gates": 24}[
            wave
        ]
    ]
    corpus = population_input(population)
    environment = search_environment(corpus=corpus, extra_sources=(Path(__file__),))
    # Reserve the full two-hour slot and startup for each screen shard.
    blackwell = deployment.search_execution.placement == "rp-pro6000-s8"
    screen_caps = {
        "beta": "1.05" if blackwell else "0.60",
        "allocation": "1.05" if blackwell else "0.70",
        "horizons": "1.05" if blackwell else "0.70",
    }
    return [
        job.model_copy(
            update={
                # The RunPod offer omits VRAM before provisioning. CPU and
                # RAM shares let one-worker shards pack onto the rental.
                "resources": Resources(
                    ram_gb=8 if comparison.arm.params.get("worlds") == 128 else 5,
                    vcpus=2,
                ),
            }
        )
        for comparison in comparisons(wave)
        for job in search_eval_jobs(
            deployment=deployment,
            environment=environment,
            play=play_tla if population == "tla" else play_fdn,
            arms=(comparison.arm,),
            opponents=comparison.opponents,
            panel=panel,
            pass_id=f"{wave}-{comparison.label}",
            positions=default if positions is None else positions,
            eligible=eligible,
            deal=partial(population_deal, population),
            corpus=corpus,
            max_hours=2,
            max_usd=Decimal(screen_caps.get(wave, comparison.cap)),
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    wave = os.environ.get("MANABOT_SEARCH_WAVE", "beta")
    placement = os.environ.get("MANABOT_SEARCH_PLACEMENT", "rp-l40s-s6")
    if placement not in ("rp-l40s-s6", "rp-pro6000-s8"):
        raise ValueError("search scoring requires rp-l40s-s6 or rp-pro6000-s8")
    return [
        job
        for population in POPULATIONS
        for job in jobs_for(
            population,
            wave,
            SearchDeployment(
                f"u1868-{population}",
                U1868_CHECKPOINT,
                "bf16",
                "cuda",
                search_execution=SearchExecution(placement=placement, threads=1),
            ),
        )
    ]


@dataclass(frozen=True)
class SearchEvidence:
    population: Population
    run: SearchRun
    decisions: dict[tuple[int, int], list[Row]]
    scores: dict[tuple[int, int], float]


def read_member(
    db: "DuckDBPyConnection",
    held: TournamentRun,
    source: SearchDeliverySource,
    population: Population,
    *,
    allocations: dict[tuple[str, str], str],
    evidence: bool,
) -> SearchEvidence:
    run = search_results(held, [source], allocations=allocations)
    if not evidence:
        return SearchEvidence(population, run, {}, {})
    complete = {deal.seed for deal in run.deals if deal.score is not None}
    keys = {
        call.match.key: int(call.match.config["seed"])
        for call in assemble([held]).schedule()
        if call.match.config["seed"] in complete
    }
    if not keys:
        return SearchEvidence(population, run, {}, {})
    member = source.member or source.name
    filters = [member, member, held.tournament.environment.identity, list(keys)]
    columns = {
        item[1]
        for item in db.execute("pragma table_info('search_decisions')").fetchall()
    }
    evidence_column = "d.evidence" if "evidence" in columns else "null as evidence"
    query = db.execute(
        f"""
        select d.match, d.game, d.seat, d.offer_id, d.turn_phase, d.decision_kind,
               d.turn_number, d.retained_offers, d.seconds, d.reason, d.skipped,
               d.action, d.raw_action, d.greedy_action, {evidence_column},
               d.root_branches, d.seed, d.mean_leaf_ply
        from search_decisions d join matches m using (run, match) join runs r using (run)
        where (d.run = ? or r.name = ?) and r.environment = ?
              and d.match = any(?) and m.state = 'done'
        order by d.match, d.game, d.revision
        """,
        filters,
    )
    columns = [desc[0] for desc in query.description]
    decisions: dict[tuple[int, int], list[Row]] = defaultdict(list)
    for values in query.fetchall():
        row = dict(zip(columns, values, strict=True))
        decisions[keys[row["match"]], row["game"]].append(row)
    scores = {
        (keys[key], game): float(score)
        for key, game, score in db.execute(
            """
            select p.match, p.game, p.score
            from plays p join matches m using (run, match) join runs r using (run)
            where (p.run = ? or r.name = ?) and r.environment = ?
                  and p.match = any(?) and m.state = 'done' and p.seat = 0
            """,
            filters,
        ).fetchall()
    }
    return SearchEvidence(population, run, dict(decisions), scores)


def read_runs(
    source: str | Path, runs: Sequence[str], *, evidence: bool
) -> list[SearchEvidence]:
    from etude.eval.query import statsdb

    listing = RunListing.read(storage_from_uri(source))
    members = list(
        dict.fromkeys(
            member for run in runs for member in held_members(listing, EXPERIMENT, run)
        )
    )
    allocations = retained_allocations(
        EXPERIMENT, {m.launch for m in members if m.launch}
    )
    scopes = defaultdict(list)
    for member in members:
        scopes[member.scope].append(member)
    corpora = {population_input(p).sha256: p for p in POPULATIONS}
    results = []
    for scope, group in scopes.items():
        scoped = RunListing(
            storage_from_uri(listing.storage.uri(scope)),
            {
                key.removeprefix(scope): listing.objects[key]
                for key in listing.keys_in([m.folder for m in group])
            },
        )
        with closing(statsdb(EXPERIMENT, scoped)) as db:
            for member in group:
                held = TournamentRun.model_validate_json(
                    listing.storage.get(member.folder + "tournament.json")
                )
                population = corpora[held.tournament.environment.config["pools"]]
                delivery = SearchDeliverySource(
                    member.folder.rstrip("/"), db, member.name, member.launch
                )
                results.append(
                    read_member(
                        db,
                        held,
                        delivery,
                        population,
                        allocations=allocations,
                        evidence=evidence,
                    )
                )
    return merge_retries(results)


def merge_retries(records: Sequence[SearchEvidence]) -> list[SearchEvidence]:
    """Join verified whole deals from the explicitly named tournament deliveries."""
    tournaments: dict[tuple[Population, str], SearchEvidence] = {}
    for record in records:
        run = record.run
        key = (record.population, run.name)
        previous = tournaments.get(key)
        if previous is None:
            tournaments[key] = record
            continue
        if (
            not comparable(previous, record)
            or previous.run.candidate != run.candidate
            or previous.run.pass_id != run.pass_id
        ):
            raise ValueError(f"{run.name}: retry changed the comparison")
        deals = {deal.key: deal for deal in previous.run.deals}
        updated = set()
        for deal in run.deals:
            original = deals.get(deal.key)
            if original is not None and original.score is not None:
                if deal.score is not None and deal.score != original.score:
                    raise ValueError(
                        f"{run.name}: retry changed the score of deal {deal.seed}"
                    )
                if deal.score is None or not original.timing_issue or deal.timing_issue:
                    continue
            if original is not None and deal.score is not None:
                deal = replace(
                    deal, original_failure=original.missing or original.timing_issue
                )
            deals[deal.key] = deal
            updated.add(deal.seed)
        tournaments[key] = SearchEvidence(
            record.population,
            replace(previous.run, deals=tuple(deals.values())),
            previous.decisions
            | {
                leg: rows for leg, rows in record.decisions.items() if leg[0] in updated
            },
            previous.scores
            | {leg: score for leg, score in record.scores.items() if leg[0] in updated},
        )
    return list(tournaments.values())


def score_text(
    deals: Sequence[DealResult], control: Sequence[DealResult] | None = None
) -> str:
    interval = score_interval(deals, control)
    if control is None:
        count = sum(deal.score is not None for deal in deals)
        total = len(deals)
    else:
        available = {deal.key for deal in control if deal.score is not None}
        count = sum(deal.score is not None and deal.key in available for deal in deals)
        total = len({deal.key for deal in control} & {deal.key for deal in deals})
    sample = f"{count}/{total} deals" + (" preliminary" if count < 64 else "")
    if interval is None:
        if total == 0:
            return sample
        bounds = "[−100.0%, +100.0%]" if control is not None else "[0.0%, 100.0%]"
        return f"{sample}, missing bounds {bounds}"
    unscored = total - count
    lower = (interval.mean * count - (unscored if control is not None else 0)) / total
    upper = (interval.mean * count + unscored) / total
    fmt = "+.1%" if control is not None else ".1%"
    sensitivity = f", missing bounds [{lower:{fmt}}, {upper:{fmt}}]" if unscored else ""
    return f"{interval.mean:{fmt}} [{interval.lower:{fmt}}, {interval.upper:{fmt}}], {sample}{sensitivity}"


def comparable(a: SearchEvidence, b: SearchEvidence) -> bool:
    left, right = a.run.opponent, b.run.opponent
    same_opponent = left == right
    if isinstance(left, Code) and isinstance(right, Code) and left.version.source:
        # Etude records the declaration commit as well as the opponent's code digest.
        same_opponent = (
            left.key == right.key and left.version.source == right.version.source
        )
    return (
        a.population == b.population
        and same_opponent
        and a.run.checkpoint == b.run.checkpoint
        and a.run.environment.identity == b.run.environment.identity
    )


def paired_control(
    record: SearchEvidence,
    records: Sequence[SearchEvidence],
    *,
    allocation_anchor: str = "worlds32",
) -> SearchEvidence | None:
    run = record.run
    controls = [
        other
        for other in records
        if comparable(record, other)
        and (
            (
                isinstance(run.opponent, Code)
                and run.candidate != RAW
                and other.run.candidate == RAW
            )
            or (
                run.pass_id.startswith("gates-")
                and other.run.pass_id == "confirm-winner"
                and other.run.candidate.params.get("gate", "all") == "all"
                and run.candidate
                == other.run.candidate.model_copy(
                    update={
                        "params": other.run.candidate.params
                        | {"gate": run.candidate.params["gate"]}
                    }
                )
            )
            or (
                run.pass_id.startswith("allocation-")
                and run.pass_id != other.run.pass_id
                and other.run.pass_id == f"allocation-{allocation_anchor}"
            )
        )
    ]
    if len(controls) > 1:
        raise ValueError(f"{run.name}: select one held control tournament")
    return controls[0] if controls else None


def summary_row(
    population: str,
    label: str,
    opponent: str,
    group: Sequence[SearchEvidence],
    controls: Sequence[SearchEvidence | None],
    depth24_controls: Sequence[SearchEvidence | None],
) -> str:
    deals = [deal for record in group for deal in record.run.deals]

    def control_deals(references: Sequence[SearchEvidence | None]) -> list[DealResult]:
        if not all(reference is not None for reference in references):
            return []
        return [
            deal
            for reference in references
            if reference
            for deal in reference.run.deals
        ]

    reference = control_deals(controls)
    depth24 = control_deals(depth24_controls)
    paired = score_text(deals, reference) if reference else "—"
    paired24 = score_text(deals, depth24) if depth24 else "—"
    seconds = [t for deal in deals for t in deal.times[0]]
    timing = Timing.measure(seconds) if seconds else None
    latency = f"{timing.mean:.4f} / {timing.p95:.4f}" if timing else "—"
    ratio = "—"
    if label.startswith(("allocation-", "gates-")):
        timed_reference = {
            deal.key: deal
            for deal in reference
            if deal.times[0] and not deal.timing_issue
        }
        pairs = [
            (deal, timed_reference[deal.key])
            for deal in deals
            if deal.key in timed_reference and deal.times[0] and not deal.timing_issue
        ]
        if pairs:
            candidate = Timing.measure([t for deal, _ in pairs for t in deal.times[0]])
            anchor = Timing.measure([t for _, other in pairs for t in other.times[0]])
            ratio = f"{candidate.mean / anchor.mean:.2f}× / {candidate.p95 / anchor.p95:.2f}×"
    return f"| {population} | {label} | {opponent} | {score_text(deals)} | {paired} | {paired24} | {latency} | {ratio} |"


def opponent_name(opponent: SearchArm | Code) -> str:
    if isinstance(opponent, Code):
        return "native-v4"
    if opponent.algorithm == "flat_mirror":
        return f"flat mirror depth {opponent.positive_int('depth', 12)}"
    return opponent.algorithm


def summarize(records: Sequence[SearchEvidence]) -> str:
    groups = defaultdict(list)
    lines = [
        "| Population | Variant | Opponent | Score [95% whole-deal CI] | Paired lift | Paired lift vs depth 24 | Mean / p95 decision s | Mean / p95 ratio vs control |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def row(
        population: str, label: str, opponent: str, group: Sequence[SearchEvidence]
    ) -> str:
        depth24_controls = (
            [paired_control(r, records, allocation_anchor="depth24") for r in group]
            if label.removeprefix("allocation-") in TURN_HORIZONS
            else ()
        )
        return summary_row(
            population,
            label,
            opponent,
            group,
            [paired_control(r, records) for r in group],
            depth24_controls,
        )

    missing = []
    for record in records:
        run = record.run
        opponent = opponent_name(run.opponent)
        groups[
            run.pass_id,
            opponent,
            run.candidate.model_dump_json(),
            run.checkpoint.key,
            run.checkpoint.artifact.sha256,
        ].append(record)
        lines.append(row(record.population.upper(), run.pass_id, opponent, [record]))
        for deal in run.deals:
            if deal.missing or deal.timing_issue:
                missing.append(
                    f"- {record.population.upper()} {run.pass_id} vs {opponent}, deal {deal.seed} in `{deal.run or run.name}` — {deal.missing or deal.timing_issue}"
                )
    for (label, opponent, *_), group in groups.items():
        if len(group) != 2 or {r.population for r in group} != set(POPULATIONS):
            continue
        lines.append(row("TLA + FDN", label, opponent, group))
    if any(record.run.pass_id.startswith("allocation-") for record in records):
        lines.extend(
            [
                "",
                "Allocation rows use depth 12 as the paired control.",
            ]
        )
    if any(record.run.pass_id.startswith("gates-") for record in records):
        lines.extend(
            ["", "Gate rows use the matched all-search arm as the paired control."]
        )
    if any(
        record.run.pass_id.startswith(("allocation-", "gates-")) for record in records
    ):
        lines.extend(["", "Timing ratios use deals with verified timing in both arms."])
    if missing:
        lines.extend(["", "### Missing deals and timing provenance", "", *missing])
    return "\n".join(lines)


def first_divergence(search: Sequence[Row], raw: Sequence[Row]) -> tuple[str, str]:
    for a, b in zip(search, raw):
        if (a["seat"], a["offer_id"]) != (b["seat"], b["offer_id"]):
            return str(a["turn_phase"]), str(a["decision_kind"])
    return "unresolved", "unresolved"


def paired_flips(
    record: SearchEvidence, control: SearchEvidence | None
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str]]]:
    positive: Counter[tuple[str, str]] = Counter()
    negative: Counter[tuple[str, str]] = Counter()
    if control is not None:
        for key in record.scores.keys() & control.scores.keys():
            a, b = record.scores[key], control.scores[key]
            if (a, b) not in ((1, 0), (0, 1)):
                continue
            bucket = first_divergence(record.decisions[key], control.decisions[key])
            (positive if a == 1 else negative)[bucket] += 1
    return positive, negative


@dataclass
class BucketStats:
    roots: int = 0
    skipped: int = 0
    seconds: float = 0
    searched: int = 0
    overrides: int = 0
    argmax_overrides: int = 0
    lift: float = 0
    lift_roots: int = 0
    agreement: int = 0
    q_noise: float = 0
    split_roots: int = 0
    branch_count: int = 0
    live_branches: int = 0
    horizon: float = 0

    def add(self, row: Row) -> None:
        self.roots += 1
        self.skipped += bool(row["skipped"])
        self.seconds += float(row["seconds"])

    def add_policy(self, override: bool, argmax_override: bool) -> None:
        self.searched += 1
        self.overrides += override
        self.argmax_overrides += argmax_override

    def add_split(
        self, lift: float | None, agreement: bool | None, q_noise: float | None
    ) -> None:
        if lift is not None:
            self.lift += lift
            self.lift_roots += 1
        if agreement is not None and q_noise is not None:
            self.agreement += agreement
            self.q_noise += q_noise
            self.split_roots += 1

    def add_leaf(self, row: Row, evidence: RootEvidence) -> None:
        branches = int(row["root_branches"])
        live = round(branches * (1 - evidence.terminal_frac))
        self.branch_count += branches
        self.live_branches += live
        if evidence.leaf_turns is not None:
            # Native turns increment each time a player starts a turn.
            self.horizon += live * (evidence.leaf_turns - int(row["turn_number"])) / 2


def fmt_average(total: float, count: float, fmt: str = ".3f") -> str:
    return format(total / count, fmt) if count else "—"


def attribute_decisions(
    rows: Sequence[Row],
    *,
    beta: float,
    positive: Counter | None = None,
    negative: Counter | None = None,
) -> str:
    buckets: dict[tuple[str, str], BucketStats] = defaultdict(BucketStats)
    widths: dict[int, BucketStats] = defaultdict(BucketStats)
    betas = {value: BucketStats() for value in BETAS}
    phase_plies: Counter[str] = Counter()
    phase_roots: Counter[str] = Counter()
    for row in rows:
        key = str(row["turn_phase"]), str(row["decision_kind"])
        bucket = buckets[key]
        bucket.add(row)
        if row["reason"] != "search":
            continue
        phase_plies[key[0]] += float(row["mean_leaf_ply"])
        phase_roots[key[0]] += 1
        width = widths[int(row["retained_offers"])]
        width.add(row)
        for group in (bucket, width):
            group.add_policy(
                row["action"] != row["raw_action"],
                row["action"] != row["greedy_action"],
            )
        stored = row["evidence"]
        if not isinstance(stored, str):
            continue
        evidence = RootEvidence(**json.loads(stored))
        worlds = int(row["root_branches"]) // len(evidence.actions)
        seed = int(row["seed"])
        for value in sorted({beta, *BETAS}):
            attribution = attribute_root(evidence, worlds=worlds, beta=value, seed=seed)
            if value in betas:
                counterfactual = betas[value]
                counterfactual.add(row)
                counterfactual.add_policy(
                    attribution.override, attribution.argmax_override
                )
                counterfactual.add_split(
                    attribution.q_lift,
                    attribution.split_agreement,
                    attribution.split_q_rms,
                )
            if value == beta:
                if attribution.action != row["action"]:
                    raise ValueError(
                        "stored flat search choice does not replay at the played beta"
                    )
                for group in (bucket, width):
                    group.add_split(
                        attribution.q_lift,
                        attribution.split_agreement,
                        attribution.split_q_rms,
                    )
                    group.add_leaf(row, evidence)

    show_flips = positive is not None
    positive = positive or Counter()
    negative = negative or Counter()
    lines = [
        "| Phase | Kind | Roots | Skip | Time | Override | Argmax override | Held-out Q lift (roots) | Agreement | Horizon (turns) | Terminal | Flips + / − |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    seconds = sum(b.seconds for b in buckets.values())
    for key in sorted(buckets.keys() | positive.keys() | negative.keys()):
        b = buckets[key]
        n = b.searched
        flips = f"{positive[key]} / {negative[key]}" if show_flips else "—"
        lines.append(
            f"| {key[0]} | {key[1]} | {b.roots} | {fmt_average(b.skipped, b.roots, '.1%')} | "
            f"{fmt_average(b.seconds, seconds, '.1%')} | {fmt_average(b.overrides, n, '.1%')} | "
            f"{fmt_average(b.argmax_overrides, n, '.1%')} | {fmt_average(b.lift, b.lift_roots, '+.3f')} ({b.lift_roots}) | "
            f"{fmt_average(b.agreement, b.split_roots, '.1%')} | {fmt_average(b.horizon, b.live_branches)} | "
            f"{fmt_average(b.branch_count - b.live_branches, b.branch_count, '.1%')} | {flips} |"
        )
    lines += [
        "",
        "| Phase | Searched roots | Mean leaf plies per root |",
        "| --- | ---: | ---: |",
    ]
    for phase in ("mulligan", "early", "mid", "late"):
        count = phase_roots[phase]
        lines.append(
            f"| {phase} | {count} | {fmt_average(phase_plies[phase], count)} |"
        )
    lines += [
        "",
        "| Retained offers | Searched roots | Search time | Split Q RMS |",
        "| ---: | ---: | ---: | ---: |",
    ]
    search_seconds = sum(w.seconds for w in widths.values())
    for offers, w in sorted(widths.items()):
        lines.append(
            f"| {offers} | {w.roots} | {fmt_average(w.seconds, search_seconds, '.1%')} | {fmt_average(w.q_noise, w.split_roots)} |"
        )
    lines += [
        "",
        "| Offline beta | Searched roots | Override | Argmax override | Held-out Q lift (roots) | Agreement |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for value, b in betas.items():
        if b.roots:
            lines.append(
                f"| {value:g} | {b.roots} | {fmt_average(b.overrides, b.roots, '.1%')} | "
                f"{fmt_average(b.argmax_overrides, b.roots, '.1%')} | {fmt_average(b.lift, b.lift_roots, '+.3f')} ({b.lift_roots}) | "
                f"{fmt_average(b.agreement, b.split_roots, '.1%')} |"
            )
    return "\n".join(lines)


def attribute(records: Sequence[SearchEvidence]) -> str:
    sections = []
    for record in records:
        if record.run.candidate.algorithm == "raw":
            continue
        vs_heuristic = isinstance(record.run.opponent, Code)
        control = paired_control(record, records) if vs_heuristic else None
        positive, negative = paired_flips(record, control) if control else (None, None)
        rows = [
            row
            for game in record.decisions.values()
            for row in game
            if row["seat"] == 0
        ]
        opponent = opponent_name(record.run.opponent)
        sections.append(
            f"### {record.population.upper()} {record.run.pass_id} vs {opponent}"
        )
        if rows:
            sections.append(
                attribute_decisions(
                    rows,
                    beta=record.run.candidate.positive_float("beta", 0.02),
                    positive=positive,
                    negative=negative,
                )
            )
        else:
            sections.append("No replay-verified deals available.")
    return "\n\n".join(sections)


def report() -> Report:
    return Report(
        title="Where search helps the u1868 policy",
        summary=(
            "End-of-turn search at β = 0.05 with 32 worlds per offer scored 60.9% "
            "against sampled u1868 and lifted its score against native-v4 by 12.5 pp "
            "across 64 fresh TLA and FDN deals."
        ),
        tier="experiment",
        verdict="kept",
        tags=("search", "open-deck", "u1868"),
        revisit=("new policy checkpoint", "interactive latency", "selective search"),
        body=markdown_file(
            "reports/search_u1868_meta.md",
            section="Where search helps the u1868 policy",
            include_heading=False,
        ),
        score=Score(table="plays", value="score", reference=0.5, unit="legs"),
    )


def smoke(population: Population, deals: int, horizon: str = "fixed-depth") -> str:
    from etude.eval.tournament import evaluating
    import torch

    if not 1 <= deals <= len(SCREEN[population]):
        raise ValueError(f"smoke needs 1–{len(SCREEN[population])} deals")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with TemporaryDirectory(prefix="search-u1868-smoke-") as directory:
            root = Path(directory)
            track = root / "track"
            checkpoint = smoke_checkpoint(root / "fixture.safetensors")
            corpus = population_input(population)
            if horizon == "fixed-depth":
                arm = flat(0.05, worlds=2, depth=2)
                arm = arm.model_copy(
                    update={"params": {**arm.params, "gate": "no_mana_payment"}}
                )
            else:
                arm = turn_boundary(0.05, horizon, worlds=2)
            (job,) = search_eval_jobs(
                deployment=SearchDeployment(
                    f"smoke-{population}", checkpoint, "float32", "cpu"
                ),
                environment=search_environment(
                    corpus=corpus, extra_sources=(Path(__file__),)
                ),
                play=play_tla if population == "tla" else play_fdn,
                arms=(arm,),
                opponents=(RAW,),
                panel="screen",
                pass_id="smoke",
                positions=SCREEN[population][:deals],
                eligible=SCREEN[population],
                deal=partial(population_deal, population),
                corpus=corpus,
            )
            policies = resident_policies("cpu")
            with evaluating(
                job.tournament, experiment=EXPERIMENT, directory=track, run="smoke"
            ) as evaluation:
                for match in evaluation.matches:
                    result = play_search_match(
                        match,
                        policies=policies,
                        pairing=partial(pairing, population=population),
                    )
                    evaluation.store(match, require_full_offers(result))
            (stored,) = read_runs(track, ("smoke",), evidence=True)
            verified = len(stored.scores)
            if verified != 4 * deals:
                raise ValueError(f"{verified}/{4 * deals} replay-verified legs")
            decisions = [
                row
                for game in stored.decisions.values()
                for row in game
                if row["seat"] == 0
            ]
            table = attribute_decisions(decisions, beta=0.05)
            return f"{population.upper()} · {verified}/{4 * deals} replay-verified legs · 0 truncated games\n\n{table}"
    finally:
        torch.set_num_threads(threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("smoke")
    local.add_argument("--population", choices=POPULATIONS, required=True)
    local.add_argument("--deals", type=int, default=1)
    local.add_argument(
        "--horizon", choices=("fixed-depth", *TURN_HORIZONS), default="fixed-depth"
    )
    for name in ("summarize", "attribute"):
        reader = commands.add_parser(name)
        reader.add_argument(
            "--input", required=True, help="Etude runs directory or bucket URI"
        )
        reader.add_argument(
            "--run",
            required=True,
            action="append",
            help="Held run or grouped launch ID",
        )
    args = parser.parse_args()
    if args.command == "smoke":
        print(smoke(args.population, args.deals, args.horizon))
    else:
        records = read_runs(args.input, args.run, evidence=args.command == "attribute")
        print(attribute(records) if args.command == "attribute" else summarize(records))


if __name__ == "__main__":
    main()
