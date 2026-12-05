"""Replay-checked search evaluations with a viewer-only chooser boundary.

Etude schedules one four-leg deal per match. Choosers control budgets and
search policy, while the harness owns live play, timings and retained Commands.
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from functools import partial
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob
from etude.spec import Variable
import numpy as np
from pydantic import Field, JsonValue

from manabot.env.match import Match as EngineMatch
from manabot.env.observation import ObservationSpace
from manabot.eval.agent_loader import select_device
from manabot.eval.agents import PolicyCache, resident_policies
from manabot.eval.pairing import PairingSpec
from manabot.eval.results import RateInterval, bootstrap_mean_interval
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.game_input import game_input, require_search_space
from manabot.policy.inference import Evaluator
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.heuristic import HEURISTIC_VERSION, require_heuristic_version
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.decision import Command, DecisionFrame
from managym.policy import encode_policy_observations
from managym.recording import ScalarCapture, read_record
from managym.replay import walk
from managym.search import (
    FloatArray,
    PhysicalSearchWorld,
    Root,
    physical_search_worlds,
    policy_probabilities,
    regularized_update,
    restrict_prior,
    rollout_values,
    sample_search_target,
    worlds_for_rollouts,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

ARENA = "tla-search-benchmark"
SCREEN = range(192, 208)
CONFIRM = range(208, 272)
RESERVE = range(272, 436)


class SearchArm(StrictModel):
    algorithm: str = Field(min_length=1)
    budget: int | None = Field(default=None, gt=0)
    params: dict[str, JsonValue] = Field(default_factory=dict)

    def positive_int(self, name: str, default: int) -> int:
        value = self.params.get(name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value


@dataclass(frozen=True)
class SearchChoice:
    action: int
    reason: str
    root_branches: int = 0
    depth: int = 0
    commands: int = 0
    mean_leaf_ply: float = 0.0


@dataclass(frozen=True)
class DecisionContext:
    evaluator: Evaluator
    layout: managym.ObservationLayout
    actor: int
    prior: FloatArray
    offers: tuple[Mapping[str, JsonValue], ...]
    seed: int
    deadline: float
    draw_worlds: Callable[[int], Sequence[PhysicalSearchWorld]]

    def check_deadline(self) -> None:
        check_deadline(self.deadline)

    def forward(self, batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        return self.evaluator.forward(self.evaluator.prepare(batch))


type Chooser = Callable[[DecisionContext, SearchArm], SearchChoice]
RAW = SearchArm(algorithm="raw")


def raw_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    return SearchChoice(sample_search_target(ctx.prior, seed=ctx.seed), "raw")


def flat_mirror_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    """The floor-gated plain-interior incumbent from MTG-720 (2e0f7d828a)."""
    restricted, actions = restrict_prior(ctx.prior, 0.01)
    if np.count_nonzero(ctx.prior >= 0.01) <= 1:
        return SearchChoice(int(ctx.prior.argmax()), "floor-skip")
    if len(actions) == 1:
        return SearchChoice(actions[0], "single-retained")
    worlds = ctx.draw_worlds(worlds_for_rollouts(arm.budget or 32, len(actions)))
    root = Root.from_physical_worlds(ctx.actor, worlds, actions)
    (result,) = rollout_values(
        [root],
        ctx.forward,
        ctx.layout,
        depth=arm.positive_int("depth", 12),
        check=ctx.check_deadline,
    )
    q = np.full_like(ctx.prior, np.nan)
    q[actions] = result.pooled
    target = regularized_update(
        restricted, q, np.full_like(ctx.prior, 1 / len(ctx.prior)), alpha=0.02, beta=1
    )
    return SearchChoice(
        sample_search_target(target, seed=ctx.seed),
        "search",
        result.commands.size,
        int(result.commands.max()),
        int(result.commands.sum()),
        float(result.commands.mean()),
    )


def mirror_tree_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    worlds = [
        world.snapshot for world in ctx.draw_worlds(arm.positive_int("worlds", 2))
    ]

    def evaluate(
        batch: managym.ObservationBatch,
    ) -> tuple[list[FloatArray], np.ndarray]:
        logits, values = ctx.forward(batch)
        return policy_probabilities(logits, batch.action_counts), values

    tree = mirror_tree(
        worlds,
        ctx.prior,
        ctx.layout,
        evaluate,
        lambda prior: prior,
        depth=arm.positive_int("depth", 24),
        budget=arm.budget or 128,
        seed=ctx.seed,
        restore=managym.RestoreOptions._rollout(),
        skip_trivial=worlds[0].skip_trivial,
        include_own=worlds[0].decision_memory_include_own,
        check=ctx.check_deadline,
    )
    return SearchChoice(
        sample_search_target(tree.policy, seed=ctx.seed),
        "search",
        len(worlds) * len(ctx.prior),
        tree.deepest_ply,
        tree.commands,
        tree.mean_leaf_ply,
    )


BUILT_IN_CHOOSERS: Mapping[str, Chooser] = {
    "raw": raw_choice,
    "flat_mirror": flat_mirror_choice,
    "mirror_tree": mirror_tree_choice,
}


def check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise TimeoutError("search decision exceeded its deadline")


def predict_root(
    evaluator: Evaluator,
    layout: managym.ObservationLayout,
    obs: managym.Observation,
) -> tuple[FloatArray, float]:
    batch = encode_policy_observations([obs], layout)
    logits, values = evaluator.forward(evaluator.prepare(batch))
    (prior,) = policy_probabilities(logits, [len(obs.action_space.actions)])
    if np.any(prior <= 0):
        raise ValueError("checkpoint cannot represent every legal root offer")
    return prior, float(values[0])


def decision_context(
    env: managym.Env,
    frame: DecisionFrame,
    evaluator: Evaluator,
    layout: managym.ObservationLayout,
    prior: FloatArray,
    seed: int,
    deadline: float,
) -> DecisionContext:
    # Extend a common prefix only when requested. The live Env stays inside
    # the sampler and every returned world is a detached snapshot.
    worlds: list[PhysicalSearchWorld] = []
    samples = None

    def draw_worlds(count: int) -> tuple[PhysicalSearchWorld, ...]:
        nonlocal samples
        if count < 1:
            raise ValueError("world count must be positive")
        if samples is None:
            samples = physical_search_worlds(
                env,
                frame,
                env.semantic_viewer_state_hash(frame.actor),
                seed=seed,
                check=partial(check_deadline, deadline),
            )
        worlds.extend(islice(samples, max(0, count - len(worlds))))
        return tuple(worlds[:count])

    prior.flags.writeable = False
    return DecisionContext(
        evaluator, layout, frame.actor, prior, frame.offers, seed, deadline, draw_worlds
    )


class SearchDeal(Deal):
    # Etude keys include conditions. Changing a timing pass must not change its deals.
    pass_id: str


def search_pairing(deal: SearchDeal) -> PairingSpec:
    source = corpus_input()
    spec = held_out_pairing(deal, corpus_path(), source.sha256, arena=ARENA)
    return replace(
        spec,
        matchup=spec.matchup.model_copy(update={"decklists": "open"}),
        game_seconds=3600,
    )


def play_search_match(
    match: Match[SearchDeal],
    *,
    choosers: Mapping[str, Chooser] = BUILT_IN_CHOOSERS,
    policies: PolicyCache | None = None,
    pairing: Callable[[SearchDeal], PairingSpec] = search_pairing,
) -> Result:
    """Admit one evaluator for both neural seats and retain complete deal evidence."""
    deal = SearchDeal.model_validate(match.config)
    first, second = match.players
    if not isinstance(first, CheckpointPlayer):
        raise ValueError("search requires a checkpoint candidate")
    if isinstance(second, CheckpointPlayer):
        if first.checkpoint != second.checkpoint:
            raise ValueError("search arms must share a frozen checkpoint")
        rival = SearchArm.model_validate(second.config)
        heuristic = None
    elif isinstance(second, Code) and second.name == "heuristic":
        require_heuristic_version(second.config.get("version"))
        rival = None
        heuristic = managym.Heuristic(max_actions=second.config.get("max_actions"))
    else:
        raise ValueError("search opponent must be the checkpoint or trophy heuristic")
    candidate = SearchArm.model_validate(first.config)
    if policies is None:
        policies = resident_policies(
            select_device(checkpoints=(first.checkpoint.path,))
        )
    resident = policies.forward(first.checkpoint, deal.precision)
    space = require_search_space(resident.inputs.space)
    evaluator = resident.active
    if not evaluator.supports_search:
        raise ValueError(
            "search requires a signed-outcome checkpoint without belief inputs"
        )
    spec = pairing(deal)
    game = game_input(space, seat_mana=True)
    plays: list[Row] = []
    decisions: list[Row] = []
    records: list[bytes] = []
    seats = tuple(
        (choosers[arm.algorithm], arm) if arm is not None else None
        for arm in (candidate, rival)
    )
    with TemporaryDirectory(prefix="search-deal-") as directory:
        for leg in range(4):
            config = spec.matchup.match(leg).model_copy(
                update={
                    "decklists": "open",
                    "mana_payment": (game.settings.mana_payment,) * 2,
                    "mana_floats": (game.settings.mana_floats,) * 2,
                }
            )
            resident.inputs.admit(config, allow_deck_repetition=True)
            record_path = Path(directory) / f"leg-{leg}.jsonl"
            try:
                winner, elapsed, rows = play_search_leg(
                    EngineMatch(config).to_rust(),
                    spec,
                    leg,
                    seats,
                    heuristic,
                    evaluator,
                    space,
                    record_path,
                )
            except Exception as exc:
                raise ValueError(f"deal {deal.seed}, leg {leg}: {exc}") from exc
            record = record_path.read_bytes()
            records.append(record)
            decisions.extend(rows)
            for seat in (0, 1):
                score = 0.5 if winner is None else float(winner == (seat ^ (leg % 2)))
                plays.append(
                    {
                        "seat": seat,
                        "game": leg,
                        "deal": deal.seed,
                        "score": score,
                        "valid": True,
                        "game_seconds": elapsed,
                        "replay_sha256": sha256(record).hexdigest(),
                    }
                )
    return Result(
        tables={"plays": plays, "search_decisions": decisions},
        blobs=records,
        execution={"inference": asdict(evaluator.execution)},
    )


def play_search_leg(
    setup: managym.GameSetup,
    spec: PairingSpec,
    leg: int,
    seats: tuple[tuple[Chooser, SearchArm] | None, ...],
    heuristic: managym.Heuristic | None,
    evaluator: Evaluator,
    space: ObservationSpace,
    record: Path,
) -> tuple[int | None, float, list[Row]]:
    options = dict(
        decision_memory=space.config.max_decision_records > 0,
        decision_memory_include_own=space.config.decision_memory_include_own,
    )
    env = managym.Env(seed=spec.deal, skip_trivial=True, **options)
    decisions: list[Row] = []
    counts = [0, 0]
    started = perf_counter()
    if heuristic is not None:
        heuristic.reset()
    with closing(
        ScalarCapture(
            spec.deal, games_path=record, failure_directory=record.parent, **options
        )
    ) as capture:
        obs, _ = capture.reset(env, setup)
        predict_root(
            evaluator, space.layout, obs
        )  # Warm the resident root outside the clock.
        with capture.guard():
            for revision in range(spec.max_commands):
                clock = perf_counter()
                frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
                actor = frame.actor
                seat = actor ^ (leg % 2)
                if len(frame.offers) < 2:
                    raise ValueError(
                        "native trivial-decision skipping returned a forced decision"
                    )
                seed = int(
                    np.random.SeedSequence(
                        [spec.deal, actor, counts[actor]]
                    ).generate_state(1, dtype=np.uint64)[0]
                )
                counts[actor] += 1
                deadline = min(clock + 120, started + spec.game_seconds)
                seated = seats[seat]
                if seated is None:
                    assert heuristic is not None
                    choice = SearchChoice(heuristic.select_action(obs), "heuristic")
                else:
                    choose, arm = seated
                    prior, _ = predict_root(evaluator, space.layout, obs)
                    ctx = decision_context(
                        env, frame, evaluator, space.layout, prior, seed, deadline
                    )
                    choice = choose(ctx, arm)
                if not 0 <= choice.action < len(frame.offers):
                    raise ValueError(
                        f"chooser returned illegal offer index {choice.action}"
                    )
                offer = frame.offers[choice.action]
                check_deadline(deadline)
                decisions.append(
                    {
                        "seat": seat,
                        "game": leg,
                        "revision": revision,
                        "seconds": perf_counter() - clock,
                        **asdict(choice),
                    }
                )
                command = Command(
                    f"search-{revision}", frame.revision, int(offer["id"])
                )
                _, obs, _, ended, truncated, _ = capture.command(
                    env, command.to_json(), transition_only=False
                )
                if truncated:
                    raise ValueError("game truncated")
                if ended:
                    break
            else:
                raise ValueError("game exceeded the Command limit")
    replay = walk(read_record(record))
    for _decision in replay:
        pass
    if (
        replay.stop is None
        or replay.stop.status != "complete"
        or replay.stop.winner != env.winner_index()
    ):
        raise ValueError(f"Command replay failed: {replay.stop}")
    return replay.stop.winner, perf_counter() - started, decisions


@dataclass(frozen=True)
class SearchDeployment:
    name: str
    checkpoint: CheckpointRef
    precision: EvalPrecision
    device: Literal["cpu", "mlx", "cuda"]
    workers: int = 1


def search_environment(*, extra_sources: Sequence[Path] = ()) -> Environment:
    paths = {
        Path(__file__).resolve(),
        *scoring_sources(),
        *(p.resolve() for p in extra_sources),
    }
    return Environment(
        name=ARENA,
        files=source_bundle_sha256(paths),
        config={
            "pools": corpus_input().sha256,
            "decklists": "open",
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
        },
    )


def search_eval_jobs(
    *,
    deployment: SearchDeployment,
    environment: Environment,
    play: Callable[[Match[SearchDeal]], Result],
    arms: Sequence[SearchArm],
    panel: Literal["screen", "confirm"],
    opponent: SearchArm | None = RAW,
    pass_id: str = "initial",
    positions: Sequence[int] | None = None,
    max_hours: float = 1,
    max_usd: Decimal | None = None,
) -> list[EvalJob]:
    panel_positions = SCREEN if panel == "screen" else CONFIRM
    positions = tuple(panel_positions if positions is None else positions)
    if (
        not positions
        or len(set(positions)) != len(positions)
        or any(i not in panel_positions for i in positions)
    ):
        raise ValueError(f"positions must be distinct deals on the {panel} panel")

    def player(arm: SearchArm) -> CheckpointPlayer:
        return CheckpointPlayer(
            name=arm.algorithm,
            checkpoint=deployment.checkpoint,
            config=arm.model_dump(mode="json"),
        )

    rival = (
        trophy_heuristic(HEURISTIC_VERSION) if opponent is None else player(opponent)
    )
    execution = {
        "device": deployment.device,
        "workers": deployment.workers,
        "precision": deployment.precision,
    }
    environment = environment.model_copy(
        update={"config": {**environment.config, "execution": execution}}
    )
    extras = (
        ("artifacts", "evaluation", "mlx")
        if deployment.device == "mlx"
        else ("artifacts", "evaluation")
    )
    return [
        EvalJob(
            play=play,
            workers=deployment.workers,
            tournament=Benchmark(
                name=f"{deployment.name}-{panel}-{pass_id}-{arm.algorithm}-vs-{rival.name}",
                environment=environment,
                seatings=tuple(
                    Seating(
                        name=f"{pass_id}-deal-{index}",
                        players=(player(arm), rival),
                        config=SearchDeal(
                            **held_out_deal(index, deployment.precision).model_dump(),
                            pass_id=pass_id,
                        ).model_dump(mode="json"),
                        games=1,
                    )
                    for index in positions
                ),
            ),
            inputs=(corpus_input(),),
            environment=(
                Variable(name="MANABOT_EVAL_DEVICE", value=deployment.device),
            ),
            setup=machine_setup("".join(f" --extra {extra}" for extra in extras)),
            extras=extras,
            max_hours=max_hours,
            max_usd=max_usd,
            max_attempts=1,
        )
        for arm in arms
    ]


@dataclass(frozen=True)
class Timing:
    mean: float
    median: float
    p95: float

    @classmethod
    def measure(cls, seconds: Sequence[float]) -> "Timing":
        median, p95 = np.quantile(seconds, (0.5, 0.95))
        return cls(float(np.mean(seconds)), float(median), float(p95))

    def meets(self, target: float) -> bool:
        return 0.90 * target <= self.mean <= 1.10 * target and self.p95 <= 1.25 * target


@dataclass(frozen=True)
class BudgetTiming:
    budget: int
    timing: Timing


@dataclass(frozen=True)
class Calibration:
    closest: BudgetTiming
    next_budget: int | None
    reason: str


def calibrate_budget(
    history: Sequence[BudgetTiming],
    *,
    raw_seconds: float,
    target: float,
    minimum: int = 1,
) -> Calibration:
    """Propose a screen-only budget from the most recent measured integer."""
    current = history[-1]
    closest = min(history, key=lambda row: abs(row.timing.mean - target))
    elapsed = current.timing.mean
    if 0.90 * target <= elapsed <= 1.10 * target:
        return Calibration(closest, None, "in-band")
    if current.budget == minimum and elapsed > target:
        return Calibration(closest, None, "floor-too-slow")
    scale = (target - raw_seconds) / max(elapsed - raw_seconds, 1e-9)
    proposed = max(minimum, round(current.budget * min(4.0, max(0.25, scale))))
    if proposed == current.budget or (
        len(history) > 1 and proposed == history[-2].budget
    ):
        return Calibration(closest, None, "repeated-integer")
    return Calibration(closest, proposed, "measure-on-screen")


@dataclass(frozen=True)
class DealResult:
    seed: int
    run: str | None = None
    score: float | None = None
    missing: str | None = None
    times: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())


def search_results(db: "DuckDBPyConnection", job: EvalJob) -> list[DealResult]:
    """Join from the exact declared match keys and exclude partial replay blocks."""
    scheduled = {
        match.key: SearchDeal.model_validate(match.config).seed
        for seating in job.tournament.seatings
        for match in seating.matches()
    }
    deliveries = db.execute(
        """
        select m.match, m.run, m.state, m.error
        from matches m join runs r using (run)
        where r.environment = ? and m.match = any(?)
          and (m.newest = 1 or m.state = 'failed')
        qualify row_number() over (partition by m.match
                order by (m.state = 'done') desc, m.wall_ms desc, m.run desc) = 1
    """,
        [job.tournament.environment.identity, list(scheduled)],
    ).fetchall()
    by_match = {key: (run, state, error) for key, run, state, error in deliveries}
    tables = {row[0] for row in db.execute("show tables").fetchall()}
    measured: dict[tuple[str, str], tuple[float, list[float], list[float]]] = {}
    if {"plays", "search_decisions"} <= tables:
        measured = {
            (run, key): (score, first, second)
            for run, key, score, first, second in db.execute(
                """
                with complete as (
                    select p.run, p.match, avg(p.score) as score
                    from plays p join matches m using (run, match) join runs r using (run)
                    where r.environment = ? and p.match = any(?) and m.newest = 1 and p.seat = 0
                    group by p.run, p.match
                    having count(*) = 4 and count(distinct p.game) filter (
                        where p.game between 0 and 3 and p.valid and p.score in (0, 0.5, 1)
                    ) = 4
                )
                select c.run, c.match, c.score,
                    list(d.seconds) filter (where d.seat = 0), list(d.seconds) filter (where d.seat = 1)
                from complete c join search_decisions d using (run, match)
                group by c.run, c.match, c.score
                having count(distinct d.game) filter (where d.seat = 0 and d.game between 0 and 3) = 4
                   and count(distinct d.game) filter (where d.seat = 1 and d.game between 0 and 3) = 4
            """,
                [job.tournament.environment.identity, list(scheduled)],
            ).fetchall()
        }
    results = []
    for key, seed in scheduled.items():
        run, state, error = by_match.get(key, (None, None, None))
        row = measured.get((run, key))
        if row is None:
            reason = error or {
                None: "no delivery",
                "done": "incomplete replay or timing rows",
            }.get(state, state)
            results.append(DealResult(seed, run, missing=reason))
        else:
            score, first, second = row
            results.append(
                DealResult(seed, run, score, times=(tuple(first), tuple(second)))
            )
    return results


def score_interval(
    deals: Sequence[DealResult], control: Sequence[DealResult] | None = None
) -> RateInterval | None:
    """Bootstrap direct scores or differences on common complete deal seeds."""
    scores = {deal.seed: deal.score for deal in deals if deal.score is not None}
    if control is not None:
        scores = {
            deal.seed: scores[deal.seed] - deal.score
            for deal in control
            if deal.score is not None and deal.seed in scores
        }
    if not scores:
        return None
    means = [scores[seed] for seed in sorted(scores)]
    draws = np.random.default_rng(738).integers(len(means), size=(2000, len(means)))
    return bootstrap_mean_interval(means, draws)
