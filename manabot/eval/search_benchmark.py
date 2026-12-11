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
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    TournamentRun,
    assemble,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob
from etude.spec import Input, Resources, Variable
import numpy as np
from pydantic import Field, JsonValue

from manabot.env.match import Match as EngineMatch
from manabot.eval.agent_loader import peak_cuda_reserved_bytes, select_device
from manabot.eval.agents import PolicyCache, resident_policies
from manabot.eval.batch_play import peak_rss_bytes
from manabot.eval.pairing import PARTICIPANTS, Leg, PairingSpec, pairing_legs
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
from manabot.policy.game_input import (
    PolicySpace,
    decision_settings,
    game_input,
    rollout_format,
)
from manabot.policy.inference import Evaluator
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.heuristic import HEURISTIC_VERSION, require_heuristic_version
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.decision_bucket import (
    SEARCH_GATES,
    DecisionBucket,
    classify_decision,
)
from manabot.sim.search.flat_mirror import (
    ROOT_FLOOR,
    SearchChoice as SearchChoice,
    flat_mirror,
)
from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.decision import Command, DecisionFrame
from managym.recording import ScalarCapture, read_record
from managym.replay import walk
from managym.search import (
    DecisionFormat,
    DecisionRows,
    FloatArray,
    PhysicalSearchWorld,
    RolloutValues,
    Root,
    physical_search_worlds,
    policy_probabilities,
    restrict_prior,
    rollout_values,
    sample_search_target,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

ARENA = "tla-search-benchmark"
SCREEN = range(192, 208)
CONFIRM = range(208, 272)
RESERVE = range(380, 436)
CHOICE_SECONDS = 120
HISTORICAL_TIMING = "placement unverified (historical evidence)"
UNVERIFIED_ALLOCATION = "placement unverified (no matching Etude allocation)"


class SearchArm(StrictModel):
    algorithm: str = Field(min_length=1)
    budget: int | None = Field(default=None, gt=0)
    params: dict[str, JsonValue] = Field(default_factory=dict)

    def positive_int(self, name: str, default: int) -> int:
        value = self.params.get(name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    def positive_float(self, name: str, default: float) -> float:
        value = self.params.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a positive finite number")
        number = float(value)
        if not isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a positive finite number")
        return number


@dataclass(frozen=True)
class DecisionContext:
    evaluator: Evaluator
    layout: managym.ObservationLayout | DecisionFormat
    actor: int
    prior: FloatArray
    offers: tuple[Mapping[str, JsonValue], ...]
    seed: int
    deadline: float
    draw_worlds: Callable[[int], Sequence[PhysicalSearchWorld]]
    action_overflow: str
    threads: int
    bucket: DecisionBucket | None = None

    def check_deadline(self) -> None:
        check_deadline(self.deadline)

    def forward(
        self, batch: managym.ObservationBatch | DecisionRows
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.evaluator.forward(self.evaluator.prepare(batch))

    def rollout_values(
        self, roots: Sequence[Root], *, depth: int
    ) -> list[RolloutValues]:
        return rollout_values(
            roots,
            self.forward,
            self.layout,
            depth=depth,
            action_overflow=self.action_overflow,
            threads=self.threads,
            check=self.check_deadline,
        )


type Chooser = Callable[[DecisionContext, SearchArm], SearchChoice]
RAW = SearchArm(algorithm="raw")
# Pin the measured u1868 reference independently of flat mirror defaults.
END_OF_TURN_SEARCH = SearchArm(
    algorithm="flat_mirror",
    params={
        "beta": 0.05,
        "worlds": 32,
        "turns": 1,
        "depth": 48,
        "gate": "all",
        "rollout_mana_payment": "manual",
    },
)
STANDARD_ANCHORS = (RAW, None)  # None seats the versioned native trophy heuristic.


def raw_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    if arm.params.get("greedy", False) is True:
        return SearchChoice(int(ctx.prior.argmax()), "raw-greedy")
    return SearchChoice(sample_search_target(ctx.prior, seed=ctx.seed), "raw")


def gate_skips(ctx: DecisionContext, gate: JsonValue) -> bool:
    if not isinstance(gate, str) or gate not in SEARCH_GATES:
        raise ValueError(f"unknown selective search gate: {gate!r}")
    if gate == "all":
        return False
    if ctx.bucket is None:
        raise ValueError(f"{gate} requires a decision bucket")
    return not SEARCH_GATES[gate](ctx.bucket)


def flat_mirror_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    """Run floor-gated flat mirror search with the arm's allocation and cutoff."""
    mana_payment = arm.params.get("rollout_mana_payment", "auto")
    if mana_payment is not None and mana_payment not in ("auto", "manual"):
        raise ValueError("rollout_mana_payment must be 'auto' or 'manual'")
    worlds = arm.positive_int("worlds", 32) if "worlds" in arm.params else None
    if worlds is not None and arm.budget is not None:
        raise ValueError(
            "set only one of budget (total rollouts) and worlds (per offer)"
        )
    if gate_skips(ctx, arm.params.get("gate", "no_mana_payment")):
        return SearchChoice(
            sample_search_target(ctx.prior, seed=ctx.seed), "gate-skip", skipped=True
        )
    turn_limit = None
    if "turns" in arm.params:
        if ctx.bucket is None:
            raise ValueError("turn-boundary search requires a decision bucket")
        turn_limit = ctx.bucket.turn_number + arm.positive_int("turns", 1)
    return flat_mirror(
        ctx.prior,
        ctx.draw_worlds,
        ctx.forward,
        ctx.layout,
        gate="floor",
        root_floor=ROOT_FLOOR,
        budget=(arm.budget or 32) if worlds is None else None,
        worlds=worlds,
        depth=arm.positive_int("depth", 12),
        seed=ctx.seed,
        threads=ctx.threads,
        action_overflow=ctx.action_overflow,
        beta=arm.positive_float("beta", 0.02),
        check=ctx.check_deadline,
        turn_limit=turn_limit,
        rollout_mana_payment=mana_payment,
    )


def mirror_tree_choice(ctx: DecisionContext, arm: SearchArm) -> SearchChoice:
    if gate_skips(ctx, arm.params.get("gate", "all")):
        return SearchChoice(
            sample_search_target(ctx.prior, seed=ctx.seed), "gate-skip", skipped=True
        )
    if arm.params.get("confidence_skip") is True and ctx.prior.max() >= 0.98:
        return SearchChoice(int(ctx.prior.argmax()), "confidence-skip", skipped=True)
    worlds = [
        world.snapshot for world in ctx.draw_worlds(arm.positive_int("worlds", 2))
    ]

    def evaluate(
        batch: managym.ObservationBatch | DecisionRows,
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
        action_overflow=ctx.action_overflow,
        threads=ctx.threads,
        beta=arm.positive_float("beta", 0.02),
    )
    return SearchChoice(
        sample_search_target(tree.policy, seed=ctx.seed),
        "search",
        len(worlds) * len(ctx.prior),
        tree.deepest_ply,
        tree.commands,
        tree.mean_leaf_ply,
        tree.truncated_decisions,
    )


BUILT_IN_CHOOSERS: Mapping[str, Chooser] = {
    "raw": raw_choice,
    "flat_mirror": flat_mirror_choice,
    "mirror_tree": mirror_tree_choice,
}


class SearchDeadline(TimeoutError):
    def __init__(self, now: float) -> None:
        self.now = now
        super().__init__("search deadline exceeded")

    def evidence(
        self,
        *,
        revision: int,
        arm: str,
        choice_started: float,
        leg_started: float,
        leg_seconds: float,
        limit: Literal["choice", "leg"],
        chosen_at: float | None = None,
    ) -> str:
        seconds = CHOICE_SECONDS if limit == "choice" else leg_seconds
        choice_elapsed = (self.now if chosen_at is None else chosen_at) - choice_started
        return (
            f"{limit} deadline ({seconds:g} s) exceeded at revision {revision}, "
            f"arm {arm}, choice elapsed {choice_elapsed:.3f} s, "
            f"leg elapsed {self.now - leg_started:.3f} s"
        )


def check_deadline(deadline: float) -> float:
    now = perf_counter()
    if now >= deadline:
        raise SearchDeadline(now)
    return now


def predict_root(
    evaluator: Evaluator,
    layout: managym.ObservationLayout | DecisionFormat,
    obs: managym.Observation,
    action_overflow: str = "error",
    *,
    env: managym.Env | None = None,
) -> tuple[FloatArray, float]:
    """The checkpoint's prior at `obs`. A `DecisionFormat` reads the live `env`."""
    batch: managym.ObservationBatch | DecisionRows
    if isinstance(layout, managym.ObservationLayout):
        batch = managym.encode_observation_batch([obs], layout, action_overflow)
    elif env is None:
        raise ValueError("this policy input requires the live decision")
    else:
        batch = layout.encode(env)
    logits, values = evaluator.forward(evaluator.prepare(batch))
    (prior,) = policy_probabilities(logits, batch.action_counts)
    if np.any(prior <= 0):
        raise ValueError("checkpoint cannot represent every retained root offer")
    return prior, float(values[0])


def decision_context(
    env: managym.Env,
    frame: DecisionFrame,
    evaluator: Evaluator,
    layout: managym.ObservationLayout | DecisionFormat,
    prior: FloatArray,
    seed: int,
    deadline: float,
    action_overflow: str = "error",
    threads: int = 1,
    bucket: DecisionBucket | None = None,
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
        evaluator,
        layout,
        frame.actor,
        prior,
        frame.offers[: len(prior)],
        seed,
        deadline,
        draw_worlds,
        action_overflow,
        threads,
        bucket,
    )


class SearchExecution(StrictModel):
    placement: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    threads: int = Field(gt=0, strict=True)


class SearchDeal(Deal):
    # Etude keys include conditions. Changing a timing pass must not change its deals.
    pass_id: str
    search_execution: SearchExecution | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def search_pairing(
    deal: SearchDeal, *, corpus: Input | None = None, path: Path | None = None
) -> PairingSpec:
    source = corpus or corpus_input()
    spec = held_out_pairing(deal, path or corpus_path(), source.sha256, arena=ARENA)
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
    started_ms = time_ns() // 1_000_000
    deal = SearchDeal.model_validate(match.config)
    execution = deal.search_execution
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
    space = resident.inputs.space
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
    arms = dict(zip(PARTICIPANTS, (candidate, rival), strict=True))
    seats = {
        name: (choosers[arm.algorithm], arm) if arm is not None else None
        for name, arm in arms.items()
    }
    settings = {name: game.settings for name, arm in arms.items() if arm is not None}
    with TemporaryDirectory(prefix="search-deal-") as directory:
        for leg in pairing_legs(match, spec, settings):
            resident.inputs.admit(leg.setup, allow_deck_repetition=True)
            record_path = Path(directory) / f"leg-{leg.index}.jsonl"
            try:
                winner, elapsed, rows = play_search_leg(
                    spec,
                    leg,
                    seats,
                    heuristic,
                    evaluator,
                    space,
                    record_path,
                    threads=execution.threads if execution else 8,
                )
            except Exception as exc:
                raise ValueError(f"deal {deal.seed}, leg {leg.index}: {exc}") from exc
            record = record_path.read_bytes()
            records.append(record)
            decisions.extend(rows)
            for game_seat, name in enumerate(leg.seat_players):
                score = 0.5 if winner is None else float(winner == game_seat)
                plays.append(
                    {
                        "seat": PARTICIPANTS.index(name),
                        "game": leg.index,
                        "game_seat": game_seat,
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
        execution={
            "inference": asdict(evaluator.execution),
            "search": {
                **(execution.model_dump(mode="json") if execution else {}),
                "attempt": os.environ.get("ETUDE_ATTEMPT"),
                "started_ms": started_ms,
                "peak_rss_bytes": peak_rss_bytes(),
                "peak_cuda_reserved_bytes": peak_cuda_reserved_bytes(
                    evaluator.execution.device
                ),
            },
        },
    )


def play_search_leg(
    spec: PairingSpec,
    leg: Leg,
    seats: Mapping[str, tuple[Chooser, SearchArm] | None],
    heuristic: managym.Heuristic | None,
    evaluator: Evaluator,
    space: PolicySpace,
    record: Path,
    *,
    threads: int,
) -> tuple[int | None, float, list[Row]]:
    inputs = game_input(space, seat_mana=True)
    options = dict(
        decision_memory=inputs.decision_memory,
        decision_memory_include_own=inputs.decision_memory_include_own,
    )
    env = managym.Env(seed=spec.deal, skip_trivial=True, **options)
    decisions: list[Row] = []
    counts = [0, 0]
    started = perf_counter()
    leg_deadline = started + spec.game_seconds
    if heuristic is not None:
        heuristic.reset()
    layout = rollout_format(space)
    overflow = decision_settings(space).action_overflow
    with closing(
        ScalarCapture(
            spec.deal, games_path=record, failure_directory=record.parent, **options
        )
    ) as capture:
        obs, _ = capture.reset(env, EngineMatch(leg.setup).to_rust())
        predict_root(
            evaluator, layout, obs, overflow, env=env
        )  # Warm the resident root outside the clock.
        with capture.guard():
            for revision in range(spec.max_commands):
                clock = perf_counter()
                frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
                actor = frame.actor
                participant = leg.seat_players[actor]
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
                choice_deadline = clock + CHOICE_SECONDS
                deadline = min(choice_deadline, leg_deadline)
                seated = seats[participant]
                arm_name = seated[1].algorithm if seated is not None else "heuristic"
                chosen_at: float | None = None
                try:
                    check_deadline(deadline)
                    prior = None
                    if seated is None:
                        assert heuristic is not None
                        bucket = classify_decision(obs)
                        choice = SearchChoice(heuristic.select_action(obs), "heuristic")
                        offers = frame.offers
                        root_cut = 0
                    else:
                        choose, arm = seated
                        prior, _ = predict_root(
                            evaluator, layout, obs, overflow, env=env
                        )
                        retained = len(prior)
                        if arm.algorithm == "flat_mirror":
                            _, actions = restrict_prior(prior, ROOT_FLOOR)
                            retained = len(actions)
                        bucket = classify_decision(
                            obs,
                            retained_offers=retained,
                            max_prior=float(prior.max()),
                        )
                        ctx = decision_context(
                            env,
                            frame,
                            evaluator,
                            layout,
                            prior,
                            seed,
                            deadline,
                            overflow,
                            threads,
                            bucket,
                        )
                        offers = ctx.offers
                        root_cut = int(len(offers) < len(frame.offers))
                        choice = choose(ctx, arm)
                    if not 0 <= choice.action < len(offers):
                        raise ValueError(
                            f"chooser returned illegal offer index {choice.action}"
                        )
                    offer = offers[choice.action]
                    chosen_at = check_deadline(deadline)
                    choice_row = asdict(choice)
                    evidence = choice_row.pop("evidence")
                    decisions.append(
                        {
                            "seat": PARTICIPANTS.index(participant),
                            "game": leg.index,
                            "revision": revision,
                            "offer_id": str(offer["id"]),
                            "seed": str(seed),
                            "seconds": chosen_at - clock,
                            **asdict(bucket),
                            **choice_row,
                            "evidence": json.dumps(evidence, allow_nan=False)
                            if evidence is not None
                            else None,
                            "raw_action": sample_search_target(prior, seed=seed)
                            if prior is not None
                            else None,
                            "greedy_action": int(prior.argmax())
                            if prior is not None
                            else None,
                            "root_truncated": root_cut,
                        }
                    )
                    command = Command(
                        f"search-{revision}", frame.revision, int(offer["id"])
                    )
                    _, obs, _, ended, truncated, _ = capture.command(
                        env, command.to_json(), transition_only=False
                    )
                    check_deadline(leg_deadline)
                except SearchDeadline as exc:
                    raise TimeoutError(
                        exc.evidence(
                            revision=frame.revision,
                            arm=f"{participant} ({arm_name})",
                            choice_started=clock,
                            leg_started=started,
                            leg_seconds=spec.game_seconds,
                            limit=(
                                "choice"
                                if chosen_at is None and choice_deadline < leg_deadline
                                else "leg"
                            ),
                            chosen_at=chosen_at,
                        )
                    ) from exc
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
    search_execution: SearchExecution = SearchExecution(placement="local", threads=1)
    workers: int = 1


def search_environment(
    *, extra_sources: Sequence[Path] = (), corpus: Input | None = None
) -> Environment:
    paths = {
        Path(__file__).resolve(),
        *scoring_sources(),
        *(p.resolve() for p in extra_sources),
    }
    return Environment(
        name=ARENA,
        files=source_bundle_sha256(paths),
        config={
            "pools": (corpus or corpus_input()).sha256,
            "decklists": "open",
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
        },
    )


def search_tournament_name(
    deployment: str,
    panel: str,
    pass_id: str,
    arm: SearchArm,
    opponent: SearchArm | None,
) -> str:
    rival = opponent.algorithm if opponent is not None else "heuristic"
    return f"{deployment}-{panel}-{pass_id}-{arm.algorithm}-vs-{rival}"


def search_eval_jobs(
    *,
    deployment: SearchDeployment,
    environment: Environment,
    play: Callable[[Match[SearchDeal]], Result],
    arms: Sequence[SearchArm],
    panel: Literal["screen", "confirm"],
    opponents: Sequence[SearchArm | None] = STANDARD_ANCHORS,
    pass_id: str = "initial",
    positions: Sequence[int] | None = None,
    eligible: range | None = None,
    deal: Callable[[int, EvalPrecision], Deal] = held_out_deal,
    corpus: Input | None = None,
    max_hours: float | None = 1,
    max_usd: Decimal | None = None,
    resources: Resources | None = None,
) -> list[EvalJob]:
    """Seat each arm against both standard anchors (skipping raw vs raw) unless opponents are specified."""
    default = SCREEN if panel == "screen" else CONFIRM
    if eligible is None:
        eligible = SCREEN if panel == "screen" else range(CONFIRM.start, RESERVE.stop)
    positions = tuple(default if positions is None else positions)
    if (
        not positions
        or len(set(positions)) != len(positions)
        or any(i not in eligible for i in positions)
    ):
        raise ValueError(f"positions must be distinct deals on the {panel} panel")

    def player(arm: SearchArm) -> CheckpointPlayer:
        return CheckpointPlayer(
            name=arm.algorithm,
            checkpoint=deployment.checkpoint,
            config=arm.model_dump(mode="json"),
        )

    using_anchors = tuple(opponents) == STANDARD_ANCHORS
    rivals = [
        (
            opponent,
            trophy_heuristic(HEURISTIC_VERSION)
            if opponent is None
            else player(opponent),
        )
        for opponent in opponents
    ]
    execution = {
        "device": deployment.device,
        "workers": deployment.workers,
        "precision": deployment.precision,
        **deployment.search_execution.model_dump(mode="json"),
    }
    variables = (Variable(name="MANABOT_EVAL_DEVICE", value=deployment.device),)
    if deployment.device == "cuda":
        execution["compiled"] = False
        variables += (
            Variable(name="MANABOT_TORCH_COMPILE", value="0"),
            Variable(name="OMP_NUM_THREADS", value="1"),
            Variable(name="MKL_NUM_THREADS", value="1"),
        )
    environment = environment.model_copy(
        update={"config": {**environment.config, "execution": execution}}
    )
    extras = (
        ("artifacts", "evaluation", "mlx")
        if deployment.device == "mlx"
        else ("artifacts", "evaluation")
    )
    deal_configs = [
        (
            index,
            SearchDeal(
                **deal(index, deployment.precision).model_dump(),
                pass_id=pass_id,
                search_execution=deployment.search_execution,
            ).model_dump(mode="json"),
        )
        for index in positions
    ]
    setup = machine_setup("".join(f" --extra {extra}" for extra in extras))
    inputs = (corpus or corpus_input(),)
    jobs: list[EvalJob] = []
    for arm in arms:
        candidate = player(arm)
        for opponent, rival in rivals:
            if using_anchors and arm == RAW and opponent == RAW:
                continue
            name = search_tournament_name(
                deployment.name, panel, pass_id, arm, opponent
            )
            jobs.append(
                EvalJob(
                    play=play,
                    workers=deployment.workers,
                    tournament=Benchmark(
                        name=name,
                        environment=environment,
                        seatings=tuple(
                            Seating(
                                name=f"{pass_id}-deal-{index}",
                                players=(candidate, rival),
                                config=config,
                                games=1,
                            )
                            for index, config in deal_configs
                        ),
                    ),
                    inputs=inputs,
                    # Etude groups equivalent worker environments into one machine job;
                    # naming the matchup gives each its own slot without changing match identity.
                    environment=(
                        *variables,
                        Variable(name="MANABOT_SEARCH_SHARD", value=name),
                    ),
                    setup=setup,
                    extras=extras,
                    max_hours=max_hours,
                    max_usd=max_usd,
                    max_attempts=1,
                    resources=resources,
                )
            )
    return jobs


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
class SearchWork:
    # Sums over candidate decisions. The report weights by the decision count.
    depth: float
    leaf_ply: float
    branches: float
    commands: float
    skips: int
    root_truncated: int
    simulated_truncated: int


@dataclass(frozen=True)
class DealResult:
    seed: int
    run: str | None = None
    score: float | None = None
    missing: str | None = None
    times: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())
    pools: tuple[int, int] | None = None
    work: SearchWork | None = None
    execution: dict[str, JsonValue] | None = None
    delivered_ms: int | None = None
    timing_issue: str | None = None
    original_failure: str | None = None

    @property
    def key(self) -> tuple[int, tuple[int, int] | None]:
        return self.seed, self.pools


@dataclass(frozen=True)
class SearchRun:
    name: str
    pass_id: str
    candidate: SearchArm
    opponent: SearchArm | Code
    checkpoint: CheckpointRef
    environment: Environment
    deals: tuple[DealResult, ...]

    @property
    def timing_fingerprint(self) -> str | None:
        complete = [deal for deal in self.deals if deal.score is not None]
        if not complete or any(
            deal.timing_issue or not deal.execution for deal in complete
        ):
            return None
        fingerprints = {
            json.dumps(deal.execution.get("inference"), sort_keys=True)
            for deal in complete
        }
        (fingerprint,) = fingerprints if len(fingerprints) == 1 else (None,)
        return fingerprint if fingerprint != "null" else None


def timing_issue(
    environment: Environment,
    deal: SearchDeal,
    execution: Mapping[str, JsonValue],
    launch: str | None,
    allocations: Mapping[tuple[str, str], str],
) -> str | None:
    scheduled = environment.config.get("execution")
    if not isinstance(scheduled, dict) or "placement" not in scheduled:
        return HISTORICAL_TIMING
    placement, threads = scheduled["placement"], scheduled.get("threads")
    if (
        deal.search_execution is None
        or deal.search_execution.placement != placement
        or deal.search_execution.threads != threads
    ):
        return "match placement or native threads do not match the held environment"
    search = execution.get("search")
    if not isinstance(search, dict):
        return "missing worker search execution"
    if search.get("placement") != placement or search.get("threads") != threads:
        return "worker placement or native threads do not match the held environment"
    inference = execution.get("inference")
    if (
        not isinstance(inference, dict)
        or not inference.get("backend")
        or not isinstance(inference.get("layout"), dict)
        or type(inference.get("compiled")) is not bool
        or any(
            inference.get(key) != scheduled.get(key) for key in ("device", "precision")
        )
    ):
        return "missing or incompatible worker inference execution"
    if "compiled" in scheduled and inference["compiled"] != scheduled["compiled"]:
        return "worker compilation mode does not match the held environment"
    attempt = search.get("attempt")
    if placement == "local" and attempt is None:
        return None
    if (
        not launch
        or not isinstance(attempt, str)
        or (launch, attempt) not in allocations
    ):
        return UNVERIFIED_ALLOCATION
    if allocations[launch, attempt] != placement:
        return f"Etude allocation {allocations[launch, attempt]} does not match held placement {placement}"
    return None


@dataclass(frozen=True)
class SearchDeliverySource:
    name: str
    db: "DuckDBPyConnection"
    member: str | None = None
    launch: str | None = None


@dataclass(frozen=True)
class _Delivery:
    state: str | None = None
    error: str | None = None
    execution: str | None = None
    wall_ms: int | None = None


@dataclass(frozen=True)
class _MeasuredDeal:
    score: float
    times: tuple[tuple[float, ...], tuple[float, ...]]
    work: SearchWork


def delivery_rows(
    db: "DuckDBPyConnection",
    aliases: Mapping[str, str],
    environment: Environment,
    keys: Sequence[str],
) -> tuple[dict[tuple[str, str], _Delivery], dict[tuple[str, str], _MeasuredDeal]]:
    alias_keys = list(aliases)
    filters = [alias_keys, alias_keys, environment.identity, list(keys)]
    deliveries = db.execute(
        """
        select m.run, r.name, m.match, m.state, m.error, m.execution, m.wall_ms
        from matches m join runs r using (run)
        where (m.run = any(?) or r.name = any(?)) and r.environment = ? and m.match = any(?)
        order by m.wall_ms asc, m.run asc
        """,
        filters,
    ).fetchall()
    by_match = {
        (aliases[run] if run in aliases else aliases[name], key): _Delivery(
            state, error, execution, wall
        )
        for run, name, key, state, error, execution, wall in deliveries
    }
    tables = {row[0] for row in db.execute("show tables").fetchall()}
    measured: dict[tuple[str, str], _MeasuredDeal] = {}
    if {"plays", "search_decisions"} <= tables:
        decision_columns = {
            row[1]
            for row in db.execute("pragma table_info('search_decisions')").fetchall()
        }
        plays_columns = {
            row[1] for row in db.execute("pragma table_info('plays')").fetchall()
        }
        if "replay_sha256" in plays_columns:
            legacy_skip = (
                "(ends_with(d.reason, 'skip') or d.reason = 'single-retained')"
            )
            skip = (
                f"coalesce(d.skipped, {legacy_skip})"
                if "skipped" in decision_columns
                else legacy_skip
            )
            cutoffs = ", ".join(
                f"coalesce(sum(d.{column}) filter (where d.seat = 0), 0)"
                if column in decision_columns
                else "0"
                for column in ("root_truncated", "truncated_decisions")
            )
            measured = {
                (aliases[run] if run in aliases else aliases[name], key): _MeasuredDeal(
                    score,
                    (tuple(first), tuple(second)),
                    SearchWork(*work),
                )
                for run, name, key, score, first, second, *work in db.execute(
                    f"""
                    with complete as (
                        select p.run, r.name as run_name, p.match, avg(p.score) as score
                        from plays p join matches m using (run, match) join runs r using (run)
                        join blobs b on (b.run, b.match, b.sha256) = (p.run, p.match, p.replay_sha256)
                        where (p.run = any(?) or r.name = any(?)) and r.environment = ? and p.match = any(?)
                          and m.state = 'done' and p.seat = 0
                        group by p.run, r.name, p.match
                        having count(*) = 4 and count(distinct p.game) filter (
                            where p.game between 0 and 3 and p.valid and p.score in (0, 0.5, 1)
                        ) = 4
                    )
                    select c.run, c.run_name, c.match, c.score,
                        list(d.seconds) filter (where d.seat = 0),
                        list(d.seconds) filter (where d.seat = 1),
                        sum(d.depth) filter (where d.seat = 0),
                        sum(d.mean_leaf_ply) filter (where d.seat = 0),
                        sum(d.root_branches) filter (where d.seat = 0),
                        sum(d.commands) filter (where d.seat = 0),
                        count(*) filter (
                            where d.seat = 0 and {skip}
                        ),
                        {cutoffs}
                    from complete c join search_decisions d using (run, match)
                    group by c.run, c.run_name, c.match, c.score
                    having count(distinct d.game) filter (where d.seat = 0 and d.game between 0 and 3) = 4
                       and count(distinct d.game) filter (where d.seat = 1 and d.game between 0 and 3) = 4
                    """,
                    filters,
                ).fetchall()
            }
    return by_match, measured


def search_results(
    held: TournamentRun,
    sources: Sequence[SearchDeliverySource],
    *,
    allocations: Mapping[tuple[str, str], str] = {},
) -> SearchRun:
    """Read the held schedule, filling gaps only from named, matching replays."""
    run = sources[0].name
    matches = {call.match.key: call.match for call in assemble([held]).schedule()}
    environment = held.tournament.environment
    configurations = {
        key: SearchDeal.model_validate(match.config) for key, match in matches.items()
    }
    (pass_id,) = {deal.pass_id for deal in configurations.values()}
    candidate, opponent = next(iter(matches.values())).players
    if any(tuple(match.players) != (candidate, opponent) for match in matches.values()):
        raise ValueError(f"{run}: expected the same arms across the held tournament")
    if not isinstance(candidate, CheckpointPlayer):
        raise ValueError(f"{run}: search tournament needs a checkpoint candidate")
    grouped: dict[DuckDBPyConnection, dict[str, str]] = {}
    for source in sources:
        grouped.setdefault(source.db, {})[source.member or source.name] = source.name
    by_match: dict[tuple[str, str], _Delivery] = {}
    measured: dict[tuple[str, str], _MeasuredDeal] = {}
    for db, aliases in grouped.items():
        delivered, complete = delivery_rows(db, aliases, environment, tuple(matches))
        by_match.update(delivered)
        measured.update(complete)
    results = []
    for key, deal in configurations.items():
        failures = []
        unverified = None
        for source in sources:
            attempt = source.name
            delivered = by_match.get((attempt, key), _Delivery())
            execution = json.loads(delivered.execution) if delivered.execution else None
            row = measured.get((attempt, key))
            issue = (
                timing_issue(
                    environment,
                    deal,
                    execution or {},
                    source.launch,
                    allocations,
                )
                if row is not None
                else None
            )
            reason = delivered.error or {
                None: "no delivery",
                "done": "incomplete replay or timing rows",
            }.get(delivered.state, delivered.state)
            original_unverified = attempt == run and issue in (
                HISTORICAL_TIMING,
                UNVERIFIED_ALLOCATION,
            )
            if row is None or (issue and not original_unverified):
                if delivered.state is not None or attempt == run:
                    failures.append(
                        f"{attempt}: {issue or reason}"
                        if attempt != run
                        else issue or reason
                    )
                continue
            deal_result = DealResult(
                seed=deal.seed,
                run=attempt,
                score=row.score,
                times=row.times,
                pools=(deal.first, deal.second),
                work=row.work,
                execution=execution,
                delivered_ms=delivered.wall_ms,
                timing_issue=issue,
                original_failure=failures[0] if attempt != run else None,
            )
            if original_unverified:
                unverified = deal_result
                failures.append(issue)
                continue
            results.append(deal_result)
            break
        else:
            results.append(
                unverified
                or DealResult(
                    seed=deal.seed,
                    run=run if (run, key) in by_match else None,
                    missing="; ".join(failures),
                    pools=(deal.first, deal.second),
                    delivered_ms=by_match.get((run, key), _Delivery()).wall_ms,
                )
            )
    return SearchRun(
        held.tournament.name,
        pass_id,
        SearchArm.model_validate(candidate.config),
        SearchArm.model_validate(opponent.config)
        if isinstance(opponent, CheckpointPlayer)
        else opponent,
        candidate.checkpoint,
        environment,
        tuple(results),
    )


def score_interval(
    deals: Sequence[DealResult], control: Sequence[DealResult] | None = None
) -> RateInterval | None:
    """Bootstrap direct scores or differences on common complete deal seeds."""
    scores = {deal.key: deal.score for deal in deals if deal.score is not None}
    if control is not None:
        scores = {
            deal.key: scores[deal.key] - deal.score
            for deal in control
            if deal.score is not None and deal.key in scores
        }
    if not scores:
        return None
    means = [scores[key] for key in sorted(scores)]
    draws = np.random.default_rng(738).integers(len(means), size=(2000, len(means)))
    return bootstrap_mean_interval(means, draws)
