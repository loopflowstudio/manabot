"""Vectorized match runner over one native `RecordedVectorEnv`.

`play_pairings` steps up to `slots` paired-deal legs concurrently. V11-only
vectors use fused step-and-encode. A vector with Scene encodes each live
decision for the acting policy after stepping. In each round, every active slot
needing the same checkpoint and precision is gathered into one `Prepared` input
for one synchronous forward. The native engine settles built-in opponents between
checkpoint choices, while registered code seats choose from detached native
observations. Search seats use the same initial forward and pool their sampled
worlds at each rollout ply. Finished or failed legs free their slot for backfill via
seeded `SlotLoad.fresh(..., seed=)`. Each finished game's `LegContext` goes
into its in-memory record; replay workers settle a deal's records
(`pairing.settle_leg`) into its Etude result while the runner continues
stepping other matches. Nothing touches disk unless a leg fails or game logs
are kept.

This module is Torch-free (`tests/test_package_boundaries.py`).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Collection, Generator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from time import monotonic
import traceback
from typing import Any

from etude.errors import RetryRequested
from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result
import numpy as np
from pydantic_core import to_jsonable_python

from manabot.env.decision_settings import DecisionSettings
from manabot.env.failures import PolicyActionCutoffs, RecordedVectorEnv
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import step_buffers
from manabot.eval.agents import (
    CodeSeat,
    ForwardError,
    NativeHeuristic,
    PolicyCache,
    PolicyKey,
    ResidentPolicy,
    Sampler,
    UnadmittedPolicyRows,
    checked_logits,
    checkpoint_digest,
    checkpoint_sampler,
    code_seat,
)
from manabot.eval.pairing import (
    PARTICIPANTS,
    Leg,
    PairingSpec,
    SettledLeg,
    admit_pairing,
    leg_directory,
    pairing_legs,
    pairing_result,
    settle_leg,
)
from manabot.eval.search_seat import SearchRequest, prepare_search, search_actions
from manabot.infra.provenance import arena_source_sha256, runtime_fingerprints
from manabot.policy.game_input import (
    GamePolicyInput,
    VectorDecisions,
    decision_settings,
    game_input,
)
from manabot.policy.inference import InferenceExecution
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.sim.agent import GameChoice
from manabot.sim.card_evidence import LegContext
from manabot.sim.search.local_update import local_search_seed
import managym
from managym import AgentError
from managym.recording import GameEnd, GameRecord
from managym.search import Root, SearchError, policy_probabilities, restrict_prior


@dataclass(frozen=True)
class CodeDecisionEnv:
    """The code player's observation and, on demand, a detached search root."""

    last_raw_obs: managym.Observation
    vector: RecordedVectorEnv
    slot: int

    @property
    def _engine(self) -> managym.Env:
        mask = [i == self.slot for i in range(len(self.vector.games))]
        root = self.vector.snapshot_slots(mask)[self.slot]
        assert root is not None
        return root.restore()


@dataclass(frozen=True)
class DecisionIdentity:
    """The runner's identity and sampling coordinates for one decision."""

    actor: int
    revision: int
    player_id: str
    player_seed: int
    ordinal: int

    @classmethod
    def for_actor(
        cls, leg: Leg, actor: int, revision: int, counts: dict[str, int]
    ) -> DecisionIdentity:
        player = leg.seat_players[actor]
        return cls(actor, revision, player, leg.player_seeds[player], counts[player])

    @property
    def policy_seed(self) -> int:
        return (self.player_seed + self.ordinal) % (2**63)

    def evidence(self, elapsed: float) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "revision": self.revision,
            "player_id": self.player_id,
            "player_seed": self.player_seed,
            "player_decision_ordinal": self.ordinal,
            "policy_rng_seed": self.policy_seed,
            "latency_seconds": elapsed,
        }


@dataclass(frozen=True)
class LegFailure:
    """Why the runner voided a leg; `reason` is the stored `termination_reason`."""

    reason: str
    message: str
    player: str | None = None
    error_class: str | None = None
    trace: str | None = None


TRUNCATED = LegFailure("truncated", "environment or observation truncated")


@dataclass
class PendingLeg[M: Match]:
    active_match: ActiveMatch[M]
    leg: Leg
    native_setup: managym.GameSetup
    player_policies: tuple[str, str]
    choosers: dict[str, Sampler | GameChoice]
    runtime_identities: dict[str, Any]


@dataclass(eq=False)
class ActiveMatch[M: Match]:
    match: M
    spec: PairingSpec
    retain: Path | None
    keys: frozenset[PolicyKey]
    space: GamePolicyInput
    inference: dict[str, InferenceExecution] = field(default_factory=dict)
    records: list[tuple[Leg, GameRecord]] = field(default_factory=list)


@dataclass
class SlotState[M: Match]:
    slot: int
    pending: PendingLeg[M]
    gameplay_started: float
    decision_counts: dict[str, int]
    cutoffs: PolicyActionCutoffs = field(default_factory=PolicyActionCutoffs)
    failure: LegFailure | None = None

    @property
    def revision(self) -> int:
        return sum(self.decision_counts.values())


def is_game_error(error: BaseException) -> bool:
    """Whether an error invalidates one game instead of ending the process.

    Only native failures are game outcomes. Policy, configuration and Python
    programming errors must reach the caller. A native panic arrives as
    PyO3's `PanicException`, a `BaseException`.
    """
    return isinstance(error, AgentError) or type(error).__name__ == "PanicException"


def admit_active_match[M: Match](
    match: M,
    spec: PairingSpec,
    keys: frozenset[PolicyKey],
    *,
    output_dir: Path | None,
    policies: PolicyCache,
    active: set[PolicyKey],
) -> tuple[ActiveMatch[M], deque[PendingLeg[M]]]:
    """Admit players, resolve per-seat decision settings and construct leg work."""
    inputs = admit_pairing(match, spec, read=policies.read)
    players = dict(zip(PARTICIPANTS, match.players, strict=True))
    checkpoints = {
        name: player
        for name, player in players.items()
        if isinstance(player, CheckpointPlayer)
    }
    space = game_input(*(entry.space for entry in inputs.values()), seat_mana=False)
    active_match = ActiveMatch(
        match=match,
        spec=spec,
        retain=None if output_dir is None else leg_directory(match, output_dir),
        keys=keys,
        space=space,
    )
    code_seats = {
        name: code_seat(player)
        for name, player in players.items()
        if name not in inputs
    }
    native_policies = {
        name: seat.player_policy if isinstance(seat, NativeHeuristic) else "agent"
        for name, seat in code_seats.items()
    }
    settings = {name: decision_settings(entry.space) for name, entry in inputs.items()}
    for name, player in checkpoints.items():
        if "mana_payment" in player.config:
            settings[name] = DecisionSettings.model_validate(
                {
                    **settings[name].model_dump(),
                    "mana_payment": player.config["mana_payment"],
                }
            )
    schedule = pairing_legs(match, spec, settings)
    legs: deque[PendingLeg[M]] = deque()
    for leg in schedule:
        choosers: dict[str, Sampler | GameChoice] = {}
        for name in leg.seat_players:
            if name in inputs:
                # The spec, not the seat, decides whether mirror legs repeat a deck.
                inputs[name].admit(leg.setup, allow_deck_repetition=True)
            elif isinstance(seat := code_seats[name], CodeSeat):
                choosers[name] = seat.open_game(leg.player_seeds[name])
        first, second = leg.seat_players
        legs.append(
            PendingLeg(
                active_match=active_match,
                leg=leg,
                native_setup=EnvMatch(leg.setup).to_rust(),
                player_policies=(
                    native_policies.get(first, "agent"),
                    native_policies.get(second, "agent"),
                ),
                choosers=choosers,
                runtime_identities=to_jsonable_python(
                    runtime_fingerprints(match_config=leg.setup, game=space)
                    | {"arena_source_sha256": arena_source_sha256()}
                ),
            )
        )
    for name, player in checkpoints.items():
        forward = policies.forward(player.checkpoint, spec.precision, active=active)
        active_match.inference[name] = forward.execution
        sampler = checkpoint_sampler(player, forward)
        for pending in legs:
            pending.choosers[name] = sampler
    return active_match, legs


def choose_code_action(
    choose: GameChoice,
    env: CodeDecisionEnv,
    *,
    seed: int,
) -> tuple[int, float]:
    started = time.perf_counter()
    action = int(choose(env, env.last_raw_obs, seed))  # type: ignore[arg-type]
    return action, time.perf_counter() - started


def leg_context[M: Match](
    slot_state: SlotState[M], vector: RecordedVectorEnv, seconds: float
) -> LegContext:
    """What the runner knew about the leg when its slot finished."""
    pending = slot_state.pending
    leg = pending.leg
    spec = pending.active_match.spec
    space = pending.active_match.space
    failure = slot_state.failure
    cutoff = (
        {
            **slot_state.cutoffs.report(),
            "identities": vector.identities,
            "context": {},
            "seconds": seconds,
        }
        if space.settings.action_overflow == "first-legal"
        else None
    )
    return LegContext(
        match_id=leg.game,
        deal_seed=leg.deal,
        leg=leg.index,
        seat_players=leg.seat_players,
        seat_decks=leg.seat_decks,
        # Name both seats' mana settings even when they are the defaults.
        match_hypers=leg.setup.model_dump(mode="json")
        | {
            "mana_payment": list(leg.setup.mana_payment),
            "mana_floats": list(leg.setup.mana_floats),
        },
        observation_hypers=space.replay_config().model_dump(mode="json"),
        runtime_identities=pending.runtime_identities,
        player_seeds=dict(leg.player_seeds),
        execution_limits={"commands": spec.max_commands, "seconds": spec.game_seconds},
        execution_seconds=seconds,
        failure=None if failure is None else failure.message,
        failed_player_id=None if failure is None else failure.player,
        error_class=None if failure is None else failure.error_class,
        failure_trace=None if failure is None else failure.trace,
        truncated=failure is not None and failure.reason == "truncated",
        termination_reason=None if failure is None else failure.reason,
        policy_action_cutoff=cutoff,
    )


def settle_match[M: Match](active_match: ActiveMatch[M]) -> Result:
    """Replay every leg of a finished deal from memory and assemble its result."""
    spec = active_match.spec
    settled: list[SettledLeg] = [
        settle_leg(leg, record, retain=active_match.retain, keep=spec.keep_game_logs)
        for leg, record in active_match.records
    ]
    return pairing_result(
        active_match.match, spec, settled, inference=active_match.inference
    )


def open_vector(
    num_envs: int, space: GamePolicyInput
) -> tuple[RecordedVectorEnv, dict[str, np.ndarray]]:
    config = space.settings
    vector = RecordedVectorEnv(
        num_envs=num_envs,
        seed=0,
        skip_trivial=True,
        player_policies=("agent", "agent"),
        decision_memory=space.decision_memory,
        decision_memory_include_own=space.decision_memory_include_own,
        record_fraction=1.0,
        record_in_memory=True,
        decision_events=True,
        context={"source_kind": "evaluation"},
    )
    state_buffers = step_buffers(num_envs)
    if space.on_demand:
        vector.set_step_outcomes(state_buffers, config)
    else:
        assert space.v11 is not None
        vector.set_observation_layout(
            state_buffers,
            config.action_overflow,
            layout=space.v11.layout,
        )
    return vector, state_buffers


@dataclass(frozen=True)
class PlayedRound[M: Match]:
    players: dict[int, str]
    seconds_per_slot: float
    match_errors: dict[ActiveMatch[M], Exception]
    decision_errors: dict[int, BaseException]


type ObserveForward = Callable[
    [
        Prepared[np.ndarray],
        ObservationSelection | SceneRows,
        ResidentPolicy,
        np.ndarray,
    ],
    None,
]


@dataclass
class ForwardTiming:
    seconds: float = 0.0
    rows: list[int] = field(default_factory=list)

    def record(self, rows: int, seconds: float) -> None:
        self.seconds += seconds
        self.rows.append(rows)


def forward_logits(sampler: Sampler, batch: Prepared[np.ndarray]) -> np.ndarray:
    try:
        return checked_logits(sampler.policy(batch), batch)
    except RetryRequested:
        raise
    except Exception as error:
        message = str(error)
    # A backend traceback can hold weights after eviction.
    raise ForwardError(sampler.checkpoint_key, message)


@dataclass(frozen=True)
class WaitingSearch[M: Match]:
    request: SearchRequest
    match: ActiveMatch[M]


def choose_search_round[M: Match](
    vector: RecordedVectorEnv,
    waiting: dict[int, WaitingSearch[M]],
    chosen: dict[int, tuple[int, float]],
    errors: dict[PolicyKey, Exception],
    decision_errors: dict[int, BaseException],
    timing: ForwardTiming | None,
) -> None:
    # A prior that already chose an offer needs no snapshot or rollout.
    snapshots = vector.snapshot_slots(
        [slot in waiting for slot in range(len(vector.games))]
    )
    groups: dict[tuple[PolicyKey, int], list[tuple[int, Root, SearchRequest]]] = (
        defaultdict(list)
    )
    for slot, search in waiting.items():
        snapshot = snapshots[slot]
        assert snapshot is not None
        request = search.request
        try:
            root = prepare_search(request, snapshot)
        except BaseException as error:
            if not (
                is_game_error(error) or isinstance(error, (SearchError, TimeoutError))
            ):
                raise
            decision_errors[slot] = error
        else:
            groups[request.policy.key, request.config.depth].append(
                (slot, root, request)
            )

    for (key, _), members in groups.items():
        if key in errors:
            continue
        try:
            actions = search_actions(
                [root for _, root, _ in members],
                [request for _, _, request in members],
                timing.record if timing is not None else None,
            )
        except (ForwardError, RetryRequested) as error:
            errors[key] = error
        except BaseException as error:
            if not (
                is_game_error(error)
                or isinstance(
                    error, (TimeoutError, SearchError, managym.ObservationCapacity)
                )
            ):
                raise
            decision_errors.update({slot: error for slot, _, _ in members})
        else:
            for (slot, _, request), action in zip(members, actions, strict=True):
                if isinstance(action, TimeoutError):
                    decision_errors[slot] = action
                else:
                    chosen[slot] = (action, monotonic() - request.started)


def step_round[M: Match](
    vector: RecordedVectorEnv,
    states: list[SlotState[M] | None],
    held: Collection[ActiveMatch[M]],
    space: GamePolicyInput,
    observe_forward: ObserveForward | None,
    timing: ForwardTiming | None,
) -> PlayedRound[M]:
    """Choose once per live slot, omitting matches whose checkpoint failed."""
    started = monotonic()
    active = [state is not None for state in states]
    actors = vector.current_agent_indices()
    turns: dict[int, DecisionIdentity] = {}
    groups: dict[PolicyKey, list[tuple[SlotState[M], Sampler]]] = defaultdict(list)
    code: dict[int, GameChoice] = {}
    for state in states:
        if state is None:
            continue
        slot = state.slot
        actor = actors[slot]
        assert actor in (0, 1)
        turn = DecisionIdentity.for_actor(
            state.pending.leg, actor, state.revision, state.decision_counts
        )
        turns[slot] = turn
        chooser = state.pending.choosers[turn.player_id]
        if isinstance(chooser, Sampler):
            groups[chooser.policy.key].append((state, chooser))
        else:
            code[slot] = chooser

    chosen: dict[int, tuple[int, float]] = {}
    match_errors: dict[ActiveMatch[M], Exception] = {}
    checkpoint_errors: dict[PolicyKey, Exception] = {}
    decision_errors: dict[int, BaseException] = {}
    waiting: dict[int, WaitingSearch[M]] = {}
    if groups:
        decisions = VectorDecisions(vector, len(states), space)
        for key, members in groups.items():
            _, sampler = members[0]
            policy = sampler.policy
            seat_space = sampler.space
            try:
                while members:
                    if match_errors:
                        members = [
                            (state, seat)
                            for state, seat in members
                            if state.pending.active_match not in match_errors
                        ]
                        if not members:
                            break
                    slots = np.asarray([state.slot for state, _ in members])
                    selection = (
                        seat_space.vector_rows(vector, slots)
                        if isinstance(seat_space, SceneSpace)
                        else ObservationSelection(
                            seat_space,
                            decisions.select(
                                slots,
                                [seat.blank_decision_memory for _, seat in members],
                            ),
                        )
                    )
                    try:
                        prepared = policy.prepare(selection)
                    except UnadmittedPolicyRows as error:
                        for row in error.rows:
                            match_errors[members[row][0].pending.active_match] = error
                    else:
                        break
                if not members:
                    continue
                began = monotonic()
                logits = forward_logits(sampler, prepared)
                elapsed = monotonic() - began
                if observe_forward is not None:
                    observe_forward(prepared, selection, policy, logits)
            except Exception as error:
                checkpoint_errors[key] = error
                continue
            if timing is not None:
                timing.record(prepared.batch, elapsed)
            for row, (state, seat) in enumerate(members):
                slot = state.slot
                turn = turns[slot]
                if seat.search is None:
                    action = seat.sample(
                        logits[row], prepared.legal[row], turn.policy_seed
                    )
                    chosen[slot] = (action, elapsed / len(members))
                    continue
                (base,) = policy_probabilities(
                    logits[row : row + 1], [int(prepared.legal[row].sum())]
                )
                prior, actions = restrict_prior(base, seat.search.prior_floor)
                if len(actions) == 1:
                    chosen[slot] = (actions[0], monotonic() - began)
                    continue
                waiting[slot] = WaitingSearch(
                    SearchRequest(
                        seat.search,
                        seat.policy,
                        seat.checkpoint_key,
                        prior,
                        actions,
                        local_search_seed(turn.player_seed, turn.ordinal),
                        began,
                    ),
                    state.pending.active_match,
                )
            del prepared, logits

    waiting = {
        slot: search
        for slot, search in waiting.items()
        if search.match not in match_errors
        and not search.match.keys.intersection(checkpoint_errors)
    }
    if waiting:
        choose_search_round(
            vector, waiting, chosen, checkpoint_errors, decision_errors, timing
        )

    # A failed checkpoint also invalidates held matches awaiting a slot.
    for key, failure in checkpoint_errors.items():
        for match in held:
            if key in match.keys:
                match_errors.setdefault(match, failure)
    if match_errors:
        for state in states:
            if state is not None and state.pending.active_match in match_errors:
                active[state.slot] = False
                decision_errors.pop(state.slot, None)
    for slot in decision_errors:
        active[slot] = False
    code_active = [on and slot in code for slot, on in enumerate(active)]
    if any(code_active):
        observations = vector.decision_observations(code_active)
        for slot, raw in enumerate(observations):
            if not code_active[slot]:
                continue
            assert raw is not None and int(raw.agent.player_index) == actors[slot]
            try:
                action, elapsed = choose_code_action(
                    code[slot],
                    CodeDecisionEnv(raw, vector, slot),
                    seed=turns[slot].policy_seed,
                )
            except BaseException as error:
                if not is_game_error(error):
                    raise
                decision_errors[slot] = error
                active[slot] = False
                continue
            if not 0 <= action < len(raw.action_space.actions):
                raise RuntimeError(f"illegal offer {action}")
            chosen[slot] = action, elapsed
    players = {slot: turn.player_id for slot, turn in turns.items() if active[slot]}
    if not players:
        return PlayedRound(players, 0.0, match_errors, decision_errors)

    summaries = (
        vector.current_action_summaries()
        if space.settings.action_overflow == "first-legal"
        else None
    )
    actions = [0] * len(states)
    annotations: list[dict[str, object] | None] = [None] * len(states)
    for slot in players:
        state = states[slot]
        assert state is not None
        actions[slot], elapsed = chosen[slot]
        annotations[slot] = {"extra": {"evaluation": turns[slot].evidence(elapsed)}}
        if summaries is not None:
            count, kind = summaries[slot]
            state.cutoffs.record(
                count,
                kind,
                space.settings.max_actions,
                lambda: vector.game_inputs(slot),
            )

    vector.step_isolated_into_buffers(
        actions, active, recover_capacity=True, annotations=annotations
    )
    return PlayedRound(
        players, (monotonic() - started) / len(players), match_errors, decision_errors
    )


VECTOR_SLOTS = 64
REPLAY_WORKERS = 2


def play_pairings[M: Match](
    batch: Sequence[tuple[M, PairingSpec]],
    *,
    policies: PolicyCache,
    slots: int = VECTOR_SLOTS,
    output_dir: Path | None = None,
    observe_forward: ObserveForward | None = None,
    replay_workers: int = REPLAY_WORKERS,
    timing: ForwardTiming | None = None,
) -> Generator[tuple[M, Result | Exception], None, None]:
    """Step paired deals together and yield each replay-checked result or error.

    Only deals whose policies fit alongside live gameplay are admitted. Each
    deal releases its reservation as soon as its last leg finishes gameplay.
    The optional observer receives the input and logits together while the
    native rows still describe this round. An invalid leg's record (every
    record when the spec keeps game logs) is written under `output_dir`,
    which defaults to `ETUDE_OUTPUT_DIR`.
    """
    if slots < 1:
        raise ValueError("slots must be at least 1")
    if output_dir is None and (etude_output := os.environ.get("ETUDE_OUTPUT_DIR")):
        # A launched or local Etude evaluation keeps failed games beside its output.
        output_dir = Path(etude_output)

    policies.reserve_inputs(slots)
    pending: dict[frozenset[PolicyKey], deque[tuple[M, PairingSpec]]] = {}
    ready_errors: deque[tuple[M, Exception]] = deque()
    for match, spec in batch:
        try:
            keys = frozenset(
                (checkpoint_digest(player.checkpoint), spec.precision)
                for player in match.players
                if isinstance(player, CheckpointPlayer)
            )
            if len(keys) > policies.capacity:
                raise ValueError(
                    f"match needs {len(keys)} policies but cache capacity is "
                    f"{policies.capacity}"
                )
        except ValueError as error:
            ready_errors.append((match, error))
        else:
            pending.setdefault(keys, deque()).append((match, spec))

    # A held deal owns its unseated legs until its last slot finishes or fails.
    held: dict[ActiveMatch[M], deque[PendingLeg[M]]] = {}
    replay_pool = ThreadPoolExecutor(
        max_workers=replay_workers, thread_name_prefix="eval-replay"
    )
    replays: dict[Future[Result], tuple[M, int]] = {}
    current_space: GamePolicyInput | None = None
    # Replay, result delivery and admission do not count against a live game.
    gameplay_seconds = 0.0
    vector: RecordedVectorEnv | None = None
    state_buffers: dict[str, np.ndarray] | None = None
    slot_states: list[SlotState[M] | None] = []

    def take_legs(limit: int, space: GamePolicyInput | None) -> list[PendingLeg[M]]:
        """Fill a new vector from the oldest held layout or backfill its slots."""
        selected: list[PendingLeg[M]] = []

        def select(match: ActiveMatch[M], queue: deque[PendingLeg[M]]) -> bool:
            nonlocal space
            if not queue:
                return True
            if space is None:
                space = match.space
            # Keep each deal's recorded encoder layout when sharing a vector.
            if not space.shares_vector(match.space):
                return False
            while queue and len(selected) < limit:
                selected.append(queue.popleft())
            return True

        deferred = sum(not select(match, queue) for match, queue in held.items())
        # Bound the host state of deals waiting on a different native layout.
        capacity = len(slot_states) or slots
        if len(selected) == limit or deferred >= capacity:
            return selected
        active = {key for match in held for key in match.keys}
        resident = policies.resident_keys()
        for keys in sorted(pending, key=lambda keys: not keys.issubset(resident)):
            if len(active | keys) > policies.capacity:
                continue
            queue = pending[keys]
            while queue and len(selected) < limit and deferred < capacity:
                match, spec = queue.popleft()
                try:
                    admitted, legs = admit_active_match(
                        match,
                        spec,
                        keys,
                        output_dir=output_dir,
                        policies=policies,
                        active=active | keys,
                    )
                except Exception as error:
                    ready_errors.append((match, error))
                    continue
                held[admitted] = legs
                active.update(keys)
                if not select(admitted, legs):
                    deferred += 1
            if not queue:
                del pending[keys]
            if len(selected) == limit or deferred >= capacity:
                break
        return selected

    def complete_leg(
        slot_state: SlotState[M],
        *,
        end: GameEnd | None = None,
    ) -> None:
        assert vector is not None
        slot = slot_state.slot
        record = vector.take_slot_record(slot, end=end)
        # The record is digested later; its context is final before anyone reads it.
        record.context["evaluation"] = leg_context(
            slot_state, vector, gameplay_seconds - slot_state.gameplay_started
        ).stored()
        active_match = slot_state.pending.active_match
        active_match.records.append((slot_state.pending.leg, record))
        slot_states[slot] = None
        if len(active_match.records) == active_match.spec.legs:
            del held[active_match]
            future = replay_pool.submit(settle_match, active_match)
            replays[future] = (active_match.match, active_match.spec.legs)

    def complete_failed_leg(slot_state: SlotState[M], info: dict[str, Any]) -> None:
        error_class = str(info.get("game_error_class", "AgentError"))
        if error_class == "ObservationCapacity":
            slot_state.failure = TRUNCATED
        else:
            seat = info.get("game_error_seat")
            slot_state.failure = LegFailure(
                "crash",
                f"{error_class}: {info['game_error']}",
                slot_state.pending.leg.seat_players[seat] if seat is not None else None,
                error_class,
                str(info["game_error_trace"]) if info.get("game_error_trace") else None,
            )
        complete_leg(slot_state)

    def seat_legs(free: Sequence[int], legs: list[PendingLeg[M]]) -> list[SlotState[M]]:
        seated = []
        for slot, leg in zip(free, legs):
            state = SlotState(
                slot,
                leg,
                gameplay_seconds,
                decision_counts=dict.fromkeys(leg.leg.seat_players, 0),
            )
            slot_states[slot] = state
            seated.append(state)
        return seated

    def settle_openings(seated: Sequence[SlotState[M]]) -> bool:
        assert vector is not None and state_buffers is not None
        actors = vector.current_agent_indices()
        ended = [
            state
            for state in seated
            if actors[state.slot] < 0 or state_buffers["terminated"][state.slot]
        ]
        if not ended:
            return False
        infos = vector.get_last_info()
        mask = [False] * len(slot_states)
        for state in ended:
            mask[state.slot] = not infos[state.slot].get("game_error")
        digests = vector.state_digests(mask)
        for slot_state in ended:
            slot = slot_state.slot
            if infos[slot].get("game_error"):
                complete_failed_leg(slot_state, infos[slot])
                continue
            winner = infos[slot].get("winner_index")
            complete_leg(
                slot_state,
                end=GameEnd(status="complete", winner=winner, digest=digests[slot]),
            )
        return True

    def replay_at_capacity() -> bool:
        # A replay future holds all the games of its deal until its outcome is yielded.
        return sum(games for _, games in replays.values()) >= len(slot_states)

    def backfill_free_slots() -> None:
        assert vector is not None and current_space is not None
        while not replay_at_capacity() and (
            free := [i for i, state in enumerate(slot_states) if state is None]
        ):
            seated = seat_legs(free, take_legs(len(free), current_space))
            if not seated:
                break
            vector.load_slots_into_buffers(
                [
                    managym.SlotLoad.fresh(
                        state.slot,
                        state.pending.native_setup,
                        seed=state.pending.leg.deal,
                        player_policies=state.pending.player_policies,
                    )
                    for state in seated
                ],
                isolated=True,
            )
            if not settle_openings(seated) or ready_errors:
                break

    try:
        while True:
            while ready_errors:
                yield ready_errors.popleft()
            for future in [future for future in replays if future.done()]:
                match, _ = replays.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    yield match, exc
                else:
                    yield match, result

            if vector is None:
                legs = take_legs(slots, None)
                if not legs:
                    if ready_errors:
                        continue
                    if not replays:
                        break
                    wait(replays, return_when=FIRST_COMPLETED)
                    continue

                current_space = legs[0].active_match.space
                remaining = len(legs) + sum(len(queue) for queue in held.values())
                remaining += sum(
                    spec.legs for queue in pending.values() for _, spec in queue
                )
                capacity = min(slots, remaining)
                vector, state_buffers = open_vector(capacity, current_space)
                slot_states = [None] * capacity
                seated = seat_legs(range(capacity), legs)
                # Native reset needs a setup for each slot, including idle ones.
                idle = capacity - len(seated)
                vector.reset_each_into_buffers(
                    [state.pending.native_setup for state in seated]
                    + [seated[-1].pending.native_setup] * idle,
                    seeds=[state.pending.leg.deal for state in seated] + [0] * idle,
                    player_policies=[state.pending.player_policies for state in seated]
                    + [("agent", "agent")] * idle,
                    isolated=True,
                )
                settle_openings(seated)
                # Slot state now owns the legs. Release the opening deals on backfill.
                del legs, seated
                continue

            assert state_buffers is not None and current_space is not None
            backfill_free_slots()
            if ready_errors:
                continue

            # Check per-game command caps and active gameplay time before stepping.
            expired: dict[int, tuple[str, str]] = {}
            for slot, slot_state in enumerate(slot_states):
                if slot_state is None:
                    continue
                request = slot_state.pending.active_match.spec
                if slot_state.revision >= request.max_commands:
                    expired[slot] = ("command_cap", "game exceeded its Command cap")
                elif (
                    gameplay_seconds - slot_state.gameplay_started
                    >= request.game_seconds
                ):
                    expired[slot] = ("timeout", "game wall-clock budget exhausted")

            if expired:
                digests = vector.state_digests(
                    [i in expired for i in range(len(slot_states))]
                )
                for slot, (reason, message) in expired.items():
                    slot_state = slot_states[slot]
                    assert slot_state is not None
                    slot_state.failure = LegFailure(reason, message)
                    complete_leg(
                        slot_state,
                        end=GameEnd(
                            status="interrupted", reason=reason, digest=digests[slot]
                        ),
                    )
                continue

            if not any(slot_states):
                if replay_at_capacity():
                    wait(replays, return_when=FIRST_COMPLETED)
                    continue
                vector.close()
                vector = None
                state_buffers = None
                slot_states = []
                current_space = None
                continue

            round_result = step_round(
                vector,
                slot_states,
                held.keys(),
                current_space,
                observe_forward,
                timing,
            )
            gameplay_seconds += round_result.seconds_per_slot
            if round_result.match_errors:
                for match in list(held):
                    if match in round_result.match_errors:
                        del held[match]
                        ready_errors.append(
                            (match.match, round_result.match_errors[match])
                        )
                for slot, state in enumerate(slot_states):
                    if state is not None and state.pending.active_match not in held:
                        slot_states[slot] = None
            if round_result.decision_errors:
                actors = vector.current_agent_indices()
                digests = vector.state_digests(
                    [i in round_result.decision_errors for i in range(len(slot_states))]
                )
                for slot, error in round_result.decision_errors.items():
                    slot_state = slot_states[slot]
                    assert slot_state is not None
                    reason = "timeout" if isinstance(error, TimeoutError) else "crash"
                    slot_state.failure = LegFailure(
                        reason,
                        f"{type(error).__name__}: {error}",
                        slot_state.pending.leg.seat_players[actors[slot]],
                        type(error).__name__,
                        "".join(traceback.format_exception(error)),
                    )
                    complete_leg(
                        slot_state,
                        end=GameEnd(
                            status="interrupted", reason=reason, digest=digests[slot]
                        ),
                    )
            if not round_result.players:
                continue

            infos = vector.get_last_info()
            terminated = state_buffers["terminated"]
            truncated = state_buffers["truncated"]

            for slot, player_id in round_result.players.items():
                slot_state = slot_states[slot]
                assert slot_state is not None
                info = infos[slot] if slot < len(infos) else {}

                if info.get("game_error"):
                    complete_failed_leg(slot_state, info)
                    continue

                slot_state.decision_counts[player_id] += 1

                if truncated[slot]:
                    slot_state.failure = TRUNCATED
                    complete_leg(
                        slot_state,
                        end=GameEnd(
                            status="interrupted",
                            reason="truncated",
                            digest=info.get("record_terminal_digest"),
                        ),
                    )
                    continue

                if terminated[slot]:
                    complete_leg(slot_state)

    finally:
        try:
            if vector is not None:
                vector.close()
        finally:
            replay_pool.shutdown()
