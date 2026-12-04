"""Vectorized match runner over one native `RecordedVectorEnv`.

`play_pairings` steps up to `slots` paired-deal legs concurrently on the v11
CSR `ObservationBatch` -> `Prepared` path. In each round, every active slot
needing the same checkpoint and precision is gathered into one `Prepared` input
for one synchronous forward. The native engine settles built-in opponents between
checkpoint choices, while registered code seats choose from detached native
observations. Search seats use the same initial forward and pool their sampled
worlds at each rollout ply. Finished or failed legs free their slot for backfill via
seeded `SlotLoad.fresh(..., seed=)`. Replay workers verify and retain each
finished match while the runner continues stepping other matches.

This module is Torch-free (`tests/test_package_boundaries.py`).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
import time
from time import monotonic
import traceback
from typing import Any
from uuid import uuid4

from etude.errors import RetryRequested
from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result
import numpy as np

from manabot.env.failures import PolicyActionCutoffs
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import (
    ObservationSpace,
    shared_space,
    step_buffers,
)
from manabot.eval.agents import (
    CheckpointInputs,
    CodeSeat,
    ForwardError,
    NativeHeuristic,
    PolicyCache,
    PolicyKey,
    Sampler,
    checked_logits,
    checkpoint_digest,
    checkpoint_player_spec,
    checkpoint_sampler,
    code_seat,
)
from manabot.eval.behaviour import Play
from manabot.eval.evaluation import CellResult, retain_attempt
from manabot.eval.match import (
    CellPlan,
    build_cell_plan,
    finalize_settled_cell,
)
from manabot.eval.pairing import (
    PARTICIPANTS,
    AdmittedPairing,
    PairingSpec,
    admit_pairing,
    pairing_attempt,
    pairing_result,
)
from manabot.eval.search_seat import SearchRequest, prepare_search, search_actions
from manabot.infra.config import MatchConfig
from manabot.policy.admission import Spec
from manabot.policy.inference import InferenceExecution
from manabot.policy.prepare import Prepared
from manabot.policy.spans import BatchRow, ObservationSelection
from manabot.sim.agent import GameChoice
from manabot.sim.evaluation_records import (
    DecisionIdentity,
    bind_record,
    set_execution_limits,
)
from manabot.sim.native_game import (
    game_runtime_identities,
    resolve_game_match,
)
from manabot.sim.performance import EvalPerformance
from manabot.sim.registration import EvalPrecision, require_open_decklists
from manabot.sim.search.local_update import local_search_seed
from manabot.sim.supervision import failure_record, is_game_error, settle_record
import managym
from managym.recording import GameEnd, RecordedVectorEnv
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


@dataclass
class PendingLeg[M: Match]:
    active_match: ActiveMatch[M]
    game: dict[str, Any]
    setup: managym.GameSetup
    player_policies: tuple[str, str]
    choosers: dict[str, Sampler | GameChoice]


@dataclass(eq=False)
class ActiveMatch[M: Match]:
    match: M
    keep_game_logs: bool
    admitted: AdmittedPairing
    keys: frozenset[PolicyKey]
    plan: CellPlan
    space: ObservationSpace
    inputs: dict[str, CheckpointInputs]
    precision: EvalPrecision
    started: float
    inference: dict[str, InferenceExecution] = field(default_factory=dict)
    finished_games: int = 0


@dataclass
class SlotState[M: Match]:
    slot: int
    leg: PendingLeg[M]
    gameplay_started: float
    decision_counts: dict[str, int]
    cutoffs: PolicyActionCutoffs = field(default_factory=PolicyActionCutoffs)

    @property
    def revision(self) -> int:
        return sum(self.decision_counts.values())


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
    admitted = admit_pairing(
        match,
        spec,
        output_dir=output_dir,
        read=policies.read,
    )
    players = dict(zip(PARTICIPANTS, match.players, strict=True))
    checkpoints = {
        name: player
        for name, player in players.items()
        if isinstance(player, CheckpointPlayer)
    }
    inputs = {
        name: policies.read(player.checkpoint) for name, player in checkpoints.items()
    }
    player_spaces = {
        name: inputs[name].space if name in inputs else None for name in players
    }
    opponent = player_spaces["opponent"]
    space = shared_space(
        inputs["candidate"].space,
        *([opponent] if opponent is not None else []),
        seat_mana=False,
    )

    plan = build_cell_plan(
        key=admitted.request.key,
        player_a=admitted.request.candidate,
        player_b=admitted.request.opponent,
        deal_seeds=admitted.request.deal_seeds,
        game_seconds=admitted.request.game_seconds,
        max_commands=admitted.request.max_commands,
        matchup_mode=admitted.request.matchup_mode,
        authored_matchup=admitted.request.authored_matchup,
    )
    active_match = ActiveMatch(
        match=match,
        keep_game_logs=spec.keep_game_logs,
        admitted=admitted,
        keys=keys,
        plan=plan,
        space=space,
        inputs=inputs,
        precision=spec.precision,
        started=time.perf_counter(),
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
    allow_repeated = {
        name: bool(checkpoint_player_spec(player).get("allow_deck_repetition", False))
        for name, player in checkpoints.items()
    }
    legs: deque[PendingLeg[M]] = deque()
    for item in plan.work:
        game = item.game
        # Vector capture has no viewer projection to audit.
        del game["integrity"]["private_exposures"]
        registrations = item.registrations
        match_config = MatchConfig.model_validate(game["match_hypers"])
        require_open_decklists(match_config.decklists, registrations)
        choosers: dict[str, Sampler | GameChoice] = {}
        for registration in registrations:
            name = registration.player_id
            if name in inputs:
                inputs[name].admit(
                    match_config, allow_deck_repetition=allow_repeated[name]
                )
            elif isinstance(seat := code_seats[name], CodeSeat):
                choosers[name] = seat.open_game(game["player_seeds"][name])
        resolved_match = resolve_game_match(
            game, match_config, registrations, player_spaces
        )
        game["observation_hypers"] = space.config.model_dump()
        set_execution_limits(game, registrations, spec.max_commands, spec.game_seconds)
        game["runtime_identities"] = game_runtime_identities(resolved_match, space)
        first, second = game["seat_players"]
        legs.append(
            PendingLeg(
                active_match=active_match,
                game=game,
                setup=EnvMatch(resolved_match).to_rust(),
                player_policies=(
                    native_policies.get(first, "agent"),
                    native_policies.get(second, "agent"),
                ),
                choosers=choosers,
            )
        )
    for name, player in checkpoints.items():
        forward = policies.forward(player.checkpoint, spec.precision, active=active)
        if forward.execution is not None:
            active_match.inference[name] = forward.execution
        registration = (
            admitted.request.candidate
            if name == "candidate"
            else admitted.request.opponent
        )
        sampler = checkpoint_sampler(player, forward, registration=registration)
        for leg in legs:
            leg.choosers[name] = sampler
    return active_match, legs


def choose_code_action(
    choose: GameChoice,
    env: CodeDecisionEnv,
    *,
    seed: int,
    space: ObservationSpace,
) -> tuple[int, float]:
    started = time.perf_counter()
    action = int(choose(env, env.last_raw_obs, seed))  # type: ignore[arg-type]
    return action, time.perf_counter() - started


def settle_leg[M: Match](
    slot_state: SlotState[M],
    record: managym.recording.GameRecord,
    vector: RecordedVectorEnv,
    seconds: float,
) -> None:
    """Bind live slot metadata before the slot is reused."""
    leg = slot_state.leg
    game = leg.game
    game["execution_seconds"] = seconds
    if leg.active_match.space.config.action_overflow == "first-legal":
        game["policy_action_cutoff"] = {
            **slot_state.cutoffs.report(),
            "identities": vector.identities,
            "context": {},
            "seconds": seconds,
        }
    game["worker_performance"] = EvalPerformance(
        str(game.get("match_id", "game")),
        bool(game.get("instrumentation", True)),
    ).snapshot()
    bind_record(game, record)


def finalize_match[M: Match](active_match: ActiveMatch[M]) -> Result:
    """Replay and retain the completed deal in the shared attempt format."""
    admitted = active_match.admitted
    request = admitted.request
    with pairing_attempt(admitted.retained) as (out, cards):
        out.mkdir(parents=True, exist_ok=True)

        def play() -> CellResult:
            for item in active_match.plan.work:
                settle_record(
                    item.game,
                    out / item.evidence_path,
                    keep_completed=active_match.keep_game_logs,
                )
            return finalize_settled_cell(
                (item.game for item in active_match.plan.work),
                plan=active_match.plan,
                out_dir=out,
                game_seconds=request.game_seconds,
                card_evidence_dir=cards,
                in_process_replay=True,
                reducers={"play": Play()},
            )

        result = retain_attempt(
            request,
            play,
            out_dir=out,
            evaluation_id=uuid4().hex,
            started=active_match.started,
            card_evidence_dir=cards,
        )
        return pairing_result(
            result, out=out, cards=cards, inference=active_match.inference
        )


def open_vector(
    num_envs: int, space: ObservationSpace
) -> tuple[RecordedVectorEnv, dict[str, np.ndarray]]:
    config = space.config
    vector = RecordedVectorEnv(
        num_envs=num_envs,
        seed=0,
        skip_trivial=True,
        player_policies=("agent", "agent"),
        decision_memory=config.max_decision_records > 0,
        decision_memory_include_own=config.decision_memory_include_own,
        record_fraction=1.0,
        record_in_memory=True,
        decision_events=True,
        context={"source_kind": "evaluation"},
    )
    state_buffers = step_buffers(num_envs)
    vector.set_observation_layout(
        state_buffers,
        config.action_overflow,
        layout=space.layout,
    )
    return vector, state_buffers


@dataclass(frozen=True)
class PlayedRound:
    players: dict[int, str]
    seconds_per_slot: float
    errors: dict[PolicyKey, Exception]
    decision_errors: dict[int, BaseException]


type ObserveForward = Callable[
    [Prepared[np.ndarray], ObservationSelection, Spec, np.ndarray], None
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
        return checked_logits(sampler.forward(batch), batch)
    except RetryRequested:
        raise
    except Exception as error:
        message = str(error)
    # A backend traceback can hold weights after eviction.
    raise ForwardError(sampler.checkpoint_key, message)


@dataclass(frozen=True)
class WaitingSearch:
    request: SearchRequest
    policy: PolicyKey
    active_keys: frozenset[PolicyKey]


def choose_search_round(
    vector: RecordedVectorEnv,
    waiting: dict[int, WaitingSearch],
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
            groups[search.policy, request.seat.config.depth].append(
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
    space: ObservationSpace,
    observe_forward: ObserveForward | None,
    timing: ForwardTiming | None,
) -> PlayedRound:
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
        game = state.leg.game
        turn = DecisionIdentity.for_actor(
            game, actor, state.revision, state.decision_counts
        )
        turns[slot] = turn
        chooser = state.leg.choosers[turn.player_id]
        if isinstance(chooser, Sampler):
            match = state.leg.active_match
            key = (match.inputs[turn.player_id].sha256, match.precision)
            groups[key].append((state, chooser))
        else:
            code[slot] = chooser

    chosen: dict[int, tuple[int, float]] = {}
    errors: dict[PolicyKey, Exception] = {}
    decision_errors: dict[int, BaseException] = {}
    waiting: dict[int, WaitingSearch] = {}
    if groups:
        rows = vector.observation_rows()
        blank: dict[managym.ObservationBatch, managym.ObservationBatch] = {}

        def selection_for(
            members: list[tuple[SlotState[M], Sampler]], spec: Spec
        ) -> ObservationSelection:
            coords: list[BatchRow] = []
            for state, seat in members:
                batch, index = rows[state.slot]
                if seat.blank_decision_memory:
                    if batch not in blank:
                        blank[batch] = batch.blank_decision_memory()
                    batch = blank[batch]
                coords.append((batch, index))
            return ObservationSelection(spec.space, tuple(coords))

        for key, members in groups.items():
            first, sampler = members[0]
            spec = first.leg.active_match.inputs[turns[first.slot].player_id].spec
            try:
                selection = selection_for(members, spec)
                prepared = sampler.forward.prepare(selection, spec)
                began = monotonic()
                logits = forward_logits(sampler, prepared)
                elapsed = monotonic() - began
                if observe_forward is not None:
                    observe_forward(prepared, selection, spec, logits)
            except Exception as error:
                errors[key] = error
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
                prior, actions = restrict_prior(base, seat.search.config.prior_floor)
                if len(actions) == 1:
                    chosen[slot] = (actions[0], monotonic() - began)
                    continue
                waiting[slot] = WaitingSearch(
                    SearchRequest(
                        seat.search,
                        spec,
                        seat.checkpoint_key,
                        prior,
                        actions,
                        local_search_seed(turn.player_seed, turn.ordinal),
                        began,
                    ),
                    key,
                    state.leg.active_match.keys,
                )
            del prepared, logits

    waiting = {
        slot: search
        for slot, search in waiting.items()
        if not search.active_keys.intersection(errors)
    }
    if waiting:
        choose_search_round(vector, waiting, chosen, errors, decision_errors, timing)

    if errors:
        for state in states:
            if state is not None and state.leg.active_match.keys.intersection(errors):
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
                    space=space,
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
        return PlayedRound(players, 0.0, errors, decision_errors)

    summaries = (
        vector.current_action_summaries()
        if space.config.action_overflow == "first-legal"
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
                count, kind, space.config.max_actions, lambda: vector.game_inputs(slot)
            )

    vector.step_isolated_into_buffers(
        actions, active, recover_capacity=True, annotations=annotations
    )
    return PlayedRound(
        players, (monotonic() - started) / len(players), errors, decision_errors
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
    native rows still describe this round.
    """
    if slots < 1:
        raise ValueError("slots must be at least 1")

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
    current_space: ObservationSpace | None = None
    # Replay, result delivery and admission do not count against a live game.
    gameplay_seconds = 0.0
    vector: RecordedVectorEnv | None = None
    state_buffers: dict[str, np.ndarray] | None = None
    slot_states: list[SlotState[M] | None] = []

    def take_legs(limit: int, space: ObservationSpace | None) -> list[PendingLeg[M]]:
        """Fill a new vector from the oldest held layout or backfill its slots."""
        selected: list[PendingLeg[M]] = []

        def select(match: ActiveMatch[M], queue: deque[PendingLeg[M]]) -> bool:
            nonlocal space
            if not queue:
                return True
            if space is None:
                space = match.space
            # Keep each deal's recorded encoder layout when sharing a vector.
            config = match.space.config
            if (
                match.space.layout != space.layout
                or config.action_overflow != space.config.action_overflow
                or config.decision_memory_include_own
                != space.config.decision_memory_include_own
            ):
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
        settle_leg(
            slot_state, record, vector, gameplay_seconds - slot_state.gameplay_started
        )
        active_match = slot_state.leg.active_match
        active_match.finished_games += 1
        slot_states[slot] = None
        games = len(active_match.plan.work)
        if active_match.finished_games == games:
            del held[active_match]
            future = replay_pool.submit(finalize_match, active_match)
            replays[future] = (active_match.match, games)

    def complete_failed_leg(slot_state: SlotState[M], info: dict[str, Any]) -> None:
        game = slot_state.leg.game
        error_class = str(info.get("game_error_class", "AgentError"))
        if error_class == "ObservationCapacity":
            game["integrity"]["truncations"] += 1
            failure_record(
                game, "truncated", "environment or observation truncated", None
            )
        else:
            game["error_class"] = error_class
            if info.get("game_error_trace"):
                game["failure_trace"] = str(info["game_error_trace"])
            seat = info.get("game_error_seat")
            failure_record(
                game,
                "crash",
                f"{error_class}: {info['game_error']}",
                game["seat_players"][seat] if seat is not None else None,
            )
        complete_leg(slot_state)

    def seat_legs(free: Sequence[int], legs: list[PendingLeg[M]]) -> list[SlotState[M]]:
        seated = []
        for slot, leg in zip(free, legs):
            state = SlotState(
                slot,
                leg,
                gameplay_seconds,
                decision_counts=dict.fromkeys(leg.game["seat_players"], 0),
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
            slot_state.leg.game.update(
                winner=winner,
                terminated=True,
                termination_reason="draw" if winner is None else "terminal",
            )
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
                        state.leg.setup,
                        seed=state.leg.game["deal_seed"],
                        player_policies=state.leg.player_policies,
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
                    [state.leg.setup for state in seated]
                    + [seated[-1].leg.setup] * idle,
                    seeds=[state.leg.game["deal_seed"] for state in seated]
                    + [0] * idle,
                    player_policies=[state.leg.player_policies for state in seated]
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
                request = slot_state.leg.active_match.admitted.request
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
                    failure_record(slot_state.leg.game, reason, message, None)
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
                vector, slot_states, current_space, observe_forward, timing
            )
            gameplay_seconds += round_result.seconds_per_slot
            if round_result.errors:
                for match in list(held):
                    for key, error in round_result.errors.items():
                        if key in match.keys:
                            del held[match]
                            ready_errors.append((match.match, error))
                            break
                for slot, state in enumerate(slot_states):
                    if state is not None and state.leg.active_match not in held:
                        slot_states[slot] = None
            if round_result.decision_errors:
                actors = vector.current_agent_indices()
                digests = vector.state_digests(
                    [i in round_result.decision_errors for i in range(len(slot_states))]
                )
                for slot, error in round_result.decision_errors.items():
                    slot_state = slot_states[slot]
                    assert slot_state is not None
                    game = slot_state.leg.game
                    game["error_class"] = type(error).__name__
                    game["failure_trace"] = "".join(traceback.format_exception(error))
                    reason = "timeout" if isinstance(error, TimeoutError) else "crash"
                    failure_record(
                        game,
                        reason,
                        f"{type(error).__name__}: {error}",
                        game["seat_players"][actors[slot]],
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
                leg = slot_state.leg
                info = infos[slot] if slot < len(infos) else {}

                if info.get("game_error"):
                    complete_failed_leg(slot_state, info)
                    continue

                slot_state.decision_counts[player_id] += 1

                if truncated[slot]:
                    leg.game["integrity"]["truncations"] += 1
                    failure_record(
                        leg.game,
                        "truncated",
                        "environment or observation truncated",
                        None,
                    )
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
                    winner = info.get("winner_index")
                    leg.game.update(
                        winner=winner,
                        terminated=True,
                        termination_reason="draw" if winner is None else "terminal",
                    )
                    complete_leg(slot_state)

    finally:
        try:
            if vector is not None:
                vector.close()
        finally:
            replay_pool.shutdown()
