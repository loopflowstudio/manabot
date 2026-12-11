"""Batched search over sampled worlds and acting-view policy rows.

A Root holds worlds shared across its actions. The vector frontier steps these
branches independently and keeps a signed value for every world, action and
depth. Academy uses those values to update the base policy on its searched
support and records the completed search with the ordinary bound decision.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import islice
import json
from pathlib import Path
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    Self,
    cast,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass as validated_dataclass
from pydantic_core import ArgsKwargs

import managym
from managym.bots import BeliefSummary, BotDecision
from managym.decision import DecisionFrame

if TYPE_CHECKING:
    from managym.policy import PolicyDescriptor, PolicyRunner, SearchPolicySession

FloatArray = NDArray[np.float64]


def regularized_update(
    base: FloatArray,
    values: FloatArray,
    reference: FloatArray,
    *,
    alpha: float,
    beta: float,
) -> FloatArray:
    """Maximize p·Q - alpha KL(p||reference) - beta KL(p||base).

    All vectors have shape [legal_actions]. Base zeros restrict the feasible
    simplex; values outside its support may be NaN and are never consulted.
    The reference remains strictly positive. Values are signed expected outcomes;
    beta is the inverse step scale. This is one detached local simplex update,
    not a gradient through a determinized game or an argmax improvement claim.
    """
    if not np.isfinite([alpha, beta]).all() or alpha < 0 or beta <= 0:
        raise ValueError("local update requires finite alpha >= 0 and beta > 0")
    arrays = [np.asarray(item, dtype=np.float64) for item in (base, values, reference)]
    base, values, reference = arrays
    if base.ndim != 1 or not base.size or any(a.shape != base.shape for a in arrays):
        raise ValueError("local update vectors must align with legal offers")
    support = base > 0
    if not np.isfinite(values[support]).all() or any(
        not np.isfinite(a).all() for a in (base, reference)
    ):
        raise ValueError("local update vectors must be finite")
    for probabilities in (base, reference):
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1):
            raise ValueError(
                "base and reference require normalized nonnegative support"
            )
    if np.any(reference <= 0):
        raise ValueError("reference requires positive support")
    # beta > 0 restricts the feasible simplex to the base support. Missing Q
    # outside it is deliberately unused, never treated as a zero-valued rollout.
    logits = (
        values[support]
        + alpha * np.log(reference[support])
        + beta * np.log(base[support])
    ) / (alpha + beta)
    if not np.isfinite(logits).all():
        raise ValueError("local update logits are nonfinite")
    target = np.exp(logits - logits.max())
    target /= target.sum()
    if np.any(target == 0):
        raise ValueError("local update numerically lost mixed support")
    aligned = np.zeros_like(base)
    aligned[support] = target
    return aligned


@dataclass(frozen=True)
class SearchSummary:
    algorithm: str
    worlds: int
    depth: int
    alpha: float
    beta: float
    rollouts: int
    decision_seconds: float
    seconds: float
    seed: str  # Hexadecimal so browser JSON preserves all 64 bits.
    prior: list[float]
    receipt_sha256: str
    searched_actions: list[int]
    evaluator: str


@dataclass(frozen=True)
class SearchDecision(BotDecision):
    mirror: SearchSummary | None = None


NATIVE_PHYSICAL_BELIEF = "managym.determinize/physical-deal/v2"
MIRROR_METHOD = "regularized-local-update"


def worlds_for_rollouts(rollouts: int, searched_actions: int) -> int:
    """Round a decision target up so every searched offer gets the same worlds."""
    return (rollouts + searched_actions - 1) // searched_actions


class SearchBudget:
    """Exactly one budget unit is active. Each config owns its wire limits."""

    rollouts: int | None
    worlds: int | None

    @model_validator(mode="before")
    @classmethod
    def select_budget(cls, data: object) -> object:
        # A decision target replaces the one-world default. Academy's dataclass
        # also accepts worlds as its third positional argument.
        if isinstance(data, ArgsKwargs):
            fields = data.kwargs or {}
            if fields.get("rollouts") is not None and len(data.args) < 3:
                return ArgsKwargs(data.args, {"worlds": None, **fields})
        elif isinstance(data, Mapping) and data.get("rollouts") is not None:
            return {"worlds": None, **data}
        return data

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        if (self.worlds is None) == (self.rollouts is None):
            raise ValueError("Set exactly one of worlds or rollouts.")
        return self

    def world_count(self, searched_actions: int) -> int:
        if self.worlds is not None:
            return self.worlds
        assert self.rollouts is not None
        return worlds_for_rollouts(self.rollouts, searched_actions)


@validated_dataclass(
    frozen=True,
    config=ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True),
)
class SearchConfig(SearchBudget):
    """One bot’s explicit Search configuration, shared by all launch paths."""

    algorithm: Literal["local_update"] = "local_update"
    belief: Literal["physical_deal"] = "physical_deal"
    # Academy's JSON configuration also has to round-trip through JavaScript.
    rollouts: int | None = Field(
        default=None, kw_only=True, ge=1, le=2**53 - 1, strict=True
    )
    worlds: int | None = Field(default=1, ge=1, le=1024, strict=True)
    depth: int = Field(default=1, ge=1, le=40, strict=True)
    decision_seconds: float = Field(default=30, gt=0, le=30, strict=True)
    alpha: float = Field(default=0.02, ge=0, strict=True)
    beta: float = Field(default=1, gt=0, strict=True)
    prior_floor: float = Field(default=0.01, ge=0, le=1, strict=True)


class SearchError(RuntimeError):
    """A named failure that commits no action and never selects a fallback."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


def search_unavailable(runner: PolicyRunner) -> str | None:
    reason = descriptor_search_unavailable(runner.base_descriptor)
    if reason:
        return reason
    if not all(
        callable(getattr(runner.session, name, None))
        for name in ("observation_layout", "evaluate")
    ):
        return "Search requires an observation layout and a batched policy and value evaluator."
    return None


def descriptor_search_unavailable(descriptor: PolicyDescriptor) -> str | None:
    if not descriptor.supports_search:
        reason = descriptor.search_reason
        if isinstance(reason, str) and reason:
            return reason
        return "This policy does not support Search."
    if descriptor.recurrent:
        return "Search requires evaluation from the current view alone."
    return None


def search_descriptor(
    base: PolicyDescriptor, spec: SearchConfig, *, source: str | None = None
) -> PolicyDescriptor:
    """One composition identity for admission, tables, history and Replay."""
    reason = descriptor_search_unavailable(base)
    if reason:
        raise SearchError("mirror_unavailable", reason)
    budget = (
        f"{spec.rollouts} rollouts/decision at depth {spec.depth}"
        if spec.rollouts is not None
        else f"{spec.worlds}×{spec.depth}"
    )
    return replace(
        base,
        name=f"{base.name} + search {budget}",
        runner=f"search/{source or search_source_identity()}",
        config={"base_policy": base.id, "mirror": asdict(spec)},
        base_policy=base,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def search_source_identity() -> str:
    """Bind both execution and numerical implementation to the composition."""
    directory = Path(__file__).parent
    files = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("search.py", "policy.py")
    }
    with Path(managym._managym.__file__).open("rb") as extension:
        files["native_extension"] = hashlib.file_digest(extension, "sha256").hexdigest()
    return _digest(files)


@dataclass(frozen=True)
class Root:
    """Worlds and nonnegative weights in sample order, actions in offer order.

    Seeds have shape [worlds, actions] and bind the independent policy draws
    to the sampler's world and original offer order.
    """

    viewer: int
    worlds: Sequence[managym.Env | managym.GameSnapshot]
    weights: Sequence[float]
    actions: Sequence[int]
    rollout_seeds: Sequence[Sequence[int]]

    @classmethod
    def from_physical_worlds(
        cls, viewer: int, worlds: Sequence[PhysicalSearchWorld], actions: Sequence[int]
    ) -> Root:
        """Give each physical draw equal weight and keep seeds keyed by original offer."""
        return cls(
            viewer,
            [world.snapshot for world in worlds],
            [1 / len(worlds)] * len(worlds),
            actions,
            [[world.branch_seeds[action] for action in actions] for world in worlds],
        )


@dataclass(frozen=True)
class RolloutValues:
    values: FloatArray  # [worlds, actions], signed for the root viewer
    pooled: FloatArray  # [actions], weighted over worlds
    by_depth: FloatArray  # [depth, worlds, actions], carrying finished results forward
    commands: NDArray[np.int64]
    terminal: NDArray[np.bool_]
    truncated_decisions: int
    # [worlds, actions], valid for nonterminal leaves
    leaf_turns: FloatArray | None = None


class DecisionRows(Protocol):
    """Packed live decisions a policy forwards in a format of its own."""

    def __len__(self) -> int: ...
    @property
    def action_counts(self) -> NDArray[np.int32]: ...
    @property
    def turns(self) -> NDArray[np.int32]: ...
    @property
    def action_capacity(self) -> int: ...
    def select(self, indexes: np.ndarray | slice) -> DecisionRows: ...
    def tables(self) -> dict[str, bytes]:
        """The packed bytes of one encoded decision, for exact comparison."""
        ...


@runtime_checkable
class DecisionFormat(Protocol):
    """Read `DecisionRows` for a policy that takes no fused v11 observation."""

    def register(
        self, vector: managym.VectorEnv, outcomes: dict[str, np.ndarray]
    ) -> None:
        """Register step outcomes only; rows are read after each step."""
        ...

    def read(
        self,
        vector: managym.VectorEnv,
        live: Sequence[bool],
        action_overflow: str,
    ) -> DecisionRows:
        """One row per live slot, in slot order."""
        ...

    def encode(self, env: managym.Env) -> DecisionRows:
        """The chooser's current decision."""
        ...

    def concatenate(self, selections: Sequence[DecisionRows]) -> DecisionRows: ...


# The batch type follows the layout given to `rollout_values`: an
# `ObservationBatch` for an `ObservationLayout`, else the format's rows.
Evaluate = Callable[[Any], tuple[NDArray[np.floating], NDArray[np.floating]]]
FORWARD_ROWS = 1024


def truncated_action_slots(
    vector: managym.VectorEnv,
    rows: Sequence[tuple[managym.ObservationBatch, int] | None],
    active: Sequence[bool],
    capacity: int,
) -> list[int]:
    """Read native offers only where the encoded row could have hit the cap."""
    counts: dict[managym.ObservationBatch, list[int]] = {}
    saturated = []
    for entry, live in zip(rows, active, strict=True):
        if not live or entry is None:
            saturated.append(False)
            continue
        batch, row = entry
        if batch not in counts:
            counts[batch] = batch.action_counts
        saturated.append(counts[batch][row] == capacity)
    return _slots_with_dropped_offers(vector, saturated, capacity)


def truncated_row_slots(
    vector: managym.VectorEnv, rows: DecisionRows, live: Sequence[bool]
) -> list[int]:
    """`truncated_action_slots` for `DecisionRows` read in live-slot order."""
    saturated = np.zeros(len(live), dtype=bool)
    saturated[np.flatnonzero(live)] = rows.action_counts == rows.action_capacity
    return _slots_with_dropped_offers(vector, saturated.tolist(), rows.action_capacity)


def _slots_with_dropped_offers(
    vector: managym.VectorEnv, saturated: list[bool], capacity: int
) -> list[int]:
    if not any(saturated):
        return []
    return [
        slot
        for slot, frame in enumerate(vector.semantic_decision_frames_json(saturated))
        if frame is not None and len(DecisionFrame.from_json(frame).offers) > capacity
    ]


def policy_probabilities(
    logits: NDArray[np.floating], counts: Sequence[int]
) -> list[FloatArray]:
    """Normalize each row over its complete legal offers, preserving exact zeros."""
    if logits.ndim != 2 or logits.shape[0] != len(counts):
        raise SearchError(
            "mirror_invalid_evaluation", "Policy rows differ from native offers."
        )
    sizes = np.asarray(counts)
    legal = np.arange(logits.shape[1]) < sizes[:, None]
    weights = logits.astype(np.float64)
    weights[~legal] = -np.inf
    # Finite maxima require support and reject NaN and +inf in legal offers.
    # Legal offers with -inf retain zero weight.
    peaks = weights.max(axis=1, keepdims=True, initial=-np.inf)
    if (sizes > logits.shape[1]).any() or not np.isfinite(peaks).all():
        raise SearchError("mirror_invalid_evaluation", "Invalid legal-action logits.")
    weights -= peaks
    np.exp(weights, out=weights)
    weights /= weights.sum(axis=1, keepdims=True)
    return [row[:size] for row, size in zip(weights, counts, strict=True)]


def restrict_prior(base: FloatArray, floor: float) -> tuple[FloatArray, list[int]]:
    """Keep the supported offers above the floor, or the highest prior."""
    actions = np.flatnonzero((base > 0) & (base >= floor)).tolist()
    if not actions:
        actions = [int(base.argmax())]
    restricted = np.zeros_like(base)
    restricted[actions] = base[actions]
    restricted /= restricted.sum()
    return restricted, actions


@dataclass
class RolloutSlots:
    branches: list[tuple[int, int]]  # (physical slot, logical branch), in slot order
    vector: managym.VectorEnv
    outcomes: dict[str, np.ndarray]
    active: list[bool]
    actions: list[int]
    native_seconds: tuple[float, float]

    def record_native_time(self, profiler: PhaseTimer) -> None:
        # Native clocks accumulate from snapshot load through the final ply.
        step, encode = self.vector.buffered_call_timings()
        profiler.record("step", step - self.native_seconds[0])
        profiler.record("encode", encode - self.native_seconds[1])
        self.native_seconds = step, encode


class _RolloutVectorCache:
    """Keep rollout vectors and their registered buffers for one collection."""

    def __init__(self) -> None:
        self.vectors: dict[
            tuple[bool, bool, int, str, int],
            tuple[
                managym.ObservationLayout | DecisionFormat,
                managym.VectorEnv,
                dict[str, np.ndarray],
            ],
        ] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.vectors.clear()


class PhaseTimer(Protocol):
    """Minimal nested timer interface compatible with `manabot.infra.profiler.Profiler`."""

    def track(self, label: str) -> AbstractContextManager[object]: ...
    def record(self, label: str, seconds: float) -> None: ...


def _phase(profiler: PhaseTimer | None, label: str) -> AbstractContextManager[object]:
    return profiler.track(label) if profiler is not None else nullcontext()


def rollout_values(
    roots: Sequence[Root],
    evaluate: Evaluate,
    layout: managym.ObservationLayout | DecisionFormat,
    *,
    depth: int,
    threads: int = 8,
    forward_rows: int = FORWARD_ROWS,
    action_overflow: str = "error",
    check: Callable[[], None],
    profiler: PhaseTimer | None = None,
    command_trace: list[list[int]] | None = None,
    _read_turns: Callable[[managym.ObservationBatch], FloatArray] | None = None,
    _turn_limits: Sequence[int] | None = None,
    _rollout_mana_payment: managym.ManaPayment | None = None,
    _vector_cache: _RolloutVectorCache | None = None,
) -> list[RolloutValues]:
    """Step one native Command per live branch and evaluate each ply's frontier.

    Terminal results use the native winner. At a cutoff, the next chooser's
    estimate is signed for the root viewer and carried forward. The internal
    turn cutoff uses one absolute native turn per root and reads the policy
    frontier. A `DecisionFormat` layout reads its own rows after each step
    and supplies their turns. Only forwards over the row bound split a
    frontier. Deadline
    checks bracket native steps and inference. An optional trace receives
    one row per ply in logical branch order, with -1 for inactive branches.
    """
    if depth < 1:
        raise ValueError("rollouts require positive depth")
    if forward_rows < 1:
        raise ValueError("rollouts require a positive forward row limit")
    if isinstance(layout, managym.ObservationLayout):
        fused, decisions = layout, None
    else:
        fused, decisions = None, layout
    if _turn_limits is not None:
        if len(_turn_limits) != len(roots):
            raise ValueError("turn cutoffs require one limit per root")
        if fused is not None and _read_turns is None:
            raise ValueError("turn cutoffs require a frontier turn reader")
    grouped: dict[tuple[bool, bool], list[tuple[int, managym.GameSnapshot]]] = {}
    weights_by_root: list[FloatArray] = []
    spans: list[slice] = []
    choices: list[int] = []
    viewers: list[int] = []
    branch_turn_limits: list[int] = []
    rngs: list[np.random.Generator] = []
    # The evaluator controls both branch seats even when the live game uses a
    # built-in opponent. Retain visible history without appending to memory.
    options = managym.RestoreOptions._rollout(mana_payment=_rollout_mana_payment)
    for root_index, root in enumerate(roots):
        weights = np.asarray(root.weights, dtype=np.float64)
        shape = (len(root.worlds), len(root.actions))
        if (
            root.viewer not in (0, 1)
            or not all(shape)
            or weights.shape != (shape[0],)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1)
        ):
            raise ValueError(
                "rollouts require a chooser, worlds, normalized weights and actions"
            )
        seeds = root.rollout_seeds
        if len(seeds) != shape[0] or any(len(row) != shape[1] for row in seeds):
            raise ValueError("rollout seeds must align with worlds and actions")
        start = len(choices)
        for row, source in enumerate(root.worlds):
            check()
            world = source.snapshot() if isinstance(source, managym.Env) else source
            if world.acting_player != root.viewer:
                raise ValueError("world does not have the root chooser")
            group = grouped.setdefault(
                (world.skip_trivial, world.decision_memory_include_own), []
            )
            for col, action in enumerate(root.actions):
                group.append((len(choices), world))
                choices.append(action)
                viewers.append(root.viewer)
                rngs.append(np.random.default_rng(seeds[row][col]))
        weights_by_root.append(weights)
        spans.append(slice(start, len(choices)))
        if _turn_limits is not None:
            branch_turn_limits.extend(
                [_turn_limits[root_index]] * (len(choices) - start)
            )

    pools = []
    with _phase(profiler, "load"):
        for (skip_trivial, include_own), group in grouped.items():
            check()
            count = len(group)
            key = (skip_trivial, include_own, id(layout), action_overflow, threads)
            existing = (
                _vector_cache.vectors.get(key) if _vector_cache is not None else None
            )
            if existing is not None and len(existing[2]["rewards"]) >= count:
                _, vector, outcomes = existing
                capacity = len(outcomes["rewards"])
            else:
                capacity = (
                    count if _vector_cache is None else 1 << (count - 1).bit_length()
                )
                outcomes = {
                    "rewards": np.zeros(capacity, dtype=np.float64),
                    "terminated": np.zeros(capacity, dtype=np.uint8),
                    "truncated": np.zeros(capacity, dtype=np.uint8),
                }
                vector = managym.VectorEnv(
                    capacity,
                    skip_trivial=skip_trivial,
                    decision_memory_include_own=include_own,
                    decision_events=fused is not None and fused.policy_history,
                    threads=min(threads, capacity),
                )
                if fused is not None:
                    vector.set_observation_layout(outcomes, fused, action_overflow)
                else:
                    assert decisions is not None
                    decisions.register(vector, outcomes)
                if _vector_cache is not None:
                    # Retain the layout so its id cannot be reused as a key.
                    _vector_cache.vectors[key] = (layout, vector, outcomes)

            # Spread small waves across native SlotRanges and sort by slot to
            # match the packed frontier order without gathering it again.
            partitions = min(threads, capacity)
            width, wider = divmod(capacity, partitions)
            wave_width, wave_wider = divmod(count, partitions)
            active = [False] * capacity
            actions = [0] * capacity
            loads = []
            branches = []
            group_iter = iter(group)
            for partition in range(partitions):
                start = partition * width + min(partition, wider)
                for slot in range(start, start + wave_width + (partition < wave_wider)):
                    index, world = next(group_iter)
                    active[slot] = True
                    actions[slot] = choices[index]
                    loads.append(managym.SlotLoad.snapshot(slot, world, options))
                    branches.append((slot, index))
            pool = RolloutSlots(
                branches,
                vector,
                outcomes,
                active,
                actions,
                vector.buffered_call_timings(),
            )
            vector._load_slots_unencoded(loads)
            pools.append(pool)
            if profiler is not None:
                pool.record_native_time(profiler)
            check()

    commands = np.zeros(len(choices), dtype=np.int64)
    truncated_decisions = np.zeros(len(choices), dtype=np.int64)
    terminal = np.zeros(len(choices), dtype=np.bool_)
    values = np.zeros(len(choices), dtype=np.float64)
    turns_known = decisions is not None or _read_turns is not None
    leaf_turns = np.zeros_like(values) if turns_known else None
    by_depth = np.empty((depth, len(choices)), dtype=np.float64)
    for ply in range(depth):
        rows: list[tuple[managym.ObservationBatch, int]] = []
        reads: list[DecisionRows] = []
        pending: list[tuple[RolloutSlots, int, int, int]] = []
        trace = [-1] * len(choices) if command_trace is not None else None
        for pool in pools:
            if not any(pool.active):
                continue
            check()
            if trace is not None:
                for slot, index in pool.branches:
                    if pool.active[slot]:
                        trace[index] = pool.actions[slot]
            pool.vector.step_into_buffers(pool.actions, pool.active)
            if profiler is not None:
                pool.record_native_time(profiler)
            check()
            if pool.outcomes["truncated"].any():
                raise SearchError(
                    "mirror_rollout_truncated",
                    "Rollout ended without an authoritative outcome.",
                )
            actors = pool.vector.current_agent_indices()
            winners = pool.vector.winner_indices()
            for slot, index in pool.branches:
                if not pool.active[slot]:
                    continue
                commands[index] += 1
                if pool.outcomes["terminated"][slot]:
                    pool.active[slot] = False
                    terminal[index] = True
                    winner = winners[slot]
                    values[index] = (
                        0 if winner < 0 else (1 if winner == viewers[index] else -1)
                    )
            overflowing: list[int] = []
            if fused is not None:
                slot_rows = pool.vector._active_observation_rows(pool.active)
                if action_overflow == "first-legal":
                    overflowing = truncated_action_slots(
                        pool.vector, slot_rows, pool.active, fused.limits.actions
                    )
                for slot, index in pool.branches:
                    if pool.active[slot]:
                        row = slot_rows[slot]
                        assert row is not None
                        rows.append(row)
                        pending.append((pool, slot, index, actors[slot]))
            elif any(pool.active):
                assert decisions is not None
                with _phase(profiler, "encode"):
                    read = decisions.read(pool.vector, pool.active, action_overflow)
                reads.append(read)
                if action_overflow == "first-legal":
                    overflowing = truncated_row_slots(pool.vector, read, pool.active)
                for slot, index in pool.branches:
                    if pool.active[slot]:
                        pending.append((pool, slot, index, actors[slot]))
            if overflowing:
                by_slot = dict(pool.branches)
                for slot in overflowing:
                    truncated_decisions[by_slot[slot]] += 1
        if command_trace is not None and trace is not None:
            command_trace.append(trace)

        continued = False
        frontier = decisions.concatenate(reads) if reads else None
        for start in range(0, len(pending), forward_rows):
            check()
            size = min(forward_rows, len(pending) - start)
            if frontier is not None:
                with _phase(profiler, "gather"):
                    batch = frontier.select(slice(start, start + size))
                turns = batch.turns
            else:
                with _phase(profiler, "gather"):
                    chunk = rows[start : start + size]
                    batch = chunk[0][0]
                    # Vector writes already share one packed allocation and row
                    # order. Gather only when finished rows, mixed slot layouts or
                    # chunking make the frontier a proper selection.
                    if batch.batch_size != len(chunk) or any(
                        source is not batch or row != at
                        for at, (source, row) in enumerate(chunk)
                    ):
                        batch = batch.gather(chunk)
                turns = _read_turns(batch) if _read_turns is not None else None
            logits, estimates = evaluate(batch)
            check()
            if estimates.shape != (size,) or not np.isfinite(estimates).all():
                raise SearchError("mirror_numerical_failure", "Invalid rollout values.")
            with _phase(profiler, "sample"):
                probabilities = policy_probabilities(logits, batch.action_counts)
                for row, ((pool, slot, index, actor), p, estimate) in enumerate(
                    zip(
                        pending[start : start + forward_rows],
                        probabilities,
                        estimates,
                        strict=True,
                    )
                ):
                    values[index] = estimate if actor == viewers[index] else -estimate
                    if turns is not None:
                        turn = turns[row]
                        leaf_turns[index] = turn
                        if (
                            _turn_limits is not None
                            and turn >= branch_turn_limits[index]
                        ):
                            pool.active[slot] = False
                            continue
                    if ply + 1 < depth:
                        pool.actions[slot] = int(rngs[index].choice(len(p), p=p))
                        continued = True

        by_depth[ply] = values
        if not continued:
            by_depth[ply + 1 :] = values
            break

    results = []
    for root, weights, span in zip(roots, weights_by_root, spans, strict=True):
        shape = (len(root.worlds), len(root.actions))
        matrix = values[span].reshape(shape)
        results.append(
            RolloutValues(
                matrix,
                weights @ matrix,
                by_depth[:, span].reshape(depth, *shape),
                commands[span].reshape(shape),
                terminal[span].reshape(shape),
                int(truncated_decisions[span].sum()),
                leaf_turns[span].reshape(shape) if leaf_turns is not None else None,
            )
        )
    return results


def search_decision(
    runner: PolicyRunner,
    env: managym.Env,
    obs: managym.Observation,
    spec: SearchConfig,
    *,
    seed: int,
) -> SearchDecision:
    """Return the last completed stage for the runner's bound Command."""
    started = time.perf_counter()
    completed: SearchDecision | None = None
    try:
        for completed in search_decision_stages(runner, env, obs, spec, seed=seed):
            pass
    except SearchError as exc:
        if completed is None or exc.reason != "mirror_deadline_exceeded":
            raise
        assert completed.mirror is not None
        return replace(
            completed,
            mirror=replace(completed.mirror, seconds=time.perf_counter() - started),
        )
    assert completed is not None
    return completed


@dataclass(frozen=True)
class PhysicalSearchWorld:
    snapshot: managym.GameSnapshot
    seed: int
    branch_seeds: list[int]


_WORLD_SEED_SALT = 0x345ABC
_ROLLOUT_SEED_SALT = 0x98BCDA


def physical_search_worlds(
    env: managym.Env,
    frame: DecisionFrame,
    viewer_hash: str,
    *,
    seed: int,
    check: Callable[[], None],
) -> Iterator[PhysicalSearchWorld]:
    """Sample in prefix order, with independent policy draws by native offer."""
    viewer = frame.actor
    world_rng = np.random.default_rng(seed ^ _WORLD_SEED_SALT)
    rollout_rng = np.random.default_rng(seed ^ _ROLLOUT_SEED_SALT)
    while True:
        check()
        world_seed = int(world_rng.integers(0, 2**63))
        world = env.clone_env()
        try:
            world.determinize(seed=world_seed, perspective=viewer)
        except managym.AgentError as exc:
            raise SearchError("mirror_world_unavailable", str(exc)) from exc
        if (
            world.semantic_viewer_state_hash(viewer) != viewer_hash
            or DecisionFrame.from_json(world.semantic_decision_frame_json()).offers
            != frame.offers
        ):
            raise SearchError(
                "mirror_world_mismatch",
                "Sampled world changed the viewer or legal offers.",
            )
        yield PhysicalSearchWorld(
            world.snapshot(),
            world_seed,
            rollout_rng.integers(0, 2**63, size=len(frame.offers)).tolist(),
        )


def sample_search_target(target: FloatArray, *, seed: int) -> int:
    """Draw from the same uniform variate for every stage of a decision."""
    draw = np.random.default_rng(seed ^ 0xABCDEF).random()
    supported = np.flatnonzero(target > 0)
    # The cumulative sum can end just below one by roundoff.
    at = min(
        int(np.searchsorted(np.cumsum(target[supported]), draw, side="right")),
        len(supported) - 1,
    )
    return int(supported[at])


def search_decision_stages(
    runner: PolicyRunner,
    env: managym.Env,
    obs: managym.Observation,
    spec: SearchConfig,
    *,
    seed: int,
    probe_worlds: int = 16,
    threads: int = 8,
) -> Iterator[SearchDecision]:
    """Yield completed stages sharing one sample prefix and a decision deadline."""
    from managym.policy import _widen_offer_limits, encode_policy_observations

    unavailable = search_unavailable(runner)
    if unavailable:
        raise SearchError("mirror_unavailable", unavailable)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Search seed must be an unsigned 64-bit integer.")
    if probe_worlds < 1:
        raise ValueError("Search requires a positive probe size.")
    viewer = runner.seat
    if env.current_agent_index() != viewer or int(obs.agent.player_index) != viewer:
        raise SearchError(
            "mirror_invalid_view", "Search requires the chooser's current view."
        )
    started = time.perf_counter()
    deadline = started + spec.decision_seconds

    def check() -> None:
        if time.perf_counter() >= deadline:
            raise SearchError(
                "mirror_deadline_exceeded",
                "Search reached its time limit. Retry the pending decision explicitly.",
            )

    try:
        constraints = json.loads(env.hidden_hand_constraints_json(viewer))
    except managym.AgentError as exc:
        raise SearchError("mirror_world_unavailable", str(exc)) from exc
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    viewer_hash = env.semantic_viewer_state_hash(viewer)
    source = cast("SearchPolicySession", runner.session)
    layout = source.observation_layout()

    def evaluate(
        batch: managym.ObservationBatch | DecisionRows,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        check()
        logits, values = source.evaluate(batch)
        check()
        if values.shape != (len(batch.action_counts),) or not np.all(
            np.abs(values) <= 1
        ):
            raise SearchError(
                "mirror_invalid_evaluation",
                "Search requires signed outcome values in [-1, 1].",
            )
        return logits, values

    rollout_layout: managym.ObservationLayout | DecisionFormat
    if isinstance(layout, managym.ObservationLayout):
        root_batch = encode_policy_observations([obs], layout)
        # Rollouts may encounter wider decisions in vectors with one fixed layout.
        default_limits = managym.ObservationLimits()
        rollout_layout = _widen_offer_limits(
            root_batch.layout, default_limits.actions, default_limits.relations
        )
    else:
        root_batch = layout.encode(env)
        rollout_layout = layout
    logits, estimates = evaluate(root_batch)
    (base,) = policy_probabilities(logits, root_batch.action_counts)
    root_value = float(estimates[0])
    if len(frame.offers) != len(base):
        raise SearchError(
            "mirror_invalid_evaluation", "Policy rows differ from native offers."
        )
    restricted, actions = restrict_prior(base, spec.prior_floor)
    reference = np.full(len(base), 1 / len(base))
    samples = physical_search_worlds(env, frame, viewer_hash, seed=seed, check=check)
    evidence: list[dict[str, int | float | bool]] = []
    sums = np.zeros(len(actions), dtype=np.float64)
    completed = 0
    source_id = runner.search_runtime or search_source_identity()
    session_identity = getattr(source, "runner_identity", None)
    evaluator = (
        session_identity
        if isinstance(session_identity, str)
        else runner.base_descriptor.runner
    )
    if len(actions) == 1:
        stages = [0]
    else:
        world_count = spec.world_count(len(actions))
        stages = (
            [probe_worlds, world_count] if probe_worlds < world_count else [world_count]
        )
    for total in stages:
        worlds = list(islice(samples, total - completed))
        values = np.full_like(base, np.nan)
        if worlds:
            root = Root.from_physical_worlds(viewer, worlds, actions)
            (result,) = rollout_values(
                [root],
                evaluate,
                rollout_layout,
                depth=spec.depth,
                threads=threads,
                check=check,
            )
            for row, world in enumerate(worlds):
                sums += result.values[row]
                for col, action in enumerate(actions):
                    evidence.append(
                        {
                            "world_seed": world.seed,
                            "rollout_seed": root.rollout_seeds[row][col],
                            "action": action,
                            "commands": int(result.commands[row, col]),
                            "value": float(result.values[row, col]),
                            "terminal": bool(result.terminal[row, col]),
                        }
                    )
            values[actions] = sums / total
            try:
                target = regularized_update(
                    restricted, values, reference, alpha=spec.alpha, beta=spec.beta
                )
            except ValueError as exc:
                raise SearchError("mirror_numerical_failure", str(exc)) from exc
            searched = actions
        else:
            target = restricted
            searched = []

        scores = [float(value) if np.isfinite(value) else None for value in values]
        receipt = {
            "schema": "managym.mirror-search/v1",
            "policy": runner.base_descriptor.id,
            "evaluator": evaluator,
            "source": source_id,
            "spec": asdict(spec),
            "seed": seed,
            "viewer": viewer,
            "viewer_state_hash": viewer_hash,
            "belief": NATIVE_PHYSICAL_BELIEF,
            "constraints": constraints,
            "base": base.tolist(),
            "values": scores,
            "reference": reference.tolist(),
            "target": target.tolist(),
            "searched_actions": searched,
            "rollouts": evidence,
        }
        receipt_sha256 = _digest(receipt)
        check()
        completed = total
        yield SearchDecision(
            action=sample_search_target(target, seed=seed),
            probabilities=target.tolist(),
            value=root_value,
            value_semantic="signed_outcome",
            search_scores=scores,
            belief=BeliefSummary(
                NATIVE_PHYSICAL_BELIEF, _digest(constraints), 1.0, total
            ),
            mirror=SearchSummary(
                algorithm=MIRROR_METHOD,
                worlds=total,
                depth=spec.depth,
                alpha=spec.alpha,
                beta=spec.beta,
                rollouts=len(evidence),
                decision_seconds=spec.decision_seconds,
                seconds=time.perf_counter() - started,
                seed=f"{seed:016x}",
                prior=base.tolist(),
                receipt_sha256=receipt_sha256,
                searched_actions=searched,
                evaluator=evaluator,
            ),
        )
