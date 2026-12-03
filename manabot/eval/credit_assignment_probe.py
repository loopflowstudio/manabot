"""Offline diagnostics on frozen self-play decisions.

Branch credit is estimated along the root viewer's own continuation. Filter
replay uses the same host returns and magnitude quantile as damped updates.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np

from manabot.env.observation import ACTION_TYPE_DIM, ObservationSpace
from manabot.eval.agents import Sampler
from manabot.eval.policy_games import (
    DecisionWave,
    Evaluate,
    PolicyGame,
    Prepare,
    play_policy_games,
)
from manabot.policy.cast_timing import (
    CAST_TIMING_BUCKETS,
    CastTimingBucket,
    cast_timing_rows,
)
from manabot.policy.credit_clock import Clock, clock_counter, trace_name
from manabot.policy.returns import selection_mask, terminal_distances, transition_gae
import managym
from managym.enums import ActionEnum

TRACE_SETTINGS: tuple[tuple[Clock, float], ...] = (
    ("decision", 0.50),
    ("decision", 0.85),
    ("own-turn", 0.00),
    ("own-turn", 0.10),
    ("own-turn", 0.30),
    ("own-turn", 0.50),
    ("phase-segment", 0.50),
    ("phase-segment", 0.70),
    ("game-turn", 0.50),
    ("game-turn", 0.70),
    ("non-pass", 0.50),
)
BASELINE_TRACE = trace_name("decision", 0.50)
FILTER_FRACTION = 0.25
FILTER_FLOOR = 0.01
# The arena's ordinary per-game command limit.
MAX_GAME_STEPS = 10_000


@dataclass(frozen=True)
class CreditRows:
    """Same-viewer [T,E] rows and the explicit bootstrap coordinates, if any."""

    rewards: np.ndarray
    values: np.ndarray
    dones: np.ndarray
    bootstrap_values: np.ndarray
    clock_readings: np.ndarray
    action_types: np.ndarray
    bootstrap_indexes: np.ndarray | None = None

    def advantages(self) -> dict[str, np.ndarray]:
        counters = {
            clock: clock_counter(clock, self.clock_readings, self.action_types)
            for clock, _ in TRACE_SETTINGS
        }
        return {
            trace_name(clock, lam): transition_gae(
                self.rewards,
                self.values,
                self.dones,
                self.bootstrap_values,
                gamma=1.0,
                lam=lam,
                bootstrap_indexes=self.bootstrap_indexes,
                counter=counters[clock],
            )[0]
            for clock, lam in TRACE_SETTINGS
        }


@dataclass(frozen=True)
class TimingRoot:
    timing: CastTimingBucket
    snapshot: managym.GameSnapshot
    game: PolicyGame
    value: float
    readings: tuple[int, ...]
    cast: int
    passing: int

    @property
    def seat(self) -> int:
        seat = self.snapshot.acting_player
        assert seat in (0, 1)
        return seat


@dataclass(frozen=True)
class PolicyEvaluation:
    """One framework's shared host preparation and logits/value forward."""

    space: ObservationSpace
    prepare: Prepare
    forward: Evaluate

    def sampler(self) -> Sampler:
        return Sampler(
            checkpoint_key="probe", forward=lambda inputs: self.forward(inputs)[0]
        )


def sample_roots(
    policy: PolicyEvaluation,
    games: Iterable[Sequence[PolicyGame]],
    *,
    count: int,
    rng: np.random.Generator,
) -> tuple[list[TimingRoot], Counter[str]]:
    """Reservoir-sample one root per timing per game, filling balanced quotas."""
    quotas = dict(
        zip(
            CAST_TIMING_BUCKETS,
            (count // 3 + (i < count % 3) for i in range(3)),
            strict=True,
        )
    )
    chosen: dict[CastTimingBucket, list[TimingRoot]] = {
        bucket: [] for bucket in CAST_TIMING_BUCKETS
    }
    failures: Counter[str] = Counter()
    for batch in games:
        reservoirs: list[dict[CastTimingBucket, TimingRoot]] = [{} for _ in batch]
        seen: Counter[tuple[int, CastTimingBucket]] = Counter()

        def visit(vector: managym.VectorEnv, wave: DecisionWave) -> None:
            buckets = cast_timing_rows(wave.rows, np.arange(len(wave.slots)))
            replacements: dict[int, tuple[int, CastTimingBucket]] = {}
            for row, (slot, bucket) in enumerate(
                zip(wave.slots.tolist(), buckets, strict=True)
            ):
                if bucket is None or len(chosen[bucket]) >= quotas[bucket]:
                    continue
                key = (slot, bucket)
                seen[key] += 1
                if rng.integers(seen[key]) == 0:
                    replacements[slot] = row, bucket
            if replacements:
                snapshots = vector.snapshot_slots(
                    [i in replacements for i in range(len(batch))]
                )
                readings = vector._acting_player_clocks(list(replacements))
                casts = wave.offers(ActionEnum.PRIORITY_CAST_SPELL)
                passes = wave.offers(ActionEnum.PRIORITY_PASS_PRIORITY)
                assert wave.values is not None
                for (slot, (row, bucket)), clocks in zip(
                    replacements.items(), readings, strict=True
                ):
                    snapshot = snapshots[slot]
                    assert snapshot is not None
                    legal_casts = np.flatnonzero(casts[row])
                    (passing,) = np.flatnonzero(passes[row])
                    cast = legal_casts[np.argmax(wave.logits[row, legal_casts])]
                    reservoirs[slot][bucket] = TimingRoot(
                        bucket,
                        snapshot,
                        batch[slot],
                        float(wave.values[row]),
                        tuple(clocks),
                        int(cast),
                        int(passing),
                    )

        outcomes = play_policy_games(
            policy.space,
            batch,
            rng.bit_generator.random_raw(len(batch)).tolist(),
            policy.sampler(),
            policy.prepare,
            visit,
            max_steps=MAX_GAME_STEPS,
            evaluate=policy.forward,
        )
        for reservoir, outcome in zip(reservoirs, outcomes, strict=True):
            if outcome.failure:
                failures[outcome.failure] += 1
                continue
            for bucket, root in reservoir.items():
                if len(chosen[bucket]) < quotas[bucket]:
                    chosen[bucket].append(root)
        if sum(map(len, chosen.values())) == count:
            break
    return [root for bucket in CAST_TIMING_BUCKETS for root in chosen[bucket]], failures


@dataclass(frozen=True)
class PairedCredit:
    timing: CastTimingBucket
    # Both axes cover the same retained seeds. Column 0 casts, column 1 passes.
    outcomes: np.ndarray
    wins: np.ndarray
    root_value: float
    advantages: dict[str, np.ndarray]


type Reading = tuple[float, tuple[int, ...], int]


def branch_credit(
    policy: PolicyEvaluation,
    root: TimingRoot,
    seeds: list[int],
    sampling_seeds: list[int],
    *,
    max_steps: int = MAX_GAME_STEPS,
) -> tuple[PairedCredit | None, Counter[str]]:
    """Settle both actions at a root, then estimate credit over complete pairs."""
    seat = root.seat
    actions = (root.cast, root.passing)
    starts = [
        managym.SlotLoad.snapshot(
            pair * 2 + branch,
            root.snapshot,
            managym.RestoreOptions.shuffle_libraries(seed, forced_first_action=action),
        )
        for pair, seed in enumerate(seeds)
        for branch, action in enumerate(actions)
    ]
    # Restore applies the forced action. Its pre-action critic and counters are
    # the original root readings, also when the forced action ends the game.
    traces: list[list[Reading]] = [
        [(root.value, root.readings, int(kind))]
        for _ in seeds
        for kind in (ActionEnum.PRIORITY_CAST_SPELL, ActionEnum.PRIORITY_PASS_PRIORITY)
    ]

    def visit(vector: managym.VectorEnv, wave: DecisionWave) -> None:
        rows = np.flatnonzero(wave.actors == seat)
        slots = wave.slots[rows].tolist()
        if slots:
            readings = vector._acting_player_clocks(slots)
            types = wave.rows.action_columns(
                rows, wave.actions[rows], range(ACTION_TYPE_DIM)
            ).argmax(-1)
            assert wave.values is not None
            for slot, value, clocks, kind in zip(
                slots, wave.values[rows], readings, types, strict=True
            ):
                traces[slot].append((float(value), tuple(clocks), int(kind)))

    settled = play_policy_games(
        policy.space,
        [root.game] * len(starts),
        [seed for seed in sampling_seeds for _ in actions],
        policy.sampler(),
        policy.prepare,
        visit,
        max_steps=max_steps - 1,
        evaluate=policy.forward,
        branches=starts,
    )
    failures: Counter[str] = Counter(
        outcome.failure for outcome in settled if outcome.failure
    )
    pairs = [
        i
        for i in range(len(seeds))
        if not (settled[2 * i].failure or settled[2 * i + 1].failure)
    ]
    failures["pairs"] = len(seeds) - len(pairs)
    if not pairs:
        return None, failures
    valid = [slot for pair in pairs for slot in (2 * pair, 2 * pair + 1)]
    wins = np.asarray([settled[i].winner == seat for i in valid]).reshape(-1, 2)
    outcomes = wins.astype(float) - np.asarray(
        [settled[i].winner == 1 - seat for i in valid]
    ).reshape(-1, 2)
    selected = [traces[i] for i in valid]
    offsets = np.cumsum([0, *(len(trace) for trace in selected)])
    values, readings, action_types = zip(
        *(entry for trace in selected for entry in trace), strict=True
    )
    rewards = np.zeros((len(values), 1), dtype=np.float64)
    rewards[offsets[1:] - 1, 0] = outcomes.ravel()
    dones = np.zeros(rewards.shape, bool)
    dones[offsets[1:] - 1, 0] = True
    credit = CreditRows(
        rewards,
        np.asarray(values)[:, None],
        dones,
        np.zeros(1),
        np.asarray(readings, np.int64)[:, None],
        np.asarray(action_types)[:, None],
    )
    return PairedCredit(
        root.timing,
        outcomes,
        wins,
        root.value,
        {
            name: advantages[offsets[:-1], 0].reshape(-1, 2)
            for name, advantages in credit.advantages().items()
        },
    ), failures


class CreditError(TypedDict):
    bias: float
    bias_squared: float
    variance: float
    mse: float


def credit_error(
    advantages: np.ndarray, outcomes: np.ndarray, root_value: float
) -> CreditError:
    """Finite-K unbiased squared bias around E[outcome] - V(root).

    The same continuation supplies A and z, so the squared-bias correction
    uses Var(A - z), including their covariance. The estimate can be negative.
    """
    errors = advantages - (outcomes - root_value)
    bias = float(errors.mean())
    bias_squared = bias**2 - float(errors.var(ddof=1)) / len(errors)
    variance = float(advantages.var(ddof=1))
    return CreditError(
        bias=bias,
        bias_squared=bias_squared,
        variance=variance,
        mse=bias_squared + variance,
    )


class TraceError(TypedDict):
    bias: float | None
    bias_squared: float | None
    variance: float | None
    mse: float | None


class BranchTrace(TraceError):
    by_action: dict[Literal["cast", "pass"], TraceError]
    sign_agreement: float | None


class BranchSummary(TypedDict):
    roots: int
    paired_rollouts: int
    roots_with_variance: int
    q_cast_minus_pass: float | None
    q_paired_se: float | None
    win_probability_delta_pp: float | None
    win_probability_paired_se_pp: float | None
    traces: dict[str, BranchTrace]


def branch_summary(roots: Sequence[PairedCredit]) -> dict[str, BranchSummary]:
    """Average root-level estimates equally within every phase and action."""
    groups = {"overall": list(roots)} | {
        bucket: [root for root in roots if root.timing == bucket]
        for bucket in CAST_TIMING_BUCKETS
    }
    summary: dict[str, BranchSummary] = {}
    for label, rows in groups.items():
        q = np.array(
            [(root.outcomes[:, 0] - root.outcomes[:, 1]).mean() for root in rows]
        )
        pp = np.array(
            [100 * (root.wins[:, 0].mean() - root.wins[:, 1].mean()) for root in rows]
        )
        with_variance = [root for root in rows if len(root.outcomes) >= 2]
        traces: dict[str, BranchTrace] = {}
        for clock, lam in TRACE_SETTINGS:
            name = trace_name(clock, lam)
            cast, passing = (
                [
                    credit_error(
                        root.advantages[name][:, col],
                        root.outcomes[:, col],
                        root.root_value,
                    )
                    for root in with_variance
                ]
                for col in range(2)
            )
            agreement = [
                np.sign(
                    root.advantages[name][:, 0].mean()
                    - root.advantages[name][:, 1].mean()
                )
                == np.sign(delta)
                for root, delta in zip(rows, q, strict=True)
            ]
            traces[name] = BranchTrace(
                **mean_error(cast + passing),
                by_action={"cast": mean_error(cast), "pass": mean_error(passing)},
                sign_agreement=float(np.mean(agreement)) if agreement else None,
            )
        summary[label] = BranchSummary(
            roots=len(rows),
            paired_rollouts=sum(len(root.outcomes) for root in rows),
            roots_with_variance=len(with_variance),
            q_cast_minus_pass=float(q.mean()) if len(rows) else None,
            q_paired_se=float(q.std(ddof=1) / np.sqrt(len(rows)))
            if len(rows) > 1
            else None,
            win_probability_delta_pp=float(pp.mean()) if len(rows) else None,
            win_probability_paired_se_pp=float(pp.std(ddof=1) / np.sqrt(len(rows)))
            if len(rows) > 1
            else None,
            traces=traces,
        )
    return summary


def mean_error(errors: list[CreditError]) -> TraceError:
    def average(
        metric: Literal["bias", "bias_squared", "variance", "mse"],
    ) -> float | None:
        return float(np.mean([row[metric] for row in errors])) if errors else None

    return TraceError(
        bias=average("bias"),
        bias_squared=average("bias_squared"),
        variance=average("variance"),
        mse=average("mse"),
    )


class Retention(TypedDict):
    rows: int
    retained: int
    retention_rate: float | None
    advantage_mean: float | None
    retained_advantage_mean: float | None


class FilterResult(TypedDict):
    overall: Retention
    action_type: dict[str, Retention]
    terminal_distance: dict[str, Retention]
    round_position: dict[str, Retention]
    cast_timing: dict[str, Retention]


class FilterTrace(TypedDict):
    advantage_std: float
    advantage_scale: float | None
    filters: dict[str, FilterResult]


class FilterReplay(TypedDict):
    rows: int
    rounds: int
    round_size_mean: float
    round_size_row_weighted: float
    bootstrapped_tail_fraction: float
    traces: dict[str, FilterTrace]


def round_positions(
    readings: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return observed own-turn lengths and position bins for packed [T,1] rows.

    Starts and cuts may leave partial rounds. A singleton belongs to "first".
    The three interior bins divide the relative positions into thirds.
    """
    own_turns = clock_counter("own-turn", readings, None)
    assert own_turns is not None
    starts = np.r_[
        0, np.flatnonzero(ends[:-1, 0] | (np.diff(own_turns[:, 0]) != 0)) + 1
    ]
    sizes = np.diff(np.r_[starts, len(ends)])
    offset = np.arange(len(ends)) - np.repeat(starts, sizes)
    last = np.repeat(sizes - 1, sizes)
    fraction = offset / np.maximum(last, 1)
    return sizes, np.select(
        [offset == 0, offset == last, fraction < 1 / 3, fraction < 2 / 3],
        ["first", "last", "early", "mid"],
        default="late",
    )


def retention(advantages: np.ndarray, selected: np.ndarray) -> Retention:
    return Retention(
        rows=len(advantages),
        retained=int(selected.sum()),
        retention_rate=float(selected.mean()) if len(selected) else None,
        advantage_mean=float(advantages.mean()) if len(advantages) else None,
        retained_advantage_mean=float(advantages[selected].mean())
        if selected.any()
        else None,
    )


def filter_replay(
    credit: CreditRows, timing: Sequence[CastTimingBucket | None]
) -> FilterReplay:
    """Compare inclusive 75th-percentile actor filters on a packed collector batch."""
    ends = credit.dones
    cuts = (
        credit.bootstrap_indexes >= 0
        if credit.bootstrap_indexes is not None
        else np.zeros_like(ends)
    )
    sizes, positions = round_positions(credit.clock_readings, ends | cuts)
    distances = terminal_distances(ends, cuts).ravel()
    action_types = credit.action_types.ravel()
    timing_rows = np.asarray(timing, dtype=object)
    labels = np.select(
        [distances == 0, (distances > 0) & (distances <= 4), distances >= 5],
        ["terminal", "1-4", "5+"],
        default="censored",
    )
    action_masks = {
        ActionEnum(int(kind)).name.lower(): action_types == kind
        for kind in np.unique(action_types)
    }
    position_masks = {
        key: positions == key for key in ("first", "early", "mid", "late", "last")
    }
    distance_masks = {
        key: labels == key for key in ("terminal", "1-4", "5+", "censored")
    }
    timing_masks = {key: timing_rows == key for key in CAST_TIMING_BUCKETS}

    def select(values: np.ndarray, strata: Iterable[np.ndarray]) -> np.ndarray:
        kept = np.zeros(values.shape, bool)
        for mask in strata:
            if mask.any():
                kept[mask] = selection_mask(
                    values[mask], "quantile", FILTER_FRACTION, FILTER_FLOOR
                )
        return kept

    traces = credit.advantages()
    all_rows = np.ones(len(action_types), bool)
    baseline = traces[BASELINE_TRACE].ravel()
    decoupled = select(baseline, [all_rows])
    # Both means use the same retained rows, so their row counts cancel.
    baseline_magnitude = float(np.abs(baseline[decoupled]).sum(dtype=np.float64))
    readouts: dict[str, FilterTrace] = {}
    for name, raw in traces.items():
        advantages = raw.ravel()
        magnitude = float(np.abs(advantages[decoupled]).sum(dtype=np.float64))
        filters: dict[str, FilterResult] = {}
        for kind, retained in (
            ("global", select(advantages, [all_rows])),
            ("decoupled", decoupled),
            ("action_type", select(advantages, action_masks.values())),
            ("within_round", select(advantages, position_masks.values())),
        ):

            def slices(masks: dict[str, np.ndarray]) -> dict[str, Retention]:
                return {
                    key: retention(advantages[mask], retained[mask])
                    for key, mask in masks.items()
                }

            filters[kind] = FilterResult(
                overall=retention(advantages, retained),
                action_type=slices(action_masks),
                terminal_distance=slices(distance_masks),
                round_position=slices(position_masks),
                cast_timing=slices(timing_masks),
            )
        readouts[name] = FilterTrace(
            advantage_std=float(advantages.std(dtype=np.float64)),
            advantage_scale=baseline_magnitude / magnitude if magnitude > 0 else None,
            filters=filters,
        )
    return FilterReplay(
        rows=len(ends),
        rounds=len(sizes),
        round_size_mean=float(sizes.mean()),
        round_size_row_weighted=float(np.average(sizes, weights=sizes)),
        bootstrapped_tail_fraction=float(cuts.sum() / (ends.sum() + cuts.sum())),
        traces=readouts,
    )
