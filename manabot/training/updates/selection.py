"""Censored rollout diagnostics of the player's advantage selection.

Each source applies the magnitude filter to its eligible rows.
Host diagnostics group the result by source, action type, terminal distance and
the timing of passes with a castable spell.

Distances count same-viewer transitions to a terminal observed in this batch.
Unfinished tails are unknown, never labeled distant or terminal. Residuals are
lambda-target minus collection prediction, not independent ground-truth error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike
from torch import Tensor

from manabot.backends.torch import arrays, rl
from manabot.policy.cast_timing import (
    CAST_TIMING_BUCKETS,
    CastTimingBucket,
    sampled_pass_timing,
)
from manabot.policy.returns import TrajectoryBoundaries, magnitude_quantile, quantile
from manabot.policy.spans import ObservationSelection
from manabot.training.rollout.adaptive import AdaptiveDiagnostics
from manabot.training.updates.health import NumericalHealth

_QUARTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
_SOURCES = ("fresh", "snapshot")
_DECILES = 10


class SourceDiagnostics(TypedDict):
    eligible: int
    retained: int
    critic_rows: int
    retention_rate: NotRequired[float]
    threshold: NotRequired[float]


@dataclass(frozen=True)
class SourceSelection:
    source: str
    eligible: int
    retained: int
    threshold: float | None
    floor_binds: bool | None

    def diagnostics(self, critic_rows: int) -> SourceDiagnostics:
        result = SourceDiagnostics(
            eligible=self.eligible, retained=self.retained, critic_rows=critic_rows
        )
        if self.eligible:
            result["retention_rate"] = self.retained / self.eligible
        if self.threshold is not None:
            result["threshold"] = self.threshold
        return result


def source_diagnostics(
    summaries: tuple[SourceSelection, ...],
    sources: np.ndarray | None,
    critic_rows: np.ndarray,
) -> dict[str, SourceDiagnostics]:
    """Add unique critic rows to the actor selection summary of each source."""
    counts = (
        (critic_rows.size, 0)
        if sources is None
        else np.bincount(sources.ravel()[critic_rows], minlength=len(_SOURCES))
    )
    return {
        s.source: s.diagnostics(int(counts[_SOURCES.index(s.source)]))
        for s in summaries
    }


def select_sources(
    advantages: Tensor,
    eligible: np.ndarray,
    sources: np.ndarray | None,
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
    *,
    action_types: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[SourceSelection, ...]]:
    """Rank within each source and optionally within each sampled action type."""
    source_ids = (0,) if sources is None else np.unique(sources)
    types = None if action_types is None else action_types.ravel()
    if action_types is not None and action_types.shape != eligible.shape:
        raise ValueError("action types must match eligible rows")
    parts: list[np.ndarray] = []
    summaries: list[SourceSelection] = []
    flat = advantages.flatten()
    for source in source_ids:
        rows = np.flatnonzero(
            eligible if sources is None else eligible & (sources == source)
        )
        cutoff = None
        retained = 0
        if types is None:
            groups = (rows,) if len(rows) else ()
        else:
            row_types = types[rows]
            groups = tuple(rows[row_types == action] for action in np.unique(row_types))
        for group in groups:
            values = (
                flat
                if len(group) == eligible.size
                else flat[arrays.from_numpy(group, flat.device)]
            )
            indexes, empirical = rl.selected_magnitudes(values, kind, fraction, minimum)
            if types is None:
                cutoff = empirical
            kept = group[arrays.to_numpy(indexes)]
            retained += len(kept)
            parts.append(kept)
        summaries.append(
            SourceSelection(
                _SOURCES[source],
                len(rows),
                retained,
                None if cutoff is None else max(cutoff, minimum),
                None if cutoff is None else minimum > cutoff,
            )
        )
    if not parts:
        return np.empty(0, dtype=np.intp), tuple(summaries)
    order = parts[0]
    if types is not None or len(parts) > 1:
        order = np.sort(np.concatenate(parts))
        if types is None and kind == "top_count":
            order = order[
                np.argsort(-np.abs(arrays.to_numpy(flat)[order]), kind="stable")
            ]
    return order, tuple(summaries)


class FreshCriticBrier(TypedDict):
    overall: float
    decile_0: NotRequired[float]
    decile_1: NotRequired[float]
    decile_2: NotRequired[float]
    decile_3: NotRequired[float]
    decile_4: NotRequired[float]
    decile_5: NotRequired[float]
    decile_6: NotRequired[float]
    decile_7: NotRequired[float]
    decile_8: NotRequired[float]
    decile_9: NotRequired[float]


def fresh_critic_brier(
    values: np.ndarray,
    rewards: np.ndarray,
    boundaries: TrajectoryBoundaries,
    sources: np.ndarray | None,
) -> FreshCriticBrier | None:
    """Score collection predictions on fresh same-seat segments with a WDL outcome.

    A trajectory contributes one mean overall and one mean to each bin it visits.
    Progress goes from the first collected decision to the terminal decision.
    """
    totals = np.zeros(_DECILES)
    counts = np.zeros(_DECILES, dtype=np.intp)
    overall = 0.0
    trajectories = 0
    for column in range(values.shape[1]):
        start = 0
        for end in np.flatnonzero(boundaries.last[:, column]):
            rows = slice(start, end + 1)
            start = end + 1
            reward = float(rewards[end, column])
            if (
                not boundaries.terminals[end, column]
                or (sources is not None and sources[end, column] != 0)
                or reward not in (-1, 0, 1)
            ):
                continue
            predictions = np.clip((values[rows, column] + 1) / 2, 0, 1)
            errors = np.square(predictions - (reward + 1) / 2)
            progress = _DECILES * np.arange(errors.size) // max(1, errors.size - 1)
            deciles = np.minimum(progress, _DECILES - 1)
            rows_per_decile = np.bincount(deciles, minlength=_DECILES)
            visited = rows_per_decile > 0
            errors_per_decile = np.bincount(deciles, weights=errors, minlength=_DECILES)
            totals[visited] += errors_per_decile[visited] / rows_per_decile[visited]
            counts += visited
            overall += float(errors.mean(dtype=np.float64))
            trajectories += 1
    if not trajectories:
        return None
    # Only the declared decile keys can be produced by the fixed-width bins.
    return cast(
        FreshCriticBrier,
        {
            "overall": overall / trajectories,
            **{
                f"decile_{i}": float(totals[i] / counts[i])
                for i in np.flatnonzero(counts)
            },
        },
    )


class SelectionGroup(TypedDict):
    action_type: int
    terminal_distance: str
    rows: int
    retained: int
    advantage_quantiles: list[float]
    retained_advantage_quantiles: list[float]
    residual_abs_mean: float
    retained_residual_abs_mean: float | None


def selection_diagnostics(
    advantages: ArrayLike,
    residuals: ArrayLike,
    selected: ArrayLike,
    boundaries: TrajectoryBoundaries,
    action_types: ArrayLike,
) -> list[SelectionGroup]:
    """Raw/retained signed quartiles and residual magnitudes per type/distance.

    Every argument follows [T,E] host rows. Fixed descriptive bins are not a
    scientific short/long horizon definition. Cross-stratification permits
    comparisons within distance and action type; selection-correlated
    residuals alone cannot establish critic error causality.
    """
    advantages = np.asarray(advantages, np.float32)
    residuals = np.asarray(residuals, np.float32)
    selected = np.asarray(selected, bool)
    action_types = np.asarray(action_types)
    distances = boundaries.terminal_distances()
    result: list[SelectionGroup] = []
    bins = {
        "terminal": distances == 0,
        "1-4": (distances >= 1) & (distances <= 4),
        "5+": distances >= 5,
        "censored": distances < 0,
    }
    for kind in np.unique(action_types).tolist():
        for label, distance_mask in bins.items():
            mask = distance_mask & (action_types == kind)
            if not mask.any():
                continue
            retained = mask & selected
            result.append(
                SelectionGroup(
                    action_type=int(kind),
                    terminal_distance=label,
                    rows=int(mask.sum()),
                    retained=int(retained.sum()),
                    advantage_quantiles=[
                        quantile(advantages[mask], q) for q in _QUARTILES
                    ],
                    retained_advantage_quantiles=(
                        [quantile(advantages[retained], q) for q in _QUARTILES]
                        if retained.any()
                        else []
                    ),
                    residual_abs_mean=float(np.abs(residuals[mask]).mean()),
                    retained_residual_abs_mean=(
                        float(np.abs(residuals[retained]).mean())
                        if retained.any()
                        else None
                    ),
                )
            )
    return result


class CastTimingDiagnostics(TypedDict):
    rows: int
    retained: int
    retention_rate: NotRequired[float]
    advantage_mean: NotRequired[float]
    retained_advantage_mean: NotRequired[float]


def cast_timing_diagnostics(
    observations: ObservationSelection,
    advantages: np.ndarray,
    selected: np.ndarray,
    action_types: np.ndarray,
) -> dict[CastTimingBucket, CastTimingDiagnostics]:
    """Summarize raw signed policy credit and actor retention for sampled passes."""
    buckets = sampled_pass_timing(observations, action_types)
    result: dict[CastTimingBucket, CastTimingDiagnostics] = {}
    for bucket in CAST_TIMING_BUCKETS:
        mask = buckets == bucket
        retained = mask & selected.ravel()
        row = CastTimingDiagnostics(rows=int(mask.sum()), retained=int(retained.sum()))
        if row["rows"]:
            row["retention_rate"] = row["retained"] / row["rows"]
            row["advantage_mean"] = float(advantages.ravel()[mask].mean())
        if row["retained"]:
            row["retained_advantage_mean"] = float(advantages.ravel()[retained].mean())
        result[bucket] = row
    return result


class ValueScale(TypedDict):
    """Critic and advantage scale over every collected row [T,E] of one batch.

    Predictions are collection-time critic outputs; targets are the update's
    lambda returns (WDL expectations for categorical critics). Explained variance
    is 1 - Var(target - prediction) / Var(target), a bootstrapped-target fit,
    not error against final outcomes; None when targets are constant.
    `selection_threshold` is the magnitude a quantile filter actually applied;
    `floor_binds` says the absolute floor, not the quantile, set it. `quantile`
    is the magnitude quantile, as in selected_moves.
    """

    prediction_mean: float
    prediction_std: float
    target_mean: float
    target_std: float
    explained_variance: float | None
    advantage_std: float
    selection_threshold: float | None
    floor_binds: bool | None


def value_scale(
    predictions: ArrayLike,
    targets: ArrayLike,
    advantages: ArrayLike,
    *,
    kind: Literal["top_count", "quantile"],
    quantile: float,
    minimum: float,
    sources: tuple[SourceSelection, ...] | None = None,
) -> ValueScale:
    """Summarize critic/advantage scale in float64 over host rows; see
    ValueScale for target semantics."""
    predictions = np.asarray(predictions, np.float64)
    targets = np.asarray(targets, np.float64)
    target_variance = float(targets.var())
    threshold: float | None = None
    floor_binds: bool | None = None
    if kind == "quantile" and sources is not None:
        eligible_sources = [s for s in sources if s.eligible]
        if len(eligible_sources) == 1:
            threshold = eligible_sources[0].threshold
            floor_binds = eligible_sources[0].floor_binds
    elif kind == "quantile":
        empirical = magnitude_quantile(np.asarray(advantages, np.float32), quantile)
        threshold = max(empirical, minimum)
        floor_binds = minimum > empirical
    return ValueScale(
        prediction_mean=float(predictions.mean()),
        prediction_std=float(predictions.std()),
        target_mean=float(targets.mean()),
        target_std=target_variance**0.5,
        explained_variance=(
            1 - float((targets - predictions).var()) / target_variance
            if target_variance > 0
            else None
        ),
        advantage_std=float(np.asarray(advantages, np.float64).std()),
        selection_threshold=threshold,
        floor_binds=floor_binds,
    )


class UpdateDiagnostics(TypedDict, total=False):
    """Per-iteration measurements, logged once as the update's Etude metrics."""

    decision_memory: dict[str, float]
    adaptive: AdaptiveDiagnostics

    numerical: NumericalHealth
    gradient: str
    value_kind: str
    rows: int
    retained: int
    optimizer_exposures: int
    actor_exposures: int
    critic_exposures: int
    iteration: int
    learning_rate: float
    tau: float
    schedule_progress: float
    schedule_clock: str
    gamma: float
    policy_lambda: float
    value_lambda: float
    reference: str
    reference_forward_kl: float
    reference_forward_kl_coefficient: float
    logit_z_loss: float
    logit_z_loss_coefficient: float
    teacher_policy_weight: float
    teacher_value_weight: float
    teacher_policy_kl: float
    teacher_value_loss: float
    collection_kl_coefficient: float
    retained_fraction: float
    return_mean: float
    value_residual_abs_mean: float
    advantage_abs_mean: float
    actor_advantage_abs_mean: float
    advantage_scale: float
    bootstrapped_tail_fraction: float
    action_types: list[int]
    selected_action_types: list[int]
    source_selection: dict[str, SourceDiagnostics]
    fresh_critic_brier: FreshCriticBrier
    selection_groups: list[SelectionGroup]
    cast_timing: dict[CastTimingBucket, CastTimingDiagnostics]
    value_scale: ValueScale
    skipped: str
    loss: float
    policy_loss: float
    value_loss: float
    gradient_norm: float
    entropy: float
    reference_kl: float
    collection_kl: float
    behavior: str
    behavior_iteration: int
    coordinates: dict[str, int | float]
