"""Returns and advantage selection over host NumPy rows.

The recursions advance independent trajectories together on the host, in as
many waves as the longest trajectory has rows. Torch's device-side advantage
selection (`torch.quantile`) matches `quantile` bit for bit.

Rows are [T,E]: T same-viewer transitions of E packed columns. An end flag
belongs to its own row's reward. A terminal ends both bootstrap and trace.
A horizon cut ends the trace with a frozen value from that viewer.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TrajectoryBoundaries:
    """Same-viewer endpoints in [T,E] order, with frozen observation indexes at cuts."""

    terminals: NDArray[np.bool_]
    bootstrap_indexes: NDArray[np.intp]
    cuts: NDArray[np.bool_] = field(init=False)
    last: NDArray[np.bool_] = field(init=False)
    last_step: NDArray[np.int64] = field(init=False)

    def __post_init__(self) -> None:
        terminals = np.array(self.terminals, copy=True)
        indexes = np.asarray(self.bootstrap_indexes)
        if terminals.ndim != 2 or not terminals.size or terminals.dtype != np.bool_:
            raise ValueError("terminals must be nonempty boolean [T,E] rows")
        if (
            indexes.shape != terminals.shape
            or not np.issubdtype(indexes.dtype, np.signedinteger)
            or (indexes < -1).any()
        ):
            raise ValueError("bootstrap indexes must be signed integers >= -1, shaped like terminals")
        indexes = indexes.astype(np.intp, copy=True)
        cuts = indexes >= 0
        last = terminals | cuts
        if (terminals & cuts).any() or not last[-1].all():
            raise ValueError("each trajectory must finish at a terminal or a bootstrap cut")
        steps = np.arange(len(last), dtype=np.int64)[:, None]
        last_step = np.minimum.accumulate(
            np.where(last, steps, len(last))[::-1], axis=0
        )[::-1]
        for name, array in (
            ("terminals", terminals),
            ("bootstrap_indexes", indexes),
            ("cuts", cuts),
            ("last", last),
            ("last_step", last_step),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def of_columns(cls, terminals: NDArray[np.bool_]) -> "TrajectoryBoundaries":
        """Map each open column's last row to its own frozen viewer observation."""
        indexes = np.full(terminals.shape, -1, dtype=np.intp)
        if terminals.ndim == 2 and terminals.size and terminals.dtype == np.bool_:
            indexes[-1] = np.where(terminals[-1], -1, np.arange(terminals.shape[1]))
        return cls(terminals, indexes)

    def terminal_distances(self) -> NDArray[np.int64]:
        """Transitions to an observed terminal, or -1 for a cut trajectory."""
        observed = np.take_along_axis(self.terminals, self.last_step, axis=0)
        return np.where(observed, self.last_step - np.arange(len(self.last))[:, None], -1)

    def reverse_waves(self) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
        """Yield (time, column) rows from each trajectory's endpoint backward."""
        distances = (self.last_step - np.arange(len(self.last))[:, None]).ravel()
        steps, columns = np.unravel_index(
            np.argsort(distances, kind="stable"), self.last.shape
        )
        bounds = np.cumsum(np.bincount(distances))[:-1]
        return zip(np.split(steps, bounds), np.split(columns, bounds), strict=True)

    @property
    def bootstrapped_tail_fraction(self) -> float:
        """Share of trajectories whose terminal outcome was censored by a cut."""
        return float(np.count_nonzero(self.cuts) / np.count_nonzero(self.last))


def _cut_predictions(
    bootstrap: NDArray[np.floating], boundaries: TrajectoryBoundaries
) -> NDArray[np.floating]:
    indexes = boundaries.bootstrap_indexes[boundaries.cuts]
    if (indexes >= len(bootstrap)).any():
        raise ValueError("bootstrap index outside frozen observations")
    return bootstrap[indexes]


def counter_decay(
    lam: float, counter: np.ndarray, boundaries: np.ndarray, dtype: np.dtype
) -> np.ndarray:
    """Trace weight to the next same-seat row. Endpoints never read across games or cuts."""
    if counter.shape != boundaries.shape or not np.issubdtype(
        counter.dtype, np.signedinteger
    ):
        raise ValueError("clock counter must be signed integers shaped like trajectory rows")
    elapsed = np.zeros_like(counter)
    np.subtract(counter[1:], counter[:-1], out=elapsed[:-1], where=~boundaries[:-1])
    if (elapsed < 0).any():
        raise ValueError("clock counter decreased within a trajectory")
    return np.power(lam, elapsed).astype(dtype)


def transition_gae(
    rewards: NDArray[np.floating],
    values: NDArray[np.floating],
    boundaries: TrajectoryBoundaries,
    next_value: NDArray[np.floating],
    gamma: float,
    lam: float,
    counter: np.ndarray | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """GAE (Schulman et al. 2016): advantages and lambda returns, both [T,E].

    Terminal rewards credit their own episode. Cuts index frozen viewer values
    in `next_value` [M].
    """
    if (
        rewards.shape != boundaries.last.shape
        or values.shape != rewards.shape
        or next_value.ndim != 1
    ):
        raise ValueError(
            "transition_gae requires rewards, values and boundaries [T,E] and next_value [M]; "
            f"got {rewards.shape}, {values.shape}, {boundaries.last.shape} and {next_value.shape}"
        )
    live = (~boundaries.terminals).astype(rewards.dtype)
    following = np.concatenate(
        [values[1:], np.zeros_like(values[:1], dtype=next_value.dtype)]
    )
    following[boundaries.cuts] = _cut_predictions(next_value, boundaries)
    deltas = rewards + gamma * live * following - values
    decay = (
        lam
        if counter is None
        else counter_decay(lam, counter, boundaries.last, rewards.dtype)
    )
    carried = gamma * decay * (~boundaries.last).astype(rewards.dtype)
    # The extra zero row is the empty tail past each column's last row.
    advantages = np.zeros((len(rewards) + 1, rewards.shape[1]), rewards.dtype)
    for steps, columns in boundaries.reverse_waves():
        advantages[steps, columns] = (
            deltas[steps, columns]
            + carried[steps, columns] * advantages[steps + 1, columns]
        )
    return advantages[:-1], advantages[:-1] + values


def categorical_lambda_returns(
    probabilities: NDArray[np.floating],
    rewards: NDArray[np.floating],
    boundaries: TrajectoryBoundaries,
    bootstrap: NDArray[np.floating],
    trace_lambda: float,
    counter: np.ndarray | None = None,
) -> NDArray[np.floating]:
    """Undiscounted outcome mixtures [T,E,3], ordered loss/draw/win.

    Each row ends at the next decision of the SAME player or at terminal.
    Terminal targets are one-hot signed outcomes. A nonterminal tail uses the
    exact paused next observation; reset observations never cross end markers.
    For earlier rows mix (1-lambda)*next_prediction + lambda*next_return.
    No policy receives true hidden-state input from these outcome labels.
    """
    if probabilities.ndim != 3 or probabilities.shape[-1] != 3:
        raise ValueError("outcome probabilities require [T,E,3]")
    if (
        rewards.shape != probabilities.shape[:2]
        or boundaries.last.shape != rewards.shape
        or bootstrap.ndim != 2
        or bootstrap.shape[-1] != 3
        or not 0 <= trace_lambda <= 1
    ):
        raise ValueError("invalid outcome target shapes or lambda")
    for name, distribution in (
        ("probabilities", probabilities),
        ("bootstrap", bootstrap),
    ):
        if (distribution < 0).any() or not np.allclose(
            distribution.sum(-1), 1, atol=1e-5, rtol=1e-5
        ):
            raise ValueError(f"outcome {name} must be distributions over 3 outcomes")
    if not np.isin(rewards, (-1, 0, 1)).all():
        raise ValueError("outcome rewards must be signed win/loss/draw")
    ends = boundaries.terminals
    if (rewards[~ends] != 0).any():
        raise ValueError("nonterminal outcome reward must be zero")

    dtype = np.result_type(probabilities, bootstrap)
    targets = np.empty(probabilities.shape, dtype=dtype)
    targets[ends] = np.eye(3, dtype=dtype)[(rewards[ends] + 1).astype(np.intp)]
    targets[boundaries.cuts] = _cut_predictions(bootstrap, boundaries)
    trace_weights = (
        None
        if counter is None
        else counter_decay(trace_lambda, counter, boundaries.last, dtype)
    )
    waves = boundaries.reverse_waves()
    next(waves)  # Each endpoint already has its outcome or frozen viewer prediction.
    for steps, columns in waves:
        following = steps + 1, columns
        prediction = probabilities[following].astype(dtype, copy=False)
        weight = (
            trace_lambda
            if trace_weights is None
            else trace_weights[steps, columns, None]
        )
        targets[steps, columns] = (1 - weight) * prediction + weight * targets[
            following
        ]
    return targets


def quantile(values: NDArray[np.float32], q: float) -> float:
    """The linearly interpolated `q` quantile of float32 `values`, bit for bit
    as `torch.quantile` computes it on CPU.

    Torch holds `q` in float32, takes the rank in float64 and interpolates in
    float32 with one fused multiply-add from the nearer end: `low + w * span`
    below one half, `high + (w - 1) * span` above. The float64 products here
    are exact, so their single rounding is that fused operation.
    """
    ordered = np.sort(values.astype(np.float32, copy=False), axis=None)
    if not len(ordered):
        raise ValueError("quantile of no rows")
    rank = np.float64(np.float32(q)) * (len(ordered) - 1)
    below = int(np.floor(rank))
    weight = np.float32(rank - below)
    low, high = ordered[below], ordered[min(below + 1, len(ordered) - 1)]
    span = np.float64(high - low)
    if weight < 0.5:
        return float(np.float32(np.float64(low) + np.float64(weight) * span))
    return float(
        np.float32(np.float64(high) + np.float64(weight - np.float32(1)) * span)
    )


def magnitude_quantile(advantages: NDArray[np.float32], q: float) -> float:
    """The inclusive `q` quantile of |advantages| over every row."""
    return quantile(np.abs(advantages), q)


def selected_magnitudes(
    advantages: NDArray[np.float32],
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> tuple[NDArray[np.intp], float | None]:
    """Flat retained indexes in PPO pre-shuffle order and empirical cutoff before the floor."""
    flat = np.abs(advantages).ravel()
    if kind == "quantile":
        cutoff = quantile(flat, 1 - fraction)
        return np.flatnonzero(flat >= max(cutoff, minimum)), cutoff
    count = max(1, math.ceil(len(flat) * fraction))
    kept = np.argsort(-flat, kind="stable")[:count]
    cutoff = float(flat[kept[-1]]) if len(kept) else None
    return kept[flat[kept] >= minimum], cutoff


def selection_mask(
    advantages: NDArray[np.float32],
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> NDArray[np.bool_]:
    """Boolean mask shaped like `advantages` keeping `fraction` of rows by
    magnitude, |A| >= minimum. A quantile filter keeps every tie at its
    inclusive threshold; a top-count filter keeps a fixed share, stable ties."""
    rows, _ = selected_magnitudes(advantages, kind, fraction, minimum)
    mask = np.zeros(advantages.size, bool)
    mask[rows] = True
    return mask.reshape(advantages.shape)
