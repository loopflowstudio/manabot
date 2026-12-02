"""The standard reinforcement-learning functions over MLX arrays.

The same functions, with the same names, arguments, shapes and per-row
results, as `manabot.backends.torch.rl`; the updates in
`manabot.training.updates` reach them as `backend.rl`. Rows are minibatch
samples [B]; distributions are over action slots [B,A] with `valid` marking
the legal support. Targets, behavior likelihoods and references are
constants: gradients reach only the current policy and value outputs.

MLX's GPU has no float64, so the surrogate ratio is float32
(`clipped_surrogate` states the limit) and
`float64_operand` is the identity. Returns and advantage selection run on the
host through `manabot.policy.returns`, whose NumPy functions match torch's
bit for bit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.policy import returns

if TYPE_CHECKING:
    from manabot.training.updates.health import NumericalHealth, Require

# -- Numerical refusals --------------------------------------------------------


class NumericalError(ValueError):
    """An identified invariant plus arrays for bounded private failure capture."""

    def __init__(self, invariant: str, tensors: Mapping[str, mx.array]) -> None:
        super().__init__(invariant)
        self.invariant = invariant
        self.health: "NumericalHealth" = {}
        self.tensors = {key: mx.stop_gradient(value) for key, value in tensors.items()}


def require(condition: mx.array, invariant: str, **tensors: mx.array) -> None:
    """Raise `NumericalError(invariant)` unless every element of `condition` holds."""
    if not bool(condition.all()):
        raise NumericalError(
            invariant, {**tensors, "failed": mx.logical_not(condition)}
        )


def require_finite(invariant: str, **tensors: mx.array) -> None:
    """Raise `NumericalError(invariant)` unless every element of each array is finite."""
    for tensor in tensors.values():
        require(mx.isfinite(tensor), invariant, **tensors)


def float64_operand(tensor: mx.array) -> mx.array:
    """The identity: MLX computes every term in float32 on one device."""
    return tensor


def constant(tensor: mx.array) -> mx.array:
    """The same values with no gradient path: targets, evidence, diagnostics."""
    return mx.stop_gradient(tensor)


# -- Policy distribution -------------------------------------------------------


def legal_mask(mask: mx.array) -> mx.array:
    """The boolean legal support of a 0/1 mask [*,A]."""
    if mask.dtype == mx.bool_:
        return mask
    require(
        mx.isfinite(mask) & ((mask == 0) | (mask == 1)),
        "invalid_action_mask",
        mask=mask,
    )
    return mask.astype(mx.bool_)


def policy_logs(
    logits: mx.array, valid: mx.array, *, check_numerics: bool = True
) -> mx.array:
    """Float32 log probabilities over legal actions, with padding at -inf.

    Collection checks numerical health with the draw and reruns a failed chunk
    with strict checks to recover its evidence. Shape errors are always eager.
    """
    return policy_logs_and_partition(logits, valid, check_numerics=check_numerics)[0]


def policy_logs_and_partition(
    logits: mx.array, valid: mx.array, *, check_numerics: bool = True
) -> tuple[mx.array, mx.array]:
    """Return float32 legal logs [*,A] and their legal log-partition [*]."""
    logits = logits.astype(mx.float32)
    if logits.shape != valid.shape or logits.ndim < 2:
        raise NumericalError("policy_shape", {"logits": logits, "valid": valid})
    masked = mx.where(valid, logits, -mx.inf)
    partition = mx.logsumexp(masked, axis=-1, keepdims=True)
    logs = masked - partition
    if check_numerics:
        check_policy(logits, valid, logs, check=require)
    return logs, partition.squeeze(-1)


def check_policy(
    logits: mx.array,
    valid: mx.array,
    logs: mx.array,
    *,
    check: Require[mx.array],
    log_partition: mx.array | None = None,
) -> None:
    illegal = mx.logical_not(valid)
    check(valid.any(-1), "empty_legal_support", logits=logits, valid=valid)
    check(
        mx.isfinite(logits) | illegal,
        "nonfinite_legal_logits",
        logits=logits,
        valid=valid,
    )
    finite = mx.isfinite(logs) | illegal
    evidence = dict(logs=logs, logits=logits, valid=valid)
    if log_partition is not None:
        finite = finite & mx.isfinite(log_partition)[..., None]
        evidence["partition"] = log_partition
    check(finite, "nonfinite_legal_logs", **evidence)


def action_logs(logs: mx.array, actions: mx.array) -> mx.array:
    """Float32 log probability of each sampled action [B]."""
    return mx.take_along_axis(logs.astype(mx.float32), actions[:, None], axis=-1)[:, 0]


def reference_logs(reference: mx.array, valid: mx.array) -> mx.array:
    """Log probabilities [B,A] of a constant reference, zero off `valid`."""
    return mx.log(mx.where(valid, mx.stop_gradient(reference), 1.0))


def check_probabilities(
    probabilities: mx.array,
    valid: mx.array,
    *,
    positive: bool,
    check: Require[mx.array] = require,
) -> None:
    if probabilities.shape != valid.shape or probabilities.ndim < 2:
        raise NumericalError(
            "distribution_shape", {"probabilities": probabilities, "valid": valid}
        )
    tensors = {"probabilities": probabilities, "valid": valid}
    illegal = mx.logical_not(valid)
    check(valid.any(-1), "empty_legal_support", **tensors)
    check(mx.isfinite(probabilities), "nonfinite_probabilities", **tensors)
    check(probabilities >= 0, "negative_probabilities", **tensors)
    if positive:
        check((probabilities > 0) | illegal, "nonpositive_legal_support", **tensors)
    check((probabilities == 0) | valid, "illegal_probability_mass", **tensors)
    check(
        mx.abs(probabilities.sum(-1) - 1) <= 2e-5,
        "probability_normalization",
        **tensors,
    )


def check_logs(
    logs: mx.array, valid: mx.array, *, check: Require[mx.array] = require
) -> None:
    if logs.shape != valid.shape:
        raise NumericalError("log_shape", {"logs": logs, "valid": valid})
    check(valid.any(-1), "empty_legal_support", logs=logs, valid=valid)
    check(
        mx.isfinite(logs) | mx.logical_not(valid),
        "nonfinite_behavior_logs",
        logs=logs,
        valid=valid,
    )
    check(mx.isneginf(logs) | valid, "illegal_log_mass", logs=logs, valid=valid)
    check(
        mx.abs(mx.logsumexp(logs, axis=-1)) <= 1e-5,
        "log_normalization",
        logs=logs,
        valid=valid,
    )


# -- Returns -------------------------------------------------------------------


def transition_gae(
    rewards: mx.array,
    values: mx.array,
    ends: mx.array,
    next_value: mx.array,
    gamma: float,
    lam: float,
    bootstrap_indexes: np.ndarray | None = None,
    own_turn_rounds: np.ndarray | None = None,
) -> tuple[mx.array, mx.array]:
    """GAE for transition-end flags [T,E], on the host
    (`manabot.policy.returns.transition_gae`)."""
    advantages, value_targets = returns.transition_gae(
        np.array(rewards),
        np.array(values),
        np.array(ends),
        np.array(next_value),
        gamma,
        lam,
        bootstrap_indexes,
        own_turn_rounds,
    )
    return mx.array(advantages), mx.array(value_targets)


def standardized_advantages(
    advantages: mx.array, over: mx.array | None = None
) -> mx.array:
    """Standardize every row using the selected rows' population statistics."""
    reference = advantages if over is None else advantages[over]
    mean = reference.mean()
    deviation = mx.sqrt(mx.square(reference - mean).mean())
    return (advantages - mean) / mx.maximum(deviation, 1e-8)


def expected_outcome(probabilities: mx.array) -> mx.array:
    """Expected signed result of a loss/draw/win mixture."""
    return probabilities[..., 2] - probabilities[..., 0]


def outcome_probabilities(value_logits: mx.array) -> mx.array:
    return mx.softmax(value_logits, axis=-1)


def categorical_lambda_returns(
    probabilities: mx.array,
    rewards: mx.array,
    ends: mx.array,
    bootstrap: mx.array,
    trace_lambda: float,
    bootstrap_indexes: np.ndarray | None = None,
    own_turn_rounds: np.ndarray | None = None,
) -> mx.array:
    """Frozen loss/draw/win lambda targets from the shared host estimator."""
    return mx.array(
        returns.categorical_lambda_returns(
            np.array(probabilities),
            np.array(rewards),
            np.array(ends),
            np.array(bootstrap),
            trace_lambda,
            bootstrap_indexes,
            own_turn_rounds,
        )
    )


# -- Losses --------------------------------------------------------------------
# Per-row loss terms over one minibatch; the caller reduces, masks and weights.


def clipped_surrogate(
    log_ratio: mx.array, advantages: mx.array, clip: float
) -> mx.array:
    """Negative clipped surrogate [B] (Schulman et al. 2017, eq. 7) from log ratios.

    PyTorch evaluates the ratio in float64 to cover sampled float32 actions;
    MLX's GPU has no float64, so the ratio is float32 here. Besides rounding
    differences, positive log ratios above about 88 can overflow. Nonfinite
    objectives or gradients are refused before the optimizer step; parity on
    captured inputs does not establish agreement outside them. Advantages are
    constants.
    """
    ratio = mx.exp(log_ratio)
    advantages = mx.stop_gradient(advantages)
    return -mx.minimum(
        ratio * advantages, mx.clip(ratio, 1 - clip, 1 + clip) * advantages
    )


def legal_kl(left: mx.array, right: mx.array, valid: mx.array) -> mx.array:
    """KL(left || right) per row, masking log padding before subtraction."""
    difference = mx.where(valid, left, 0.0) - mx.where(valid, right, 0.0)
    return (mx.exp(left) * difference).sum(-1)


def reverse_kl(logs: mx.array, target_logs: mx.array, valid: mx.array) -> mx.array:
    """KL(current || frozen target) [B] over legal offers."""
    return legal_kl(logs, mx.stop_gradient(target_logs), valid)


def forward_kl(logs: mx.array, target_logs: mx.array, valid: mx.array) -> mx.array:
    """KL(frozen target || current) [B] over legal offers."""
    return legal_kl(mx.stop_gradient(target_logs), logs, valid)


def squared_value_loss(values: mx.array, targets: mx.array) -> mx.array:
    """Squared error [B] of a scalar critic's `[B]` or `[B,1]` predictions."""
    if values.shape != targets.shape:
        values = values.squeeze(-1)
    if values.shape != targets.shape or targets.ndim != 1:
        raise ValueError("scalar values and targets require [B]")
    return mx.square(values - targets)


def categorical_value_loss(value_logits: mx.array, targets: mx.array) -> mx.array:
    """Cross entropy per decision against its frozen loss/draw/win mixture."""
    if value_logits.ndim != 2 or value_logits.shape[-1] != 3:
        raise ValueError("categorical values require [B,3] logits")
    if targets.shape != value_logits.shape:
        raise ValueError("categorical targets require [B,3]")
    logs = nn.log_softmax(value_logits, axis=-1)
    return -(mx.stop_gradient(targets) * logs).sum(-1)


def entropy(logs: mx.array, valid: mx.array) -> mx.array:
    """Policy entropy [B] of normalized log-probabilities `[B,A]` over `valid` entries."""
    return -(mx.exp(logs) * mx.where(valid, logs, 0.0)).sum(-1)


def clip_fraction(log_ratio: mx.array, clip: float) -> mx.array:
    """Fraction of rows whose likelihood ratio lies outside `1 ± clip`."""
    outside = mx.abs(mx.exp(mx.stop_gradient(log_ratio)) - 1) > clip
    return outside.astype(mx.float32).mean()


# -- Selection -----------------------------------------------------------------


def selected_magnitudes(
    advantages: mx.array,
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> tuple[mx.array, float | None]:
    """Retained flat indexes and empirical cutoff before the absolute floor."""
    rows, cutoff = returns.selected_magnitudes(
        np.array(advantages), kind, fraction, minimum
    )
    return mx.array(rows), cutoff


def selected_rows(
    advantages: mx.array,
    fraction: float,
    minimum: float,
    *,
    kind: Literal["top_count", "quantile"] = "top_count",
) -> mx.array:
    return selected_magnitudes(advantages, kind, fraction, minimum)[0]


def magnitude_quantile(advantages: mx.array, quantile: float) -> float:
    return returns.magnitude_quantile(np.array(advantages), quantile)


def selected_moves(advantages: mx.array, quantile: float, minimum: float) -> mx.array:
    threshold = max(magnitude_quantile(advantages, quantile), minimum)
    return mx.abs(advantages) >= threshold


def selection_mask(
    advantages: mx.array,
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> mx.array:
    """Boolean mask shaped like `advantages` keeping `fraction` of rows,
    |A| >= minimum, on the host (`manabot.policy.returns.selection_mask`)."""
    return mx.array(
        returns.selection_mask(np.array(advantages), kind, fraction, minimum)
    )


def weighted_sum(values: mx.array, weights: mx.array) -> mx.array:
    """Sum per-row losses with constant logical-minibatch coefficients."""
    return (values.astype(mx.float32) * weights.astype(mx.float32)).sum()


def selected_mean(values: mx.array, selected: mx.array) -> mx.array:
    """Mean of `values` [B] over the rows of bool `selected` [B]; an empty
    selection is zero with zero gradient."""
    count = selected.astype(mx.float32).sum()
    return mx.where(selected, values, 0.0).sum() / mx.maximum(count, 1)


def check_behavior(
    logs: mx.array, actions: mx.array, selected_logs: mx.array, valid: mx.array
) -> None:
    """Admit normalized behavior and its selected legal action without Torch."""
    check_logs(logs, valid)
    tensors = dict(logs=logs, actions=actions, selected_logs=selected_logs, valid=valid)
    if actions.shape != valid.shape[:-1] or selected_logs.shape != actions.shape:
        raise NumericalError("behavior_shape", tensors)
    require(
        (actions >= 0) & (actions < logs.shape[-1]), "action_out_of_range", **tensors
    )
    chosen = actions[..., None]
    require(
        mx.take_along_axis(valid, chosen, axis=-1), "illegal_sampled_action", **tensors
    )
    require(
        mx.abs(mx.take_along_axis(logs, chosen, axis=-1).squeeze(-1) - selected_logs)
        <= 1e-5 + 1e-5 * mx.abs(selected_logs),
        "selected_log_mismatch",
        **tensors,
    )
