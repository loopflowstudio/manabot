"""The standard reinforcement-learning functions over JAX arrays.

The same functions, with the same names, arguments, shapes and per-row
results, as `manabot.backends.torch.rl` and `manabot.backends.mlx.rl`; the
updates in `manabot.training.updates` reach them as `backend.rl`.

JAX runs in 32-bit default precision (`jax_enable_x64=False`), so the surrogate
ratio is float32 and `float64_operand` is the identity. All masked log-softmax,
KL and entropy operations use the double-where pattern so reverse-mode autodiff
never propagates `0 * inf` NaNs from masked action slots. Numerical checks
unwrap `JVPTracer` primals so `NumericalError` fires cleanly inside
`jax.value_and_grad`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import to_numpy
from manabot.policy import returns


def _primal(value: Any) -> jax.Array:
    """Unwrap autodiff JVPTracers when checking numerical invariants."""
    while hasattr(value, "primal"):
        value = value.primal
    return value


# -- Numerical refusals --------------------------------------------------------


class NumericalError(ValueError):
    """An identified invariant plus arrays for bounded private failure capture."""

    def __init__(self, invariant: str, tensors: Mapping[str, jax.Array]) -> None:
        super().__init__(invariant)
        self.invariant = invariant
        self.health: dict[str, int | float] = {}
        self.tensors = {
            key: jax.lax.stop_gradient(_primal(value))
            for key, value in tensors.items()
        }


def require(condition: jax.Array, invariant: str, **tensors: jax.Array) -> None:
    """Raise `NumericalError(invariant)` unless every element of `condition` holds."""
    cond = _primal(condition)
    if not bool(jnp.all(cond)):
        raise NumericalError(
            invariant, {**tensors, "failed": jnp.logical_not(cond)}
        )


def require_finite(invariant: str, **tensors: jax.Array) -> None:
    """Raise `NumericalError(invariant)` unless every element of each array is finite."""
    for tensor in tensors.values():
        require(jnp.isfinite(_primal(tensor)), invariant, **tensors)


def float64_operand(tensor: jax.Array) -> jax.Array:
    """The identity: JAX computes every term in float32 by default."""
    return tensor


def constant(tensor: jax.Array) -> jax.Array:
    """The same values with no gradient path: targets, evidence, diagnostics."""
    return jax.lax.stop_gradient(tensor)


# -- Policy distribution -------------------------------------------------------


def legal_mask(mask: jax.Array) -> jax.Array:
    """The boolean legal support of a 0/1 mask [*,A]."""
    if mask.dtype == jnp.bool_:
        return mask
    require(
        jnp.isfinite(mask) & ((mask == 0) | (mask == 1)),
        "invalid_action_mask",
        mask=mask,
    )
    return mask.astype(jnp.bool_)


def policy_logs(logits: jax.Array, valid: jax.Array) -> jax.Array:
    """Normalize in float32 for both behavior and learning, including half forwards.

    Padding is -inf and legal logs must be finite. Uses double-where masking so
    reverse-mode autodiff never produces NaN gradients on masked slots.
    """
    logits = logits.astype(jnp.float32)
    if logits.shape != valid.shape or logits.ndim < 2:
        raise NumericalError("policy_shape", {"logits": logits, "valid": valid})
    require(jnp.any(valid, axis=-1), "empty_legal_support", logits=logits, valid=valid)
    illegal = jnp.logical_not(valid)
    require(
        jnp.isfinite(logits) | illegal,
        "nonfinite_legal_logits",
        logits=logits,
        valid=valid,
    )
    safe_logits = jnp.where(valid, logits, 0.0)
    max_logits = jnp.max(
        jnp.where(valid, safe_logits, -jnp.inf), axis=-1, keepdims=True
    )
    max_logits = jax.lax.stop_gradient(max_logits)
    shifted = jnp.where(valid, safe_logits - max_logits, 0.0)
    exp_shifted = jnp.where(valid, jnp.exp(shifted), 0.0)
    log_denom = jnp.log(jnp.sum(exp_shifted, axis=-1, keepdims=True))
    legal_logs = shifted - log_denom
    logs = jnp.where(valid, legal_logs, -jnp.inf)
    require(
        jnp.isfinite(logs) | illegal,
        "nonfinite_legal_logs",
        logs=logs,
        logits=logits,
        valid=valid,
    )
    return logs


def action_logs(logs: jax.Array, actions: jax.Array) -> jax.Array:
    """Float32 log probability of each sampled action [B]."""
    return jnp.take_along_axis(
        logs.astype(jnp.float32), actions[:, None].astype(jnp.int32), axis=-1
    )[:, 0]


def reference_logs(reference: jax.Array, valid: jax.Array) -> jax.Array:
    """Log probabilities [B,A] of a constant reference, zero off `valid`."""
    return jnp.log(jnp.where(valid, jax.lax.stop_gradient(reference), 1.0))


def check_probabilities(
    probabilities: jax.Array, valid: jax.Array, *, positive: bool
) -> None:
    if probabilities.shape != valid.shape or probabilities.ndim < 2:
        raise NumericalError(
            "distribution_shape", {"probabilities": probabilities, "valid": valid}
        )
    tensors = {"probabilities": probabilities, "valid": valid}
    illegal = jnp.logical_not(valid)
    require(jnp.any(valid, axis=-1), "empty_legal_support", **tensors)
    require(jnp.isfinite(probabilities), "nonfinite_probabilities", **tensors)
    require(probabilities >= 0, "negative_probabilities", **tensors)
    if positive:
        require((probabilities > 0) | illegal, "nonpositive_legal_support", **tensors)
    require((probabilities == 0) | valid, "illegal_probability_mass", **tensors)
    require(
        jnp.abs(jnp.sum(probabilities, axis=-1) - 1.0) <= 2e-5,
        "probability_normalization",
        **tensors,
    )


def check_logs(logs: jax.Array, valid: jax.Array) -> None:
    if logs.shape != valid.shape:
        raise NumericalError("log_shape", {"logs": logs, "valid": valid})
    require(jnp.any(valid, axis=-1), "empty_legal_support", logs=logs, valid=valid)
    require(
        jnp.isfinite(logs) | jnp.logical_not(valid),
        "nonfinite_behavior_logs",
        logs=logs,
        valid=valid,
    )
    require(jnp.isneginf(logs) | valid, "illegal_log_mass", logs=logs, valid=valid)
    safe = jnp.where(valid, logs, -jnp.inf)
    require(
        jnp.abs(jax.scipy.special.logsumexp(safe, axis=-1)) <= 1e-5,
        "log_normalization",
        logs=logs,
        valid=valid,
    )


# -- Returns -------------------------------------------------------------------


def transition_gae(
    rewards: jax.Array,
    values: jax.Array,
    ends: jax.Array,
    next_value: jax.Array,
    gamma: float,
    lam: float,
    bootstrap_indexes: np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array]:
    """GAE for transition-end flags [T,E], on the host."""
    advantages, value_targets = returns.transition_gae(
        to_numpy(rewards),
        to_numpy(values),
        to_numpy(ends),
        to_numpy(next_value),
        gamma,
        lam,
        bootstrap_indexes,
    )
    device = rewards.device
    return (
        jax.device_put(advantages.astype(np.float32), device),
        jax.device_put(value_targets.astype(np.float32), device),
    )


def standardized_advantages(
    advantages: jax.Array, over: jax.Array | None = None
) -> jax.Array:
    """Standardize every row using the selected rows' population statistics."""
    reference = advantages if over is None else advantages[over]
    mean = jnp.mean(reference)
    deviation = jnp.sqrt(jnp.mean(jnp.square(reference - mean)))
    return (advantages - mean) / jnp.maximum(deviation, 1e-8)


def expected_outcome(probabilities: jax.Array) -> jax.Array:
    """Expected signed result of a loss/draw/win mixture."""
    return probabilities[..., 2] - probabilities[..., 0]


def outcome_probabilities(value_logits: jax.Array) -> jax.Array:
    return jax.nn.softmax(value_logits, axis=-1)


def categorical_lambda_returns(
    probabilities: jax.Array,
    rewards: jax.Array,
    ends: jax.Array,
    bootstrap: jax.Array,
    trace_lambda: float,
    bootstrap_indexes: np.ndarray | None = None,
) -> jax.Array:
    """Frozen loss/draw/win lambda targets from the shared host estimator."""
    result = returns.categorical_lambda_returns(
        to_numpy(probabilities),
        to_numpy(rewards),
        to_numpy(ends),
        to_numpy(bootstrap),
        trace_lambda,
        bootstrap_indexes,
    )
    return jax.device_put(result.astype(np.float32), probabilities.device)


# -- Losses --------------------------------------------------------------------


def clipped_surrogate(
    log_ratio: jax.Array, advantages: jax.Array, clip: float
) -> jax.Array:
    """Negative clipped surrogate [B] (Schulman et al. 2017, eq. 7) from log ratios."""
    ratio = jnp.exp(log_ratio)
    advantages = jax.lax.stop_gradient(advantages)
    return -jnp.minimum(
        ratio * advantages, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * advantages
    )


def legal_kl(left: jax.Array, right: jax.Array, valid: jax.Array) -> jax.Array:
    """KL(left || right) per row with double-where gradient safety."""
    safe_left = jnp.where(valid, left, 0.0)
    safe_right = jnp.where(valid, right, 0.0)
    probs = jnp.where(valid, jnp.exp(safe_left), 0.0)
    return jnp.sum(probs * (safe_left - safe_right), axis=-1)


def reverse_kl(logs: jax.Array, target_logs: jax.Array, valid: jax.Array) -> jax.Array:
    """KL(current || frozen target) [B] over legal offers."""
    return legal_kl(logs, jax.lax.stop_gradient(target_logs), valid)


def forward_kl(logs: jax.Array, target_logs: jax.Array, valid: jax.Array) -> jax.Array:
    """KL(frozen target || current) [B] over legal offers."""
    return legal_kl(jax.lax.stop_gradient(target_logs), logs, valid)


def squared_value_loss(values: jax.Array, targets: jax.Array) -> jax.Array:
    """Squared error [B] of a scalar critic's `[B]` or `[B,1]` predictions."""
    if values.shape != targets.shape:
        values = values.squeeze(-1)
    if values.shape != targets.shape or targets.ndim != 1:
        raise ValueError("scalar values and targets require [B]")
    return jnp.square(values - targets)


def categorical_value_loss(value_logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Cross entropy per decision against its frozen loss/draw/win mixture."""
    if value_logits.ndim != 2 or value_logits.shape[-1] != 3:
        raise ValueError("categorical values require [B,3] logits")
    if targets.shape != value_logits.shape:
        raise ValueError("categorical targets require [B,3]")
    logs = jax.nn.log_softmax(value_logits, axis=-1)
    return -jnp.sum(jax.lax.stop_gradient(targets) * logs, axis=-1)


def entropy(logs: jax.Array, valid: jax.Array) -> jax.Array:
    """Policy entropy [B] of normalized log-probabilities `[B,A]` over `valid` entries."""
    safe_logs = jnp.where(valid, logs, 0.0)
    probs = jnp.where(valid, jnp.exp(safe_logs), 0.0)
    return -jnp.sum(probs * safe_logs, axis=-1)


def clip_fraction(log_ratio: jax.Array, clip: float) -> float:
    """Fraction of rows whose likelihood ratio lies outside `1 ± clip`."""
    outside = jnp.abs(jnp.exp(jax.lax.stop_gradient(log_ratio)) - 1.0) > clip
    return float(jnp.mean(outside.astype(jnp.float32)))


# -- Selection -----------------------------------------------------------------


def selected_magnitudes(
    advantages: jax.Array,
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> tuple[jax.Array, float | None]:
    """Retained flat indexes and empirical cutoff before the absolute floor."""
    rows, cutoff = returns.selected_magnitudes(
        to_numpy(advantages), kind, fraction, minimum
    )
    return jax.device_put(rows.astype(np.int32), advantages.device), cutoff


def selected_rows(
    advantages: jax.Array,
    fraction: float,
    minimum: float,
    *,
    kind: Literal["top_count", "quantile"] = "top_count",
) -> jax.Array:
    return selected_magnitudes(advantages, kind, fraction, minimum)[0]


def magnitude_quantile(advantages: jax.Array, quantile: float) -> float:
    return returns.magnitude_quantile(to_numpy(advantages), quantile)


def selected_moves(
    advantages: jax.Array, quantile: float, minimum: float
) -> jax.Array:
    threshold = max(magnitude_quantile(advantages, quantile), minimum)
    return jnp.abs(advantages) >= threshold


def selection_mask(
    advantages: jax.Array,
    kind: Literal["top_count", "quantile"],
    fraction: float,
    minimum: float,
) -> jax.Array:
    """Boolean mask shaped like `advantages` keeping `fraction` of rows."""
    mask = returns.selection_mask(to_numpy(advantages), kind, fraction, minimum)
    return jax.device_put(mask, advantages.device)


def weighted_sum(values: jax.Array, weights: jax.Array) -> jax.Array:
    """Sum per-row losses with constant logical-minibatch coefficients."""
    return jnp.sum(values.astype(jnp.float32) * weights.astype(jnp.float32))


def selected_mean(values: jax.Array, selected: jax.Array) -> jax.Array:
    """Mean of `values` [B] over the rows of bool `selected` [B]."""
    count = jnp.sum(selected.astype(jnp.float32))
    return jnp.sum(jnp.where(selected, values, 0.0)) / jnp.maximum(count, 1.0)


def check_behavior(
    logs: jax.Array, actions: jax.Array, selected_logs: jax.Array, valid: jax.Array
) -> None:
    """Admit normalized behavior and its selected legal action."""
    check_logs(logs, valid)
    tensors = dict(logs=logs, actions=actions, selected_logs=selected_logs, valid=valid)
    if actions.shape != valid.shape[:-1] or selected_logs.shape != actions.shape:
        raise NumericalError("behavior_shape", tensors)
    require(
        (actions >= 0) & (actions < logs.shape[-1]), "action_out_of_range", **tensors
    )
    chosen = actions[..., None].astype(jnp.int32)
    require(
        jnp.take_along_axis(valid, chosen, axis=-1), "illegal_sampled_action", **tensors
    )
    require(
        jnp.abs(
            jnp.take_along_axis(logs, chosen, axis=-1).squeeze(-1) - selected_logs
        )
        <= 1e-5 + 1e-5 * jnp.abs(selected_logs),
        "selected_log_mismatch",
        **tensors,
    )
