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

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import to_numpy
from manabot.policy import returns

type _PendingCheck = tuple[jax.Array, Callable[[], None]]
_DEFERRED_CHECKS: ContextVar[list[_PendingCheck] | None] = ContextVar(
    "_DEFERRED_CHECKS", default=None
)


@contextmanager
def deferred_checks() -> Iterator[None]:
    """Batch `require()` checks into one device-to-host transfer on scope exit."""
    pending: list[_PendingCheck] = []
    token = _DEFERRED_CHECKS.set(pending)
    try:
        yield
    finally:
        _DEFERRED_CHECKS.reset(token)
    if not pending:
        return
    results = np.asarray(jnp.stack([item[0] for item in pending]))
    if not bool(results.all()):
        for passed, (_, on_fail) in zip(results, pending, strict=True):
            if not bool(passed):
                on_fail()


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
    pending = _DEFERRED_CHECKS.get()
    if pending is not None:
        captured = dict(tensors)

        def _raise() -> None:
            raise NumericalError(
                invariant, {**captured, "failed": jnp.logical_not(cond)}
            )

        pending.append((jnp.all(cond), _raise))
        return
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


@jax.jit
def _policy_logs_math_jit(logits: jax.Array, valid: jax.Array) -> jax.Array:
    logits = logits.astype(jnp.float32)
    safe_logits = jnp.where(valid, logits, 0.0)
    max_logits = jnp.max(
        jnp.where(valid, safe_logits, -jnp.inf), axis=-1, keepdims=True
    )
    max_logits = jax.lax.stop_gradient(max_logits)
    shifted = jnp.where(valid, safe_logits - max_logits, 0.0)
    exp_shifted = jnp.where(valid, jnp.exp(shifted), 0.0)
    log_denom = jnp.log(jnp.sum(exp_shifted, axis=-1, keepdims=True))
    legal_logs = shifted - log_denom
    return jnp.where(valid, legal_logs, -jnp.inf)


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
    logs = _policy_logs_math_jit(logits, valid)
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


@jax.jit
def _check_probabilities_jit(
    probabilities: jax.Array, valid: jax.Array
) -> jax.Array:
    illegal = jnp.logical_not(valid)
    return jnp.stack(
        [
            jnp.all(jnp.any(valid, axis=-1)),
            jnp.all(jnp.isfinite(probabilities)),
            jnp.all(probabilities >= 0),
            jnp.all((probabilities > 0) | illegal),
            jnp.all((probabilities == 0) | valid),
            jnp.all(jnp.abs(jnp.sum(probabilities, axis=-1) - 1.0) <= 2e-5),
        ]
    )


def check_probabilities(
    probabilities: jax.Array, valid: jax.Array, *, positive: bool
) -> None:
    if probabilities.shape != valid.shape or probabilities.ndim < 2:
        raise NumericalError(
            "distribution_shape", {"probabilities": probabilities, "valid": valid}
        )
    p_primal = _primal(probabilities)
    v_primal = _primal(valid)

    def _raise_granular() -> None:
        tensors = {"probabilities": p_primal, "valid": v_primal}
        illegal = jnp.logical_not(v_primal)
        require(jnp.any(v_primal, axis=-1), "empty_legal_support", **tensors)
        require(jnp.isfinite(p_primal), "nonfinite_probabilities", **tensors)
        require(p_primal >= 0, "negative_probabilities", **tensors)
        if positive:
            require(
                (p_primal > 0) | illegal, "nonpositive_legal_support", **tensors
            )
        require((p_primal == 0) | v_primal, "illegal_probability_mass", **tensors)
        require(
            jnp.abs(jnp.sum(p_primal, axis=-1) - 1.0) <= 2e-5,
            "probability_normalization",
            **tensors,
        )

    pending = _DEFERRED_CHECKS.get()
    flags = _check_probabilities_jit(p_primal, v_primal)
    if pending is not None:
        mask_ok = flags if positive else flags.at[3].set(True)
        pending.append((jnp.all(mask_ok), _raise_granular))
        return
    ok = np.asarray(flags)
    if bool(ok.all()) or (not positive and bool(np.delete(ok, 3).all())):
        return
    _raise_granular()


@jax.jit
def _check_logs_jit(logs: jax.Array, valid: jax.Array) -> jax.Array:
    safe = jnp.where(valid, logs, -jnp.inf)
    return jnp.stack(
        [
            jnp.all(jnp.any(valid, axis=-1)),
            jnp.all(jnp.isfinite(logs) | jnp.logical_not(valid)),
            jnp.all(jnp.isneginf(logs) | valid),
            jnp.all(jnp.abs(jax.scipy.special.logsumexp(safe, axis=-1)) <= 1e-5),
        ]
    )


def check_logs(logs: jax.Array, valid: jax.Array) -> None:
    if logs.shape != valid.shape:
        raise NumericalError("log_shape", {"logs": logs, "valid": valid})
    l_primal = _primal(logs)
    v_primal = _primal(valid)

    def _raise_granular() -> None:
        require(
            jnp.any(v_primal, axis=-1),
            "empty_legal_support",
            logs=l_primal,
            valid=v_primal,
        )
        require(
            jnp.isfinite(l_primal) | jnp.logical_not(v_primal),
            "nonfinite_behavior_logs",
            logs=l_primal,
            valid=v_primal,
        )
        require(
            jnp.isneginf(l_primal) | v_primal,
            "illegal_log_mass",
            logs=l_primal,
            valid=v_primal,
        )
        safe = jnp.where(v_primal, l_primal, -jnp.inf)
        require(
            jnp.abs(jax.scipy.special.logsumexp(safe, axis=-1)) <= 1e-5,
            "log_normalization",
            logs=l_primal,
            valid=v_primal,
        )

    pending = _DEFERRED_CHECKS.get()
    flags = _check_logs_jit(l_primal, v_primal)
    if pending is not None:
        pending.append((jnp.all(flags), _raise_granular))
        return
    if bool(np.asarray(flags).all()):
        return
    _raise_granular()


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


@jax.jit
def _clipped_surrogate_jit(
    log_ratio: jax.Array, advantages: jax.Array, clip: float
) -> jax.Array:
    ratio = jnp.exp(log_ratio)
    advantages = jax.lax.stop_gradient(advantages)
    return -jnp.minimum(
        ratio * advantages, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * advantages
    )


def clipped_surrogate(
    log_ratio: jax.Array, advantages: jax.Array, clip: float
) -> jax.Array:
    """Negative clipped surrogate [B] (Schulman et al. 2017, eq. 7) from log ratios."""
    return _clipped_surrogate_jit(log_ratio, advantages, clip)


@jax.jit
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


@jax.jit
def _categorical_value_loss_jit(
    value_logits: jax.Array, targets: jax.Array
) -> jax.Array:
    logs = jax.nn.log_softmax(value_logits, axis=-1)
    return -jnp.sum(jax.lax.stop_gradient(targets) * logs, axis=-1)


def categorical_value_loss(value_logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Cross entropy per decision against its frozen loss/draw/win mixture."""
    if value_logits.ndim != 2 or value_logits.shape[-1] != 3:
        raise ValueError("categorical values require [B,3] logits")
    if targets.shape != value_logits.shape:
        raise ValueError("categorical targets require [B,3]")
    return _categorical_value_loss_jit(value_logits, targets)


@jax.jit
def entropy(logs: jax.Array, valid: jax.Array) -> jax.Array:
    """Policy entropy [B] of normalized log-probabilities `[B,A]` over `valid` entries."""
    safe_logs = jnp.where(valid, logs, 0.0)
    probs = jnp.where(valid, jnp.exp(safe_logs), 0.0)
    return -jnp.sum(probs * safe_logs, axis=-1)


@jax.jit
def _clip_fraction_jit(log_ratio: jax.Array, clip: float) -> jax.Array:
    outside = jnp.abs(jnp.exp(jax.lax.stop_gradient(log_ratio)) - 1.0) > clip
    return jnp.mean(outside.astype(jnp.float32))


def clip_fraction(log_ratio: jax.Array, clip: float) -> float:
    """Fraction of rows whose likelihood ratio lies outside `1 ± clip`."""
    return float(_clip_fraction_jit(log_ratio, clip))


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


@jax.jit
def weighted_sum(values: jax.Array, weights: jax.Array) -> jax.Array:
    """Sum per-row losses with constant logical-minibatch coefficients."""
    return jnp.sum(values.astype(jnp.float32) * weights.astype(jnp.float32))


@jax.jit
def selected_mean(values: jax.Array, selected: jax.Array) -> jax.Array:
    """Mean of `values` [B] over the rows of bool `selected` [B]."""
    count = jnp.sum(selected.astype(jnp.float32))
    return jnp.sum(jnp.where(selected, values, 0.0)) / jnp.maximum(count, 1.0)


@jax.jit
def _check_behavior_jit(
    logs: jax.Array, actions: jax.Array, selected_logs: jax.Array, valid: jax.Array
) -> jax.Array:
    safe = jnp.where(valid, logs, -jnp.inf)
    in_range = (actions >= 0) & (actions < logs.shape[-1])
    safe_actions = jnp.where(in_range, actions, 0)[..., None].astype(jnp.int32)
    chosen_valid = jnp.take_along_axis(valid, safe_actions, axis=-1).squeeze(-1)
    chosen_log = jnp.take_along_axis(logs, safe_actions, axis=-1).squeeze(-1)
    return jnp.stack(
        [
            jnp.all(jnp.any(valid, axis=-1)),
            jnp.all(jnp.isfinite(logs) | jnp.logical_not(valid)),
            jnp.all(jnp.isneginf(logs) | valid),
            jnp.all(jnp.abs(jax.scipy.special.logsumexp(safe, axis=-1)) <= 1e-5),
            jnp.all(in_range),
            jnp.all(chosen_valid),
            jnp.all(
                jnp.abs(chosen_log - selected_logs)
                <= 1e-5 + 1e-5 * jnp.abs(selected_logs)
            ),
        ]
    )


def check_behavior(
    logs: jax.Array, actions: jax.Array, selected_logs: jax.Array, valid: jax.Array
) -> None:
    """Admit normalized behavior and its selected legal action."""
    if logs.shape != valid.shape:
        raise NumericalError("log_shape", {"logs": logs, "valid": valid})
    tensors = dict(logs=logs, actions=actions, selected_logs=selected_logs, valid=valid)
    if actions.shape != valid.shape[:-1] or selected_logs.shape != actions.shape:
        raise NumericalError("behavior_shape", tensors)
    if bool(np.asarray(_check_behavior_jit(logs, actions, selected_logs, valid)).all()):
        return
    check_logs(logs, valid)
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
