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

type _PendingCheck = tuple[Callable[[], jax.Array], Callable[[], None]]
_DEFERRED_CHECKS: ContextVar[list[_PendingCheck] | None] = ContextVar(
    "_DEFERRED_CHECKS", default=None
)


@contextmanager
def deferred_checks() -> Iterator[None]:
    """Defer concrete `@jax.jit` invariant checks until after `value_and_grad` exits.

    Calling a `@jax.jit` function on concrete (`_primal`) arrays inside an
    un-JITted `jax.value_and_grad` misses JAX's cache on every transient
    `JVPTrace`. Recording thunks and invoking them here after the trace closes
    keeps JIT cache sizes constant and batches all checks into one host sync.
    """
    pending: list[_PendingCheck] = []
    token = _DEFERRED_CHECKS.set(pending)
    try:
        yield
    finally:
        _DEFERRED_CHECKS.reset(token)
    if not pending:
        return
    flags = [compute_flag() for compute_flag, _ in pending]
    results = np.asarray(jnp.stack(flags))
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


@jax.jit
def _all_true_jit(cond: jax.Array) -> jax.Array:
    return jnp.all(cond)


def _all_bucketed(cond: jax.Array) -> jax.Array:
    if cond.ndim == 0:
        return cond.astype(jnp.bool_)
    b = cond.shape[0]
    b_pad = _rl_bucket(b)
    return _all_true_jit(_pad_b(cond.astype(jnp.bool_), b_pad, fill=True))


def require(condition: jax.Array, invariant: str, **tensors: jax.Array) -> None:
    """Raise `NumericalError(invariant)` unless every element of `condition` holds."""
    cond = _primal(condition)
    pending = _DEFERRED_CHECKS.get()
    if pending is not None:
        captured = {k: _primal(v) for k, v in tensors.items()}

        def _raise() -> None:
            raise NumericalError(
                invariant, {**captured, "failed": jnp.logical_not(cond)}
            )

        pending.append((lambda c=cond: _all_bucketed(c), _raise))
        return
    if not bool(_all_bucketed(cond)):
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


def _rl_bucket(b: int) -> int:
    if b <= 64:
        return 64
    if b <= 256:
        return 256
    if b <= 512:
        return 512
    return 1 << (b - 1).bit_length()


def _pad_b(arr: jax.Array, target_b: int, fill: float | int | bool = 0) -> jax.Array:
    b = arr.shape[0]
    if b >= target_b:
        return arr
    pad_widths = [(0, target_b - b)] + [(0, 0)] * (arr.ndim - 1)
    return jnp.pad(arr, pad_widths, constant_values=fill)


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


@jax.jit
def _policy_logs_flags_jit(
    logits: jax.Array, valid: jax.Array, logs: jax.Array, b_real: jax.Array
) -> jax.Array:
    live = jnp.arange(logits.shape[0], dtype=jnp.int32) < b_real
    live_2d = live[:, None]
    illegal = jnp.logical_not(valid)
    return jnp.stack(
        [
            jnp.all(jnp.where(live, jnp.any(valid, axis=-1), True)),
            jnp.all(jnp.where(live_2d, jnp.isfinite(logits) | illegal, True)),
            jnp.all(jnp.where(live_2d, jnp.isfinite(logs) | illegal, True)),
        ]
    )


def policy_logs(logits: jax.Array, valid: jax.Array) -> jax.Array:
    """Normalize in float32 for both behavior and learning, including half forwards.

    Padding is -inf and legal logs must be finite. Uses double-where masking so
    reverse-mode autodiff never produces NaN gradients on masked slots.
    """
    logits = logits.astype(jnp.float32)
    if logits.shape != valid.shape or logits.ndim < 2:
        raise NumericalError("policy_shape", {"logits": logits, "valid": valid})
    l_p_raw = _primal(logits)
    v_p_raw = _primal(valid)
    if logits.ndim == 2:
        b = logits.shape[0]
        b_pad = _rl_bucket(b)
        pad_logits = _pad_b(logits, b_pad, fill=0.0)
        pad_valid = _pad_b(valid, b_pad, fill=False)
        eff_valid = pad_valid.at[b:, 0].set(True) if b_pad > b else pad_valid
        logs_pad = _policy_logs_math_jit(pad_logits, eff_valid)
        logs = logs_pad[:b]
        lp_pad, vp_pad, op_pad = _primal(pad_logits), _primal(pad_valid), _primal(logs_pad)

        def _compute_flags() -> jax.Array:
            return jnp.all(
                _policy_logs_flags_jit(
                    lp_pad, vp_pad, op_pad, jnp.asarray(b, dtype=jnp.int32)
                )
            )
    else:
        logs = _policy_logs_math_jit(logits, valid)
        o_p_raw = _primal(logs)

        def _compute_flags() -> jax.Array:
            l_2d = l_p_raw.reshape(-1, l_p_raw.shape[-1])
            v_2d = v_p_raw.reshape(-1, v_p_raw.shape[-1])
            o_2d = o_p_raw.reshape(-1, o_p_raw.shape[-1])
            b_rows = l_2d.shape[0]
            bp = _rl_bucket(b_rows)
            return jnp.all(
                _policy_logs_flags_jit(
                    _pad_b(l_2d, bp, fill=0.0),
                    _pad_b(v_2d, bp, fill=False),
                    _pad_b(o_2d, bp, fill=0.0),
                    jnp.asarray(b_rows, dtype=jnp.int32),
                )
            )

    o_p_captured = _primal(logs)

    def _raise_granular() -> None:
        illegal = jnp.logical_not(v_p_raw)
        require(
            jnp.any(v_p_raw, axis=-1),
            "empty_legal_support",
            logits=l_p_raw,
            valid=v_p_raw,
        )
        require(
            jnp.isfinite(l_p_raw) | illegal,
            "nonfinite_legal_logits",
            logits=l_p_raw,
            valid=v_p_raw,
        )
        require(
            jnp.isfinite(o_p_captured) | illegal,
            "nonfinite_legal_logs",
            logs=o_p_captured,
            logits=l_p_raw,
            valid=v_p_raw,
        )

    pending = _DEFERRED_CHECKS.get()
    if pending is not None:
        pending.append((_compute_flags, _raise_granular))
        return logs
    if not bool(_compute_flags()):
        _raise_granular()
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
    probabilities: jax.Array, valid: jax.Array, b_real: jax.Array
) -> jax.Array:
    live = jnp.arange(probabilities.shape[0], dtype=jnp.int32) < b_real
    live_2d = live[:, None]
    illegal = jnp.logical_not(valid)
    return jnp.stack(
        [
            jnp.all(jnp.where(live, jnp.any(valid, axis=-1), True)),
            jnp.all(jnp.where(live_2d, jnp.isfinite(probabilities), True)),
            jnp.all(jnp.where(live_2d, probabilities >= 0, True)),
            jnp.all(jnp.where(live_2d, (probabilities > 0) | illegal, True)),
            jnp.all(jnp.where(live_2d, (probabilities == 0) | valid, True)),
            jnp.all(
                jnp.where(
                    live, jnp.abs(jnp.sum(probabilities, axis=-1) - 1.0) <= 2e-5, True
                )
            ),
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

    def _compute_flags() -> jax.Array:
        p_2d = p_primal.reshape(-1, p_primal.shape[-1])
        v_2d = v_primal.reshape(-1, v_primal.shape[-1])
        b = p_2d.shape[0]
        b_pad = _rl_bucket(b)
        flags = _check_probabilities_jit(
            _pad_b(p_2d, b_pad, fill=0.0),
            _pad_b(v_2d, b_pad, fill=False),
            jnp.asarray(b, dtype=jnp.int32),
        )
        return jnp.all(flags if positive else flags.at[3].set(True))

    pending = _DEFERRED_CHECKS.get()
    if pending is not None:
        pending.append((_compute_flags, _raise_granular))
        return
    if not bool(_compute_flags()):
        _raise_granular()


@jax.jit
def _check_logs_jit(
    logs: jax.Array, valid: jax.Array, b_real: jax.Array
) -> jax.Array:
    live = jnp.arange(logs.shape[0], dtype=jnp.int32) < b_real
    live_2d = live[:, None]
    eff_valid = jnp.where(
        live_2d, valid, jnp.arange(valid.shape[-1])[None, :] == 0
    )
    eff_logs = jnp.where(live_2d, logs, jnp.where(eff_valid, 0.0, -jnp.inf))
    safe = jnp.where(eff_valid, eff_logs, -jnp.inf)
    return jnp.stack(
        [
            jnp.all(jnp.where(live, jnp.any(valid, axis=-1), True)),
            jnp.all(
                jnp.where(live_2d, jnp.isfinite(logs) | jnp.logical_not(valid), True)
            ),
            jnp.all(jnp.where(live_2d, jnp.isneginf(logs) | valid, True)),
            jnp.all(
                jnp.where(
                    live, jnp.abs(jax.scipy.special.logsumexp(safe, axis=-1)) <= 1e-5, True
                )
            ),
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

    def _compute_flags() -> jax.Array:
        l_2d = l_primal.reshape(-1, l_primal.shape[-1])
        v_2d = v_primal.reshape(-1, v_primal.shape[-1])
        b = l_2d.shape[0]
        b_pad = _rl_bucket(b)
        flags = _check_logs_jit(
            _pad_b(l_2d, b_pad, fill=-jnp.inf),
            _pad_b(v_2d, b_pad, fill=False),
            jnp.asarray(b, dtype=jnp.int32),
        )
        return jnp.all(flags)

    pending = _DEFERRED_CHECKS.get()
    if pending is not None:
        pending.append((_compute_flags, _raise_granular))
        return
    if not bool(_compute_flags()):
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
    log_ratio: jax.Array, advantages: jax.Array, clip: jax.Array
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
    b = log_ratio.shape[0]
    b_pad = _rl_bucket(b)
    return _clipped_surrogate_jit(
        _pad_b(log_ratio, b_pad, fill=0.0),
        _pad_b(advantages, b_pad, fill=0.0),
        jnp.asarray(clip, dtype=jnp.float32),
    )[:b]


@jax.jit
def _legal_kl_jit(left: jax.Array, right: jax.Array, valid: jax.Array) -> jax.Array:
    safe_left = jnp.where(valid, left, 0.0)
    safe_right = jnp.where(valid, right, 0.0)
    probs = jnp.where(valid, jnp.exp(safe_left), 0.0)
    return jnp.sum(probs * (safe_left - safe_right), axis=-1)


def legal_kl(left: jax.Array, right: jax.Array, valid: jax.Array) -> jax.Array:
    """KL(left || right) per row with double-where gradient safety."""
    if left.ndim == 2:
        b = left.shape[0]
        b_pad = _rl_bucket(b)
        return _legal_kl_jit(
            _pad_b(left, b_pad, fill=0.0),
            _pad_b(right, b_pad, fill=0.0),
            _pad_b(valid, b_pad, fill=False),
        )[:b]
    return _legal_kl_jit(left, right, valid)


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
    b = value_logits.shape[0]
    b_pad = _rl_bucket(b)
    return _categorical_value_loss_jit(
        _pad_b(value_logits, b_pad, fill=0.0),
        _pad_b(targets, b_pad, fill=0.0),
    )[:b]


@jax.jit
def _entropy_jit(logs: jax.Array, valid: jax.Array) -> jax.Array:
    safe_logs = jnp.where(valid, logs, 0.0)
    probs = jnp.where(valid, jnp.exp(safe_logs), 0.0)
    return -jnp.sum(probs * safe_logs, axis=-1)


def entropy(logs: jax.Array, valid: jax.Array) -> jax.Array:
    """Policy entropy [B] of normalized log-probabilities `[B,A]` over `valid` entries."""
    if logs.ndim == 2:
        b = logs.shape[0]
        b_pad = _rl_bucket(b)
        return _entropy_jit(
            _pad_b(logs, b_pad, fill=0.0),
            _pad_b(valid, b_pad, fill=False),
        )[:b]
    return _entropy_jit(logs, valid)


@jax.jit
def _clip_fraction_jit(
    log_ratio: jax.Array, clip: jax.Array, b_real: jax.Array
) -> jax.Array:
    live = jnp.arange(log_ratio.shape[0], dtype=jnp.int32) < b_real
    outside = (jnp.abs(jnp.exp(jax.lax.stop_gradient(log_ratio)) - 1.0) > clip) & live
    return jnp.sum(outside.astype(jnp.float32)) / jnp.maximum(
        b_real.astype(jnp.float32), 1.0
    )


def clip_fraction(log_ratio: jax.Array, clip: float) -> float:
    """Fraction of rows whose likelihood ratio lies outside `1 ± clip`."""
    flat = log_ratio.reshape(-1)
    b = flat.shape[0]
    b_pad = _rl_bucket(b)
    return float(
        _clip_fraction_jit(
            _pad_b(flat, b_pad, fill=0.0),
            jnp.asarray(clip, dtype=jnp.float32),
            jnp.asarray(b, dtype=jnp.int32),
        )
    )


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
def _weighted_sum_jit(values: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(values.astype(jnp.float32) * weights.astype(jnp.float32))


def weighted_sum(values: jax.Array, weights: jax.Array) -> jax.Array:
    """Sum per-row losses with constant logical-minibatch coefficients."""
    b = values.shape[0]
    b_pad = _rl_bucket(b)
    return _weighted_sum_jit(
        _pad_b(values, b_pad, fill=0.0), _pad_b(weights, b_pad, fill=0.0)
    )


@jax.jit
def _selected_mean_jit(values: jax.Array, selected: jax.Array) -> jax.Array:
    count = jnp.sum(selected.astype(jnp.float32))
    return jnp.sum(jnp.where(selected, values, 0.0)) / jnp.maximum(count, 1.0)


def selected_mean(values: jax.Array, selected: jax.Array) -> jax.Array:
    """Mean of `values` [B] over the rows of bool `selected` [B]."""
    b = values.shape[0]
    b_pad = _rl_bucket(b)
    return _selected_mean_jit(
        _pad_b(values, b_pad, fill=0.0), _pad_b(selected, b_pad, fill=False)
    )


def rl_compile_counts() -> dict[str, int]:
    return {
        "rl_logs": int(_policy_logs_math_jit._cache_size()),
        "rl_cprob": int(_check_probabilities_jit._cache_size()),
        "rl_clogs": int(_check_logs_jit._cache_size()),
        "rl_surr": int(_clipped_surrogate_jit._cache_size()),
        "rl_kl": int(_legal_kl_jit._cache_size()),
        "rl_val": int(_categorical_value_loss_jit._cache_size()),
        "rl_ent": int(_entropy_jit._cache_size()),
        "rl_cf": int(_clip_fraction_jit._cache_size()),
        "rl_wsum": int(_weighted_sum_jit._cache_size()),
        "rl_smean": int(_selected_mean_jit._cache_size()),
    }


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
