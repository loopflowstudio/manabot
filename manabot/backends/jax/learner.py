"""The JAX learner: fused XLA Adam optimizer and guarded update step.

`Learner` bundles a `JAXActorCritic` with its float32 Adam state (betas
0.9/0.999, eps 1e-5, per-parameter bias-correction lag for portable resumes)
and a profiler. `loss` runs `jax.value_and_grad` over the update's objective
closure while binding the traced parameter dict onto `agent._traced_params` so
the forward executes inside its compiled XLA graph and differentiates in one
fused XLA backward pass. `step` executes global gradient-norm clipping, finiteness
checks and Adam in a single compiled XLA kernel.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from manabot.backends.jax.arrays import (
    JAXPrecision,
    all_finite,
    flat_numpy,
    jax_device,
    training_precision,
)
from manabot.backends.jax.rl import NumericalError, deferred_checks, require
from manabot.infra.profiler import Profiler
from manabot.training.updates.health import (
    CRITIC_READOUT_PREFIXES,
    UNRECORDED_STEP,
    StepRecorder,
    StepSample,
    parameter_movement,
)

if TYPE_CHECKING:
    from manabot.backends.jax.policy import JAXActorCritic
    from manabot.policy.checkpoint import ParameterArrays
    from manabot.policy.protocol import Precision
    from manabot.training.learning import Precision as TrainingPrecision


def check_objective(loss: jax.Array) -> None:
    """Raise NumericalError for a nonfinite loss."""
    require(jnp.isfinite(loss), "nonfinite_objective", loss=loss)


def no_grad() -> AbstractContextManager[object]:
    """Compute constants. JAX records no graph outside a differentiated call."""
    return nullcontext()


@jax.jit
def _ema_step(
    target: dict[str, jax.Array], source: dict[str, jax.Array], decay: jax.Array
) -> dict[str, jax.Array]:
    one_minus = 1.0 - decay
    return jax.tree.map(lambda t, s: t * decay + s * one_minus, target, source)


def update_ema(ema: "JAXActorCritic", agent: "JAXActorCritic", decay: float) -> None:
    """Update `ema` weights in place toward `agent`."""
    if not 0 <= decay < 1:
        raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
    decay_arr = jax.device_put(jnp.asarray(decay, dtype=jnp.float32), ema.device)
    ema.params = _ema_step(ema.params, agent.params, decay_arr)
    ema.clear_cache()


@jax.jit
def _add_trees(
    left: dict[str, jax.Array], right: dict[str, jax.Array]
) -> dict[str, jax.Array]:
    return jax.tree.map(jnp.add, left, right)


@jax.jit
def _clip_grads_jit(
    grads: dict[str, jax.Array], max_grad_norm: jax.Array
) -> tuple[dict[str, jax.Array], jax.Array, jax.Array]:
    leaves = jax.tree.leaves(grads)
    sq_sum = jnp.sum(jnp.stack([jnp.sum(g.astype(jnp.float32) ** 2) for g in leaves]))
    norm = jnp.sqrt(sq_sum)
    finite = jnp.isfinite(norm)
    scale = jnp.minimum(1.0, max_grad_norm / (norm + 1e-6))
    clipped = jax.tree.map(lambda g: g * scale, grads)
    return clipped, norm, finite


@jax.jit
def _adam_update_jit(
    params: dict[str, jax.Array],
    clipped: dict[str, jax.Array],
    m_tree: dict[str, jax.Array],
    v_tree: dict[str, jax.Array],
    lag_tree: dict[str, jax.Array],
    next_step: jax.Array,
    lr: jax.Array,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    beta1 = jnp.asarray(0.9, dtype=jnp.float32)
    beta2 = jnp.asarray(0.999, dtype=jnp.float32)
    eps = jnp.asarray(1e-5, dtype=jnp.float32)

    def update_leaf(
        p: jax.Array, g: jax.Array, m: jax.Array, v: jax.Array, lag: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        step_p = jnp.maximum(next_step - lag, 1).astype(jnp.float32)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        rate = lr / (1.0 - beta1**step_p)
        correction = jax.lax.rsqrt(1.0 - beta2**step_p)
        p_new = p - (rate * m_new) / (jnp.sqrt(v_new) * correction + eps)
        return p_new, m_new, v_new

    new_params: dict[str, jax.Array] = {}
    new_m: dict[str, jax.Array] = {}
    new_v: dict[str, jax.Array] = {}
    for name in params:
        p_n, m_n, v_n = update_leaf(
            params[name], clipped[name], m_tree[name], v_tree[name], lag_tree[name]
        )
        new_params[name] = p_n
        new_m[name] = m_n
        new_v[name] = v_n
    finite = all_finite(new_params.values())
    return new_params, new_m, new_v, finite


@jax.jit
def _fused_clip_and_adam_jit(
    params: dict[str, jax.Array],
    grads: dict[str, jax.Array],
    m_tree: dict[str, jax.Array],
    v_tree: dict[str, jax.Array],
    lag_tree: dict[str, jax.Array],
    next_step: jax.Array,
    lr: jax.Array,
    max_grad_norm: jax.Array,
) -> tuple[
    dict[str, jax.Array],
    dict[str, jax.Array],
    dict[str, jax.Array],
    jax.Array,
    jax.Array,
    jax.Array,
]:
    clipped, norm, grads_finite = _clip_grads_jit(grads, max_grad_norm)
    cand_params, cand_m, cand_v, params_finite = _adam_update_jit(
        params, clipped, m_tree, v_tree, lag_tree, next_step, lr
    )
    out_params = jax.tree.map(
        lambda new, old: jnp.where(grads_finite, new, old), cand_params, params
    )
    out_m = jax.tree.map(
        lambda new, old: jnp.where(grads_finite, new, old), cand_m, m_tree
    )
    out_v = jax.tree.map(
        lambda new, old: jnp.where(grads_finite, new, old), cand_v, v_tree
    )
    return out_params, out_m, out_v, norm, grads_finite, params_finite


@jax.jit
def _squared_sums_jit(values: list[jax.Array]) -> jax.Array:
    return jnp.stack([jnp.sum(jnp.square(v.astype(jnp.float32))) for v in values])


@jax.jit
def _nonzero_flags_jit(values: list[jax.Array]) -> jax.Array:
    return jnp.stack([jnp.any(v != 0) for v in values])


def l2_norm(squares: NDArray[np.float32]) -> float:
    return float(np.sqrt(squares.sum(dtype=np.float64)))


class Learner:
    """Trainable JAX policy and Adam state shared by every update."""

    def __init__(
        self,
        agent: "JAXActorCritic",
        device: str | jax.Device = "cpu",
        *,
        minibatch_rows: int,
        precision: "TrainingPrecision | Precision | None" = None,
        execution_rows: int | None = None,
        bootstrap_rows: int | None = None,
    ) -> None:
        if any(v is not None and v < 1 for v in (execution_rows, bootstrap_rows)):
            raise ValueError("execution row limits must be positive")
        if minibatch_rows < 1:
            raise ValueError("minibatch_rows must be positive")
        target = jax_device(device)
        if precision is not None:
            resolved = training_precision(precision, device=target)
            agent.set_precision(resolved)
        agent.to(target)
        self.agent = agent
        self.device = target
        self.minibatch_rows = minibatch_rows
        self.execution_rows = execution_rows
        self.bootstrap_rows = bootstrap_rows
        agent.clear_cache()
        self.profiler = Profiler()
        self.learning_rate: float = 2.5e-4
        self.step_count: int = 0
        self.adam_m: dict[str, jax.Array] = {
            name: jax.device_put(jnp.zeros_like(val), target)
            for name, val in agent.params.items()
        }
        self.adam_v: dict[str, jax.Array] = {
            name: jax.device_put(jnp.zeros_like(val), target)
            for name, val in agent.params.items()
        }
        self.adam_lag: dict[str, jax.Array] = {
            name: jax.device_put(jnp.asarray(0, dtype=jnp.int32), target)
            for name in agent.params
        }
        self._pending: tuple[jax.Array, dict[str, jax.Array]] | None = None
        self._accumulated: dict[str, jax.Array] | None = None

    @property
    def precision(self) -> JAXPrecision:
        return self.agent.precision

    def forward_precision(self) -> AbstractContextManager[object]:
        return self.agent.forward_precision()

    def set_learning_rate(self, rate: float) -> None:
        """The rate every following optimizer step uses."""
        self.learning_rate = float(rate)

    def loss(
        self, objective: Callable[[], tuple[jax.Array, ...]]
    ) -> tuple[jax.Array, ...]:
        """Evaluate `objective` with parameter gradients in one compiled backward pass."""
        self.agent.clear_cache()

        def traced_objective(
            params: dict[str, jax.Array],
        ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            with self.agent.bind_params(params):
                result = objective()
            primary = result[0].astype(jnp.float32)
            return primary, result[1:]

        with deferred_checks():
            (primary, aux), grads = jax.value_and_grad(
                traced_objective, has_aux=True
            )(self.agent.params)
        outputs = (primary, *aux)
        self._pending = (primary, grads)
        return outputs

    def accumulate(self, loss: jax.Array, *, first: bool) -> None:
        """Accumulate chunk gradients without stepping; clip and Adam stay at the logical boundary."""
        check_objective(loss)
        gradients = self._gradients(loss)
        self._pending = None
        if first:
            self._accumulated = gradients
        else:
            if self._accumulated is None:
                raise ValueError("accumulate(first=False) requires an active batch")
            self._accumulated = _add_trees(self._accumulated, gradients)

    def _gradients(self, loss: jax.Array) -> dict[str, jax.Array]:
        if self._pending is None or self._pending[0] is not loss:
            raise ValueError("step and gradients take the loss `loss` last returned")
        return self._pending[1]

    def step(
        self,
        loss: jax.Array,
        max_grad_norm: float,
        *,
        recorder: StepRecorder | None = None,
        accumulated: bool = False,
    ) -> jax.Array:
        """Clip the global gradient norm to `max_grad_norm` and apply Adam."""
        if accumulated:
            if self._accumulated is None:
                raise ValueError(
                    "step(accumulated=True) requires accumulated gradients"
                )
            gradients = self._accumulated
            self._accumulated = None
        else:
            gradients = self._gradients(loss)
            self._pending = None
        recorder = recorder if recorder is not None else UNRECORDED_STEP
        next_step = jax.device_put(
            jnp.asarray(self.step_count + 1, dtype=jnp.int32), self.device
        )
        lr_arr = jax.device_put(
            jnp.asarray(self.learning_rate, dtype=jnp.float32), self.device
        )
        max_norm_arr = jax.device_put(
            jnp.asarray(max_grad_norm, dtype=jnp.float32), self.device
        )
        with recorder.rejecting():
            check_objective(loss)
            sampling = recorder.sampling()
            if not sampling:
                # Single fused XLA kernel for norm + clip + Adam + finite checks.
                with recorder.track("Backward and gradient clipping"):
                    (
                        new_params,
                        new_m,
                        new_v,
                        norm,
                        grads_finite,
                        params_finite,
                    ) = _fused_clip_and_adam_jit(
                        self.agent.params,
                        gradients,
                        self.adam_m,
                        self.adam_v,
                        self.adam_lag,
                        next_step,
                        lr_arr,
                        max_norm_arr,
                    )
                    checks = np.asarray(jnp.stack([grads_finite, params_finite]))
                    if not bool(checks[0]):
                        raise NumericalError(
                            "nonfinite_gradients",
                            {f"gradient/{k}": v for k, v in gradients.items()},
                        )
                with recorder.track("Optimizer step"):
                    if not bool(checks[1]):
                        raise NumericalError(
                            "nonfinite_parameters_after_step",
                            {f"parameter/{k}": v for k, v in new_params.items()},
                        )
                    self.agent.params = new_params
                    self.adam_m = new_m
                    self.adam_v = new_v
                    self.step_count += 1
                    self.agent.clear_cache()
                    recorder.record_step()
                return norm

            with recorder.track("Backward and gradient clipping"):
                clipped, norm, grads_finite = _clip_grads_jit(gradients, max_norm_arr)
                before = dict(self.agent.params)
                sample = gradient_health(gradients, clipped, before)
                if not bool(grads_finite):
                    raise NumericalError(
                        "nonfinite_gradients",
                        {f"gradient/{k}": v for k, v in gradients.items()},
                    )
                recorder.record_sample(sample)
            with recorder.track("Optimizer step"):
                new_params, new_m, new_v, params_finite = _adam_update_jit(
                    self.agent.params,
                    clipped,
                    self.adam_m,
                    self.adam_v,
                    self.adam_lag,
                    next_step,
                    lr_arr,
                )
                if not bool(params_finite):
                    raise NumericalError(
                        "nonfinite_parameters_after_step",
                        {f"parameter/{k}": v for k, v in new_params.items()},
                    )
                self.agent.params = new_params
                self.adam_m = new_m
                self.adam_v = new_v
                self.step_count += 1
                self.agent.clear_cache()
                names = list(new_params.keys())
                deltas = _squared_sums_jit([new_params[n] - before[n] for n in names])
                scales = _squared_sums_jit([before[n] for n in names])
                delta_norm = l2_norm(np.asarray(deltas))
                scale_norm = l2_norm(np.asarray(scales))
                recorder.record_sample(parameter_movement(delta_norm, scale_norm))
                recorder.record_step()
        return norm

    def gradients(self, loss: jax.Array) -> ParameterArrays:
        """Unclipped gradients of `loss` in canonical layout, without stepping."""
        return flat_numpy(self._gradients(loss))

    def parameters(self) -> ParameterArrays:
        """A host copy of the parameters in canonical layout."""
        return flat_numpy(self.agent.params)


def gradient_health(
    gradients: dict[str, jax.Array],
    clipped: dict[str, jax.Array],
    parameters: dict[str, jax.Array],
) -> StepSample:
    """Sample at the clipping check. Only per-leaf scalars reach the host."""
    names = list(gradients.keys())
    pre = np.asarray(_squared_sums_jit([gradients[n] for n in names]))
    post = np.asarray(_squared_sums_jit([clipped[n] for n in names]))
    nonzero = np.asarray(_nonzero_flags_jit([clipped[n] for n in names]))
    critic = [
        i for i, name in enumerate(names) if name.startswith(CRITIC_READOUT_PREFIXES)
    ]
    active = int(np.count_nonzero(nonzero))
    sample: StepSample = {
        "gradient_norm_before": l2_norm(pre),
        "gradient_norm_after": l2_norm(post),
        "gradient_norm_critic_readout": l2_norm(pre[critic]),
        "gradient_missing_tensors": len(parameters.keys() - gradients.keys()),
        "gradient_zero_tensors": len(clipped) - active,
        "gradient_nonzero_tensors": active,
        "frozen_parameter_tensors": 0,
    }
    if "value_token" in parameters:
        token = [i for i, name in enumerate(names) if name == "value_token"]
        sample["gradient_norm_value_token"] = l2_norm(pre[token])
    return sample
