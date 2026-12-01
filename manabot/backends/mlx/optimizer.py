"""MLX Adam and AdamW on float32 masters with portable per-parameter clocks.

`Adam` applies one compiled `adam_step` per update, so each leaf's moment
update and step fuse into one kernel. Its state is flat and passed to the
step explicitly, so `restore_adam` may replace it after tracing.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

BETA1, BETA2 = 0.9, 0.999


def adam_step(
    step: mx.array,
    learning_rate: mx.array,
    gradients: dict[str, mx.array],
    parameters: dict[str, mx.array],
    moments: dict[str, mx.array],
    lags: dict[str, mx.array],
    eps: float,
    weight_decay: float,
) -> tuple[mx.array, dict[str, mx.array], dict[str, mx.array]]:
    """Compute one Adam update over matching leaves keyed by MLX tree path.

    `moments` holds each gradient leaf's `<leaf>.m` and `<leaf>.v`, the keys
    `Adam.state` uses, and the updated moments return under the same keys. A
    leaf named in `lags` started `lag` steps after the global clock, so its
    bias correction uses `next_step - lag`; every other leaf uses the global
    clock. `lags` is read only. A nonzero `weight_decay` shrinks each
    parameter by `learning_rate * weight_decay` before the step (AdamW)."""
    next_step = step + 1
    rate = learning_rate / (1 - BETA1**next_step)
    correction = mx.rsqrt(1 - BETA2**next_step)
    weights: dict[str, mx.array] = {}
    updated: dict[str, mx.array] = {}
    for name, gradient in gradients.items():
        m = BETA1 * moments[f"{name}.m"] + (1 - BETA1) * gradient
        v = BETA2 * moments[f"{name}.v"] + (1 - BETA2) * mx.square(gradient)
        leaf_rate, leaf_correction = rate, correction
        if (lag := lags.get(name)) is not None:
            age = next_step - lag
            leaf_rate = learning_rate / (1 - BETA1**age)
            leaf_correction = mx.rsqrt(1 - BETA2**age)
        parameter = parameters[name]
        if weight_decay:
            parameter = parameter * (1 - learning_rate * weight_decay)
        weights[name] = parameter - (leaf_rate * m) / (
            mx.sqrt(v) * leaf_correction + eps
        )
        updated[f"{name}.m"], updated[f"{name}.v"] = m, v
    return next_step, weights, updated


_compiled_adam_step = mx.compile(adam_step)


class Adam:
    """Bias-corrected Adam with optional decoupled weight decay, compiled by default.

    `state` is flat, keyed by MLX tree path: `step` (uint64), `learning_rate`
    (float32) and each stepped leaf's `<leaf>.m`, `<leaf>.v` and, for a leaf
    imported behind the global clock, `<leaf>.lag`. Dense updates advance
    every leaf with the global clock, preserving any lag; fresh leaves use the
    global clock. State is an explicit input to the step, so assigning a new
    `state` also works after tracing.
    """

    def __init__(
        self,
        learning_rate: float = 2.5e-4,
        *,
        eps: float = 1e-5,
        weight_decay: float = 0.0,
        compiled: bool = True,
    ) -> None:
        self.state: dict[str, mx.array] = {"step": mx.array(0, dtype=mx.uint64)}
        self.learning_rate = learning_rate
        self.eps = eps
        self.weight_decay = weight_decay
        self.run_step = _compiled_adam_step if compiled else adam_step

    @property
    def step(self) -> mx.array:
        return self.state["step"]

    @property
    def learning_rate(self) -> mx.array:
        return self.state["learning_rate"]

    @learning_rate.setter
    def learning_rate(self, rate: float | mx.array) -> None:
        self.state["learning_rate"] = mx.array(rate, dtype=mx.float32)

    def apply_gradients(
        self, gradients: dict[str, object], parameters: dict[str, object]
    ) -> dict[str, object]:
        """Advance optimizer state in place and return weights for the gradient tree."""
        state = self.state
        grads: dict[str, mx.array] = {}
        weights: dict[str, mx.array] = {}
        moments: dict[str, mx.array] = {}
        lags: dict[str, mx.array] = {}

        def collect(name: str, gradient: mx.array, parameter: mx.array) -> None:
            grads[name] = gradient
            weights[name] = parameter
            m, v = f"{name}.m", f"{name}.v"
            if m in state:
                moments[m], moments[v] = state[m], state[v]
            else:
                moments[m] = moments[v] = mx.zeros_like(parameter)
            if (lag := state.get(f"{name}.lag")) is not None:
                lags[name] = lag

        # Traverse only the parameters with gradients, even when passed a whole Module.
        tree_map_with_path(collect, gradients, parameters)
        step, updated, next_moments = self.run_step(
            self.step,
            self.learning_rate,
            grads,
            weights,
            moments,
            lags,
            self.eps,
            self.weight_decay,
        )
        # Leaves absent from this gradient tree keep their moments.
        self.state = {**state, **next_moments, "step": step}
        return tree_map_with_path(lambda name, _: updated[name], gradients)

    def update(self, model: nn.Module, gradients: dict[str, object]) -> None:
        """Apply gradients to the model and optimizer state in place."""
        model.update(self.apply_gradients(gradients, model))
