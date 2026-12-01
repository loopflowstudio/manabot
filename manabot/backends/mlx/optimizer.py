"""MLX Adam and AdamW on float32 masters with portable per-parameter clocks."""

import mlx.core as mx
import mlx.optimizers as optim


class Adam(optim.Optimizer):
    """Bias-corrected Adam with optional decoupled weight decay.

    MLX supplies dense gradients. Each leaf advances with the optimizer's
    global clock and retains the lag of its saved update count.
    """

    def __init__(
        self,
        learning_rate: float = 2.5e-4,
        *,
        eps: float = 1e-5,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__()
        self.learning_rate = learning_rate
        self.eps = eps
        self.weight_decay = weight_decay

    def init_single(self, parameter: mx.array, state: dict[str, mx.array]) -> None:
        state["m"] = mx.zeros_like(parameter)
        state["v"] = mx.zeros_like(parameter)

    def apply_single(
        self, gradient: mx.array, parameter: mx.array, state: dict[str, mx.array]
    ) -> mx.array:
        step = self.step if "lag" not in state else self.step - state["lag"]
        beta1, beta2 = 0.9, 0.999
        m = beta1 * state["m"] + (1 - beta1) * gradient
        v = beta2 * state["v"] + (1 - beta2) * mx.square(gradient)
        state["m"], state["v"] = m, v
        rate = self.learning_rate / (1 - beta1**step)
        correction = mx.rsqrt(1 - beta2**step)
        if self.weight_decay:
            parameter = parameter * (1 - self.learning_rate * self.weight_decay)
        return parameter - (rate * m) / (mx.sqrt(v) * correction + self.eps)
