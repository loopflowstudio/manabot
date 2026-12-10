"""Two prepared inputs are the same function of the policy's parameters.

Float32 checks the production forward and backward. Gradients are compared in
float64: float32 roundoff between equivalent recurrence layouts can cross a ReLU
kink and flip its derivative, or lose a small entry to cancellation.
"""

from copy import deepcopy
from functools import partial
from typing import Any

import numpy as np
import torch
from torch import Tensor

from manabot.backends.torch.arrays import _replace_arrays, cpu_input, on_device
from manabot.backends.torch.policy import ActorCritic
from manabot.policy.prepare import Prepared

# Logits are float32 even from a float64 model: the policy casts its scores.
_assert_outputs_close = partial(torch.testing.assert_close, atol=2e-6, rtol=2e-5)


def assert_same_function(
    model: ActorCritic,
    expected: Prepared[np.ndarray],
    actual: Prepared[np.ndarray],
    *,
    weighted: bool = False,
    steps: int = 1,
) -> dict[str, Tensor]:
    """Compare outputs and gradients, leaving the caller's model as it was.

    `weighted` gives row i weight i+1, exposing sorted tails, suppressed
    duplicates and averaged shared gradients. `steps` compares again after each
    parameter update. Returns the last float64 gradients of `actual`.
    """
    inputs = [on_device(prepared, "cpu") for prepared in (expected, actual)]
    with torch.no_grad():
        reference = model.forward_distribution(inputs[0])
    model.zero_grad(set_to_none=True)
    logits, values = model.forward_distribution(inputs[1])
    _assert_outputs_close((logits, values), reference)
    (logits.sum() + values.sum()).backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    model.zero_grad(set_to_none=True)

    exact = deepcopy(model).double()
    inputs = [_float64(prepared) for prepared in (expected, actual)]
    gradients: dict[str, Tensor] = {}
    for _ in range(steps):
        results = [_gradients(exact, prepared, weighted) for prepared in inputs]
        (outputs_a, gradients_a), (outputs_b, gradients) = results
        _assert_outputs_close(outputs_b, outputs_a)
        # A failure names the parameter; item [0] is the values.
        torch.testing.assert_close(
            (outputs_b[1], gradients),
            (outputs_a[1], gradients_a),
            atol=1e-11,
            rtol=1e-10,
        )
        with torch.no_grad():
            for name, parameter in exact.named_parameters():
                if name in gradients:
                    parameter.add_(gradients[name], alpha=-1e-5)
    return gradients


def _gradients(
    model: ActorCritic, prepared: Any, weighted: bool
) -> tuple[tuple[Tensor, Tensor], dict[str, Tensor]]:
    model.zero_grad(set_to_none=True)
    logits, values = model.forward_distribution(prepared)
    weights = torch.ones((len(values), 1), dtype=torch.float64)
    if weighted:
        weights = weights.cumsum(0)
    (logits.mul(weights).sum() + values.mul(weights).sum()).backward()
    return (logits.detach(), values.detach()), {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _float64(prepared: Prepared[np.ndarray]) -> Any:
    return _replace_arrays(
        prepared,
        lambda a: cpu_input(a.astype(np.float64) if a.dtype.kind == "f" else a),
    )
