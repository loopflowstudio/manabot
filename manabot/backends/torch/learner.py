"""The torch learner: optimizer state, precision and the guarded update step.

`Learner` bundles a trainable policy with its Adam optimizer, its
forward precision and a profiler. Updates compute a differentiable loss and
pass it to `Learner.step`. `gradient_step` runs backward, gradient clipping and the
optimizer for any `nn.Module`, refusing to step on a loss or gradients it
cannot trust (`NumericalError`, `manabot.backends.torch.rl`); an optional
`StepRecorder` (the player's `OptimizerHealth` in
`manabot.training.updates.health` is one) observes what it did. `update_ema`
keeps the averaged model that evaluation and exports read. Shared precision
contexts cover policy forwards.
"""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Final

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.precision import forward_precision, validate_precision
from manabot.backends.torch.rl import NumericalError, float64_operand, require
from manabot.infra.profiler import Profiler
from manabot.training.updates.health import (
    UNRECORDED_STEP,
    critic_readout_parameter,
    parameter_movement,
    pre_step_norms,
)

if TYPE_CHECKING:
    # Annotations only: the update step and EMA serve any model, so importing
    # them loads neither the player's network nor the training configuration.
    from manabot.training.learning import Precision
    from manabot.training.updates.health import StepRecorder, StepSample

# -- Update step ---------------------------------------------------------------


def check_objective(loss: Tensor) -> None:
    """Raise NumericalError for a loss that is detached or nonfinite."""
    require_attached(loss)
    require(torch.isfinite(loss), "nonfinite_objective", loss=loss)


def require_attached(loss: Tensor) -> None:
    if not loss.requires_grad:
        raise NumericalError("detached_objective", {"loss": loss})


def set_learning_rate(optimizer: torch.optim.Optimizer, rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = rate


def gradient_step(
    loss: Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    *,
    recorder: "StepRecorder | None" = None,
    separate_critic_clip: bool = False,
    accumulated: bool = False,
    validate: Callable[[], None] | None = None,
    learning_rate: float | None = None,
) -> Tensor:
    """Zero, backward, clip to `max_grad_norm`, step; return the global pre-clip norm.

    Raises before stepping on a detached or nonfinite loss, a loss that reaches
    no parameter, or nonfinite gradients; the model and optimizer are then
    unchanged. Raises after stepping if a parameter became nonfinite.
    `accumulated` preserves gradients already backpropagated by execution chunks;
    clipping and Adam still occur exactly once at the logical boundary.
    `separate_critic_clip` gives the critic readout and the remaining parameters
    independent norm limits.
    """
    recorder = recorder if recorder is not None else UNRECORDED_STEP
    with recorder.rejecting():
        if validate is None:
            check_objective(loss)
        else:
            try:
                with recorder.track("Minibatch readback"):
                    validate()
                require_attached(loss)
            except NumericalError:
                optimizer.zero_grad(set_to_none=True)
                raise
        named = dict(model.named_parameters())
        parameters = named.values()
        if not accumulated:
            optimizer.zero_grad(set_to_none=True)
        sample: StepSample | None = None
        with recorder.track("Backward and gradient clipping"):
            if not accumulated:
                loss.backward()
            grads = {name: p.grad for name, p in named.items() if p.grad is not None}
            if not grads:
                raise NumericalError("missing_all_gradients", {"loss": loss})
            try:
                # error_if_nonfinite reads the norm on the host: the device wait
                # that ends the backward timer. Keep PyTorch's clipping
                # arithmetic while sampling between its check and in-place clip.
                norm = torch.nn.utils.get_total_norm(
                    grads.values(), error_if_nonfinite=True
                )
            except RuntimeError as error:
                raise NumericalError(
                    "nonfinite_gradients",
                    {f"gradient/{name}": grad for name, grad in grads.items()},
                ) from error
            pre = squared_sums(grads.values()) if recorder.sampling() else None
            if separate_critic_clip:
                critic: list[nn.Parameter] = []
                remaining: list[nn.Parameter] = []
                for name in grads:
                    group = critic if critic_readout_parameter(name) else remaining
                    group.append(named[name])
                torch.nn.utils.clip_grad_norm_(critic, max_grad_norm)
                torch.nn.utils.clip_grad_norm_(remaining, max_grad_norm)
            else:
                torch.nn.utils.clip_grads_with_norm_(parameters, max_grad_norm, norm)
            if pre is not None:
                sample = step_health(named, grads, norm, pre)
                recorder.record_sample(sample)
        with recorder.track("Optimizer step"):
            before = (
                [p.detach().clone() for p in parameters] if sample is not None else []
            )
            if learning_rate is not None:
                set_learning_rate(optimizer, learning_rate)
            optimizer.step()
            # One flat read: per-tensor checks cost two launches per parameter tensor.
            if not torch.isfinite(
                torch.cat([p.detach().flatten() for p in parameters])
            ).all():
                raise NumericalError(
                    "nonfinite_parameters_after_step",
                    {f"parameter/{name}": p for name, p in named.items()},
                )
            if sample is not None:
                recorder.record_sample(
                    parameter_movement(
                        parameter_delta_squares(named, before),
                        sample["module_parameter_norm"],
                    )
                )
            recorder.record_step()
    return norm


@torch.no_grad()
def update_ema(averaged: nn.Module, model: nn.Module, rate: float) -> None:
    """Move `averaged`'s parameters toward `model`'s by `1 - rate`; copy buffers.

    Initialize with `deepcopy(model)`. Regimes advance it once per
    collection/update iteration, including filtered skips. Buffers describe the
    current model and are copied exactly. Which of the two acts is the
    caller's choice; this changes neither.
    """
    if not 0 <= rate < 1:
        raise ValueError("EMA rate must be in [0, 1)")
    for name, dest in averaged.named_parameters():
        dest.lerp_(model.get_parameter(name), 1 - rate)
    for name, dest in averaged.named_buffers():
        dest.copy_(model.get_buffer(name))


# -- Learner -------------------------------------------------------------------


def _use_fused_adam(device: torch.device, parameters: list[nn.Parameter]) -> bool:
    """Enable fused Adam on CUDA and MPS when every parameter matches and is floating-point."""
    return (
        device.type in {"cuda", "mps"}
        and bool(parameters)
        and all(
            p.device.type == device.type and p.is_floating_point() for p in parameters
        )
    )


class Learner[M: nn.Module]:
    """Trainable policy and Adam state shared by every update.

    The profiler times learning phases between existing device waits; it adds
    no synchronization and draws no training randomness.
    """

    def __init__(
        self,
        agent: M,
        device: torch.device | str,
        *,
        minibatch_rows: int,
        precision: "Precision" = "float32",
        execution_rows: int | None = None,
        bootstrap_rows: int | None = None,
        execution_nodes: int = 32_768,
        execution_edges: int = 131_072,
        fused_adam: bool = True,
        compile_forward: bool = True,
    ) -> None:
        if minibatch_rows < 1:
            raise ValueError("minibatch_rows must be positive")
        if any(v is not None and v < 1 for v in (execution_rows, bootstrap_rows)):
            raise ValueError("execution row limits must be positive")
        if execution_nodes < 1 or execution_edges < 1:
            raise ValueError("execution graph limits must be positive")
        self.execution_rows, self.bootstrap_rows = execution_rows, bootstrap_rows
        # Per-forward Scene graph size; policies without a graph never read these.
        self.execution_nodes, self.execution_edges = execution_nodes, execution_edges
        self.device = torch.device(device)
        validate_precision(precision, self.device)
        # Checkpoint admission returns eval mode. Recurrent CUDA kernels need
        # a training-mode forward before backward, including on warm starts.
        self.agent: Final[M] = agent.to(self.device).train()
        # v11 policies opt into Inductor for CUDA training.
        if hasattr(self.agent, "_compile_forward"):
            self.agent._compile_forward = compile_forward and self.device.type == "cuda"
        if hasattr(self.agent, "_compile_programs"):
            self.agent._compile_programs = (
                compile_forward and self.device.type == "cuda" and precision == "bf16"
            )
        self.minibatch_rows = minibatch_rows
        self.precision: Precision = precision
        # The learning rule sets the rate before stepping; retain the initial
        # Adam configuration in snapshots even when selection skips all rows.
        parameters = list(self.agent.parameters())
        self.optimizer = torch.optim.Adam(
            parameters,
            lr=2.5e-4,
            eps=1e-5,
            fused=fused_adam and _use_fused_adam(self.device, parameters),
        )
        self.profiler = Profiler()

    def forward_precision(self) -> AbstractContextManager[object]:
        """Wrap each policy forward; callers cast its outputs to float32."""
        return forward_precision(self.precision, self.device)

    def set_learning_rate(self, rate: float) -> None:
        """The rate every following optimizer step uses."""
        set_learning_rate(self.optimizer, rate)

    def step(
        self,
        loss: Tensor,
        max_grad_norm: float,
        *,
        recorder: "StepRecorder | None" = None,
        separate_critic_clip: bool = False,
        accumulated: bool = False,
        validate: Callable[[], None] | None = None,
        learning_rate: float | None = None,
    ) -> Tensor:
        """`gradient_step` on this learner's policy and optimizer: the
        pre-clip gradient norm."""
        return gradient_step(
            loss,
            self.agent,
            self.optimizer,
            max_grad_norm,
            recorder=recorder,
            separate_critic_clip=separate_critic_clip,
            accumulated=accumulated,
            validate=validate,
            learning_rate=learning_rate,
        )

    def accumulate(self, loss: Tensor, *, first: bool) -> None:
        """Backpropagate one contribution. The logical step checks its finiteness."""
        require_attached(loss)
        if first:
            self.optimizer.zero_grad(set_to_none=True)
        loss.backward()


def execution_spans(
    count: int, rows: int, *budgets: tuple[np.ndarray, int]
) -> list[tuple[int, int]]:
    """Greedy contiguous [start, stop) chunks of at most `rows` of `count` rows.

    Each budget is (per-row sizes, limit per chunk). A chunk always takes one
    row, so an oversized row runs alone.
    """
    totals = [(np.cumsum(np.r_[0, sizes]), limit) for sizes, limit in budgets]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < count:
        stop = min(start + rows, count)
        for total, limit in totals:
            fits = np.searchsorted(total, total[start] + limit, side="right") - 1
            stop = min(stop, int(fits))
        stop = max(stop, start + 1)
        spans.append((start, stop))
        start = stop
    return spans


def squared_sums(tensors: Iterable[Tensor]) -> Tensor:
    """Sum squares per tensor, retaining the learner's diagnostic precision."""
    return torch.stack(
        [float64_operand(t.detach()).double().square().sum() for t in tensors]
    )


def step_health(
    parameters: dict[str, nn.Parameter],
    grads: dict[str, Tensor],
    norm_before: Tensor,
    pre: Tensor,
) -> "StepSample":
    """Record pre-step weights and both sides of clipping on the sampled step."""
    weights = squared_sums(parameters.values())
    active = int(torch.stack([grad.any() for grad in grads.values()]).sum())
    return {
        **pre_step_norms(
            dict(zip(grads, pre.tolist(), strict=True)),
            dict(zip(parameters, weights.tolist(), strict=True)),
        ),
        "gradient_norm_before": float(norm_before),
        "gradient_norm_after": float(squared_sums(grads.values()).sum().sqrt()),
        "gradient_missing_tensors": sum(
            p.requires_grad and p.grad is None for p in parameters.values()
        ),
        "gradient_zero_tensors": len(grads) - active,
        "gradient_nonzero_tensors": active,
        "frozen_parameter_tensors": sum(
            not p.requires_grad for p in parameters.values()
        ),
    }


def parameter_delta_squares(
    parameters: dict[str, nn.Parameter], before: list[Tensor]
) -> dict[str, float]:
    """Per-tensor squared L2 displacement of a sampled step in float64 arithmetic."""
    squares = torch.stack(
        [
            (float64_operand(p.detach()).double() - float64_operand(b).double())
            .square()
            .sum()
            for p, b in zip(parameters.values(), before, strict=True)
        ]
    )
    return dict(zip(parameters, squares.tolist(), strict=True))
