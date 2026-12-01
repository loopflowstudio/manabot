"""Local numerical health, independent of tracker availability and RNG.

Batch measurements cover every collected row. A learner reports each optimizer
step through `StepRecorder`. The player's `OptimizerHealth` samples gradient
norms and parameter displacement on the first step of iteration 1 and every
25th iteration. Finiteness checks run on every step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
import math
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

from manabot.infra.profiler import Profiler

if TYPE_CHECKING:
    from manabot.training.rollout.actions import PackedActions
    from manabot.training.updates.backend import (
        AdmittedRollout,
        Arrays,
        Device,
        UpdateBackend,
    )
    from manabot.training.updates.objective import Array

HEALTH_INTERVAL = 25


class StepSample(TypedDict, total=False):
    """Measurements supplied by a learner as they become available during a step."""

    gradient_norm_before: float
    gradient_norm_after: float
    module_gradient_norm: dict[str, float]
    module_parameter_norm: dict[str, float]
    # Pre-clip norm over critic-only parameters (value_head, value_readout).
    # The rest of gradient_norm_before is shared encoder and actor; encoder
    # gradients from the value loss are not separated.
    gradient_norm_critic_readout: float
    # Pre-clip norm of the value token, present only in the value_token
    # aggregation. Actor and critic share it: policy and value loss both reach it.
    gradient_norm_value_token: float
    gradient_missing_tensors: int
    gradient_zero_tensors: int
    gradient_nonzero_tensors: int
    frozen_parameter_tensors: int
    parameter_delta_l2: float
    parameter_relative_delta: float
    module_parameter_relative_delta_max: float


class StepRecorder(Protocol):
    """Observe optimizer steps without changing the loss, step or RNG.

    `track(section)` times "Backward and gradient clipping" and "Optimizer
    step". Each ends at a finite check that already waits for the device.
    `rejecting()` wraps the whole step, so it sees every `NumericalError`.
    On a sampled step the learner reports gradient and parameter norms before
    Adam, then parameter displacement after its finite check. Every completed
    step calls `record_step`, including those without a sample.
    """

    def track(self, section: str) -> AbstractContextManager[object]: ...

    def rejecting(self) -> AbstractContextManager[object]: ...

    def sampling(self) -> bool: ...

    def record_sample(self, sample: StepSample) -> None: ...

    def record_step(self) -> None: ...


class UnrecordedStep:
    """A step without an observer performs no timing or sampling."""

    def track(self, section: str) -> AbstractContextManager[object]:
        return nullcontext()

    def rejecting(self) -> AbstractContextManager[object]:
        return nullcontext()

    def sampling(self) -> bool:
        return False

    def record_sample(self, sample: StepSample) -> None:
        pass

    def record_step(self) -> None:
        pass


UNRECORDED_STEP: StepRecorder = UnrecordedStep()


def health_module_of(name: str) -> str:
    """Group policy parameters by top-level module, splitting object attention by layer."""
    parts = name.split(".", 2)
    if parts[0] == "attention" and len(parts) > 1:
        return "attention_0"
    if parts[0] == "extra_attention" and len(parts) == 3 and parts[1].isdecimal():
        return f"attention_{int(parts[1]) + 1}"
    return parts[0]


def pre_step_norms(
    gradient_squares: Mapping[str, float], parameter_squares: Mapping[str, float]
) -> StepSample:
    """Group pre-clip gradients and pre-step weights from per-tensor sums of squares."""
    weights: dict[str, float] = {}
    gradients: dict[str, float] = {}
    critic_square = 0.0
    for name, weight_square in parameter_squares.items():
        module = health_module_of(name)
        # Include every module even when the loss reaches none of its parameters.
        grad_square = gradient_squares.get(name, 0.0)
        weights[module] = weights.get(module, 0.0) + weight_square
        gradients[module] = gradients.get(module, 0.0) + grad_square
        if name.startswith(("value_head.", "value_readout.")):
            critic_square += grad_square
    sample = StepSample(
        module_parameter_norm={
            module: math.sqrt(total) for module, total in weights.items()
        },
        module_gradient_norm={
            module: math.sqrt(total) for module, total in gradients.items()
        },
        gradient_norm_critic_readout=math.sqrt(critic_square),
    )
    if "value_token" in parameter_squares:
        sample["gradient_norm_value_token"] = math.sqrt(
            gradient_squares.get("value_token", 0.0)
        )
    return sample


def parameter_movement(
    delta_squares: Mapping[str, float],
    module_parameter_norm: Mapping[str, float],
) -> StepSample:
    """Global and worst-module L2 displacement, relative to pre-step weights when nonzero."""
    module_squares: dict[str, float] = {}
    for name, square in delta_squares.items():
        module = health_module_of(name)
        module_squares[module] = module_squares.get(module, 0.0) + square
    delta = math.sqrt(math.fsum(delta_squares.values()))
    scale = math.hypot(*module_parameter_norm.values())
    relative_deltas = [
        math.sqrt(square) / norm if norm > 0 else math.sqrt(square)
        for module, square in module_squares.items()
        for norm in (module_parameter_norm.get(module, 0.0),)
    ]
    return {
        "parameter_delta_l2": delta,
        "parameter_relative_delta": delta / scale if scale > 0 else delta,
        "module_parameter_relative_delta_max": max(relative_deltas, default=0.0),
    }


class BehaviorLogRatio(TypedDict):
    """Pre-step collection-vs-learner log-probability drift on the first minibatch."""

    behavior_log_ratio_abs_max: float
    behavior_log_ratio_abs_p99: float
    behavior_log_ratio_abs_mean: float
    behavior_log_ratio_selected_abs_max: float


class NumericalHealth(StepSample, total=False):
    legal_logit_gap_max: float
    legal_probability_min: float
    legal_underflow_count: int
    nonfinite_count: int
    forced_rows: int
    zero_advantage_rows: int
    actor_rows: int
    critic_rows: int
    empty_actor_batch: int
    optimizer_steps: int
    skipped_steps: int
    rejected_steps: int
    sampled_steps: int
    clip_fraction: float
    behavior_log_ratio_abs_max: float
    behavior_log_ratio_abs_p99: float
    behavior_log_ratio_abs_mean: float
    behavior_log_ratio_selected_abs_max: float


def _behavior_log_ratio_diffs(
    logs: NDArray[np.floating],
    behavior_logs: NDArray[np.floating],
    actions: NDArray[np.integer],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    if logs.ndim != 2 or behavior_logs.shape != logs.shape:
        raise ValueError(
            "behavior log-ratio requires matching 2D learner and behavior log-probabilities"
        )
    if actions.shape != (logs.shape[0],):
        raise ValueError("behavior log-ratio requires one sampled action per row")
    # Mask illegal padding before subtracting so `-inf - (-inf)` never becomes NaN.
    legal = np.isfinite(behavior_logs)
    if not legal.any():
        raise ValueError("behavior log-ratio requires at least one legal action")
    legal_diffs = np.abs(logs[legal] - behavior_logs[legal])
    row_index = np.arange(logs.shape[0])
    selected_diffs = np.abs(
        logs[row_index, actions] - behavior_logs[row_index, actions]
    )
    return legal_diffs, selected_diffs


def _summarize_behavior_log_ratio(
    legal_diffs: NDArray[np.floating],
    selected_diffs: NDArray[np.floating],
) -> BehaviorLogRatio:
    return BehaviorLogRatio(
        behavior_log_ratio_abs_max=float(legal_diffs.max()),
        behavior_log_ratio_abs_p99=float(np.percentile(legal_diffs, 99)),
        behavior_log_ratio_abs_mean=float(legal_diffs.mean()),
        behavior_log_ratio_selected_abs_max=float(selected_diffs.max()),
    )


def behavior_log_ratio(
    logs: NDArray[np.floating],
    behavior_logs: NDArray[np.floating],
    actions: NDArray[np.integer],
) -> BehaviorLogRatio:
    """Absolute log-probability drift between learner and behavior forwards on host arrays."""
    legal_diffs, selected_diffs = _behavior_log_ratio_diffs(
        logs, behavior_logs, actions
    )
    return _summarize_behavior_log_ratio(legal_diffs, selected_diffs)


class BehaviorLogRatioAccumulator:
    """Accumulates pre-step drift across execution chunks of the first logical minibatch."""

    def __init__(self) -> None:
        self._legal: list[NDArray[np.floating]] = []
        self._selected: list[NDArray[np.floating]] = []

    def add(
        self,
        logs: NDArray[np.floating],
        behavior_logs: NDArray[np.floating],
        actions: NDArray[np.integer],
    ) -> None:
        legal_diffs, selected_diffs = _behavior_log_ratio_diffs(
            logs, behavior_logs, actions
        )
        self._legal.append(legal_diffs)
        self._selected.append(selected_diffs)

    def summary(self) -> BehaviorLogRatio:
        return _summarize_behavior_log_ratio(
            np.concatenate(self._legal), np.concatenate(self._selected)
        )


def batch_health(
    action_data: "PackedActions",
    advantages: NDArray[np.floating],
    selected: NDArray[np.bool_],
    *,
    actor_only: bool,
) -> NumericalHealth:
    """Measurements over every collected row; `advantages` and `selected` are
    host rows of any one shape."""
    logs = action_data.log_probabilities
    probabilities = np.exp(logs)
    starts = action_data.offsets[:-1]
    gaps = np.maximum.reduceat(logs, starts) - np.minimum.reduceat(logs, starts)
    return NumericalHealth(
        legal_logit_gap_max=float(gaps.max()),
        legal_probability_min=float(probabilities.min()),
        legal_underflow_count=int((probabilities == 0).sum()),
        nonfinite_count=int((~np.isfinite(logs)).sum()),
        forced_rows=int((action_data.legal_counts == 1).sum()),
        zero_advantage_rows=int((advantages == 0).sum()),
        actor_rows=int(selected.sum()),
        critic_rows=selected.size if actor_only else int(selected.sum()),
        empty_actor_batch=int(not selected.any()),
        optimizer_steps=0,
        skipped_steps=0,
        rejected_steps=0,
        sampled_steps=0,
    )


class OptimizerHealth:
    """Record what `gradient_step` does to one iteration's `NumericalHealth`.

    Counts steps and rejections on every step. Detailed gradient and parameter
    measurements sample the first step of iteration 1 and every 25th
    iteration. Recording never changes the loss, the step or any RNG.

    `backend` supplies the numerical refusal type. Its learner measures
    gradients and parameter changes.
    With a profiler, `gradient_step` times backward and the optimizer step
    separately; each ends at a finite check that already waits for the device,
    so timing adds no synchronization.
    """

    def __init__(
        self,
        health: NumericalHealth,
        iteration: int,
        profiler: Profiler | None = None,
        *,
        backend: "UpdateBackend",
    ) -> None:
        self.health = health
        self._refusal: type[Exception] = backend.rl.NumericalError
        self.measure = iteration == 1 or iteration % HEALTH_INTERVAL == 0
        self.profiler = profiler or Profiler(enabled=False)

    def track(self, section: str) -> AbstractContextManager[object]:
        return self.profiler.track(section)

    @contextmanager
    def rejecting(self) -> Iterator[None]:
        """Count a NumericalError as a rejected step and attach the record."""
        try:
            yield
        except self._refusal as error:
            self.health["rejected_steps"] += 1
            error.health = deepcopy(self.health)  # type: ignore[attr-defined]
            raise

    def sampling(self) -> bool:
        """Whether the coming step is this iteration's detailed sample."""
        return self.measure and not self.health["sampled_steps"]

    def record_sample(self, sample: StepSample) -> None:
        self.health.update(sample)
        self.health["sampled_steps"] = 1

    def record_step(self) -> None:
        self.health["optimizer_steps"] += 1


class Require[A](Protocol):
    def __call__(self, condition: A, invariant: str, **tensors: A) -> None: ...


class CheckSet(Protocol):
    def __call__(self, *, check: Require[Array]) -> None: ...


def chunk_health(arrays: Arrays, checks: Sequence[CheckSet]) -> Array:
    """Keep one device flag per chunk until the optimizer reads it."""
    flags: list[Array] = []

    def defer(condition: Array, invariant: str, **tensors: Array) -> None:
        flags.append(condition.all())

    for run in checks:
        run(check=defer)
    return arrays.all_flags(flags)


def check_finite_objective(loss: Array, *, check: Require[Array]) -> None:
    check(loss.abs() < float("inf"), "nonfinite_objective", loss=loss)


class MinibatchReadback:
    """One logical optimizer step's checks and diagnostic scalars.

    The first step can also read policy logs for the behavior drift summary.
    Its summary is attached before any failed checks are replayed.
    Replays only the first failing chunk's checks, over its original outputs.
    The evidence callable prepares its observation again only on failure.
    """

    def __init__(self, backend: "UpdateBackend") -> None:
        self.backend = backend
        self._chunks: list[
            tuple[Array, Sequence[CheckSet], Callable[[], Mapping[str, Array]]]
        ] = []
        self._metrics: list[tuple[Array, str, float]] = []
        self._behavior: list[tuple[Array, np.ndarray, np.ndarray]] = []
        self.totals: dict[str, float] = {}

    def add(
        self,
        checks: Sequence[CheckSet],
        evidence: Callable[[], Mapping[str, Array]],
        metrics: dict[str, Array],
        *,
        row_metrics: dict[str, Array],
        row_weight: float,
    ) -> None:
        flag = chunk_health(self.backend.arrays, checks)
        self._chunks.append((flag, checks, evidence))
        for group, weight in ((metrics, 1.0), (row_metrics, row_weight)):
            for name, value in group.items():
                self._metrics.append((self.backend.rl.constant(value), name, weight))

    def add_behavior(
        self, logs: Array, behavior_logs: np.ndarray, actions: np.ndarray
    ) -> None:
        self._behavior.append((logs, behavior_logs, actions))

    def finish(self, *, health: NumericalHealth) -> None:
        scalars = [flag for flag, _, _ in self._chunks]
        scalars.extend(value for value, _, _ in self._metrics)
        diagnostics = self.backend.arrays.read_diagnostics(
            scalars + [logs for logs, _, _ in self._behavior]
        )
        if self._behavior:
            behavior = BehaviorLogRatioAccumulator()
            start = len(scalars)
            for _, behavior_logs, actions in self._behavior:
                end = start + behavior_logs.size
                logs = diagnostics[start:end].astype(behavior_logs.dtype, copy=False)
                behavior.add(logs.reshape(behavior_logs.shape), behavior_logs, actions)
                start = end
            health.update(behavior.summary())
        values = iter(diagnostics[: len(scalars)])
        rl = self.backend.rl
        for _, checks, evidence in self._chunks:
            if not next(values):
                with failure_tensors(evidence, rl.NumericalError):
                    for run in checks:
                        run(check=rl.require)
                    raise RuntimeError("failed minibatch check passed on replay")
        for value, (_, name, weight) in zip(values, self._metrics, strict=True):
            self.totals[name] = self.totals.get(name, 0.0) + float(value) * weight


@contextmanager
def failure_tensors(
    tensors: Callable[[], Mapping[str, Any]],
    refusal: type[Exception],
) -> Iterator[None]:
    """Attach `tensors()` to a `refusal` (the backend's `rl.NumericalError`)
    raised inside, then re-raise it.

    The callable runs only on failure. Tensors from the failing check take
    precedence over minibatch context.
    """
    try:
        yield
    except refusal as error:
        evidence = error.tensors  # type: ignore[attr-defined]
        if "minibatch_indexes" not in evidence:
            for name, tensor in tensors().items():
                evidence.setdefault(name, tensor)
        raise


def minibatch_evidence(
    admitted: AdmittedRollout,
    rows_host: NDArray[np.int64],
    device: Device,
    *,
    logits: Array,
    value_logits: Array,
    valid: Array,
    actions: Array,
    behavior_logs: Array,
    reference: Array,
    advantages: Array,
    value_targets: Array,
    actor_selected: Array,
    indexes: Array,
) -> dict[str, Array]:
    """Rebuild the failing chunk's prepared input for a bounded incident."""
    obs, _ = admitted.rows(rows_host, device)
    return {
        "logits": logits,
        "value_logits": value_logits,
        "valid": valid,
        "actions": actions,
        "behavior_logs": behavior_logs,
        "reference": reference,
        "advantages": advantages,
        "value_targets": value_targets,
        "actor_selected": actor_selected,
        "minibatch_indexes": indexes,
        **{
            f"minibatch_observation/{key}": value
            for key, value in admitted.evidence(obs).items()
        },
    }
