"""Local numerical health, independent of tracker availability and RNG.

Batch measurements cover every collected row. A learner reports each optimizer
step through `StepRecorder`. The player's `OptimizerHealth` samples gradient
norms and parameter displacement on the first step of iteration 1 and every
25th iteration. Finiteness checks run on every step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

from manabot.infra.profiler import Profiler

if TYPE_CHECKING:
    from manabot.training.rollout.actions import PackedActions
    from manabot.training.updates.backend import AdmittedRollout, Device, UpdateBackend
    from manabot.training.updates.objective import Array

HEALTH_INTERVAL = 25
# Only these policy parameters are exclusive to the critic in every aggregation.
CRITIC_READOUT_PREFIXES = ("value_head.", "value_readout.")


class StepSample(TypedDict, total=False):
    """Measurements supplied by a learner as they become available during a step."""

    gradient_norm_before: float
    gradient_norm_after: float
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


class StepRecorder(Protocol):
    """Observe optimizer steps without changing the loss, step or RNG.

    `track(section)` times "Backward and gradient clipping" and "Optimizer
    step". Each ends at a finite check that already waits for the device.
    `rejecting()` wraps the whole step, so it sees every `NumericalError`.
    On a sampled step the learner reports clipped gradient measurements before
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


def parameter_movement(delta: float, scale: float) -> StepSample:
    """A step's L2 displacement, relative to the pre-step weights when they are nonzero."""
    return {
        "parameter_delta_l2": delta,
        "parameter_relative_delta": delta / scale if scale > 0 else delta,
    }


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
            error.health = dict(self.health)  # type: ignore[attr-defined]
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


class MinibatchChecks:
    """Reduce each check on device and retain its recipe for strict diagnosis."""

    def __init__(self) -> None:
        self.flags: list[Array] = []
        self.checks: list[CheckSet] = []

    def add(self, checks: CheckSet) -> None:
        def defer(condition: Array, invariant: str, **tensors: Array) -> None:
            self.flags.append(condition.all())

        checks(check=defer)
        self.checks.append(checks)

    def diagnose(self, require: Require[Array]) -> None:
        for checks in self.checks:
            checks(check=require)


def check_finite_objective(loss: Array, *, check: Require[Array]) -> None:
    check(loss.abs() < float("inf"), "nonfinite_objective", loss=loss)


class MinibatchReadback:
    """One logical optimizer step's checks and diagnostic scalars.

    Replays only the first failing chunk's checks, over its original outputs.
    The evidence callable prepares its observation again only on failure.
    """

    def __init__(self, backend: "UpdateBackend") -> None:
        self.backend = backend
        self._scalars: list[Array] = []
        self._checks: list[
            tuple[int, MinibatchChecks, Callable[[], Mapping[str, Array]]]
        ] = []
        self._metrics: list[tuple[int, str, float]] = []
        self.totals: dict[str, float] = {}

    def add(
        self,
        checks: MinibatchChecks,
        evidence: Callable[[], Mapping[str, Array]],
        metrics: dict[str, Array],
        *,
        row_metrics: dict[str, Array],
        row_weight: float,
    ) -> None:
        self._checks.append((len(self._scalars), checks, evidence))
        self._scalars.append(self.backend.arrays.all_flags(checks.flags))
        for name, value in metrics.items():
            self._metrics.append((len(self._scalars), name, 1.0))
            self._scalars.append(self.backend.rl.constant(value))
        for name, value in row_metrics.items():
            self._metrics.append((len(self._scalars), name, row_weight))
            self._scalars.append(self.backend.rl.constant(value))

    def finish(self) -> None:
        values = self.backend.arrays.read_scalars(self._scalars)
        rl = self.backend.rl
        for index, checks, evidence in self._checks:
            if not values[index]:
                with failure_tensors(evidence, rl.NumericalError):
                    checks.diagnose(rl.require)
                    raise RuntimeError("failed minibatch check passed on replay")
        for index, name, weight in self._metrics:
            self.totals[name] = (
                self.totals.get(name, 0.0) + float(values[index]) * weight
            )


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
