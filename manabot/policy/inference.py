"""Execution profiles and host inputs for fixed-weight policy inference."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Literal

import numpy as np

from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.admission import Spec, native_rows
from manabot.policy.prepare import AttentionLayout, FactLayout, Prepared, prepare
from manabot.policy.protocol import BackendName, BackendPolicy
from manabot.policy.spans import PolicyObservation
from manabot.sim.registration import EvalPrecision

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
Logits = Callable[[Prepared[np.ndarray]], np.ndarray]
type CheckpointProjection = Callable[[PolicyObservation], Prepared[np.ndarray]]
type HostForward = Callable[
    [Prepared[np.ndarray], bool], tuple[np.ndarray, np.ndarray | None]
]


class InferenceProfile(StrEnum):
    """Host row layouts shared by checkpoint and collection forwards."""

    PADDED = "padded"
    DEVICE_DEFAULT = "device_default"
    BUCKETED = "bucketed"
    LIVE_TOKENS = "live_tokens"
    COMPACT = "compact"

    @classmethod
    def from_shapes(cls, *, bucketed: bool, live_tokens: bool) -> "InferenceProfile":
        if live_tokens:
            return cls.COMPACT if bucketed else cls.LIVE_TOKENS
        return cls.BUCKETED if bucketed else cls.DEVICE_DEFAULT

    @classmethod
    def for_academy(
        cls,
        device: EvalTarget,
        *,
        bucketed: bool | None = None,
        live_tokens: bool | None = None,
    ) -> "InferenceProfile":
        """Academy uses compact CUDA inputs for play and search."""
        compact = device == "cuda"
        return cls.from_shapes(
            bucketed=compact if bucketed is None else bucketed,
            live_tokens=compact if live_tokens is None else live_tokens,
        )

    @classmethod
    def _missing_(cls, value: object) -> "InferenceProfile | None":
        # Accept the original benchmark CLI and recorded execution labels.
        if value == "arena":
            return cls.PADDED
        if value == "interactive":
            return cls.DEVICE_DEFAULT
        return None

    @property
    def bucketed(self) -> bool:
        return self in (self.BUCKETED, self.COMPACT)

    @property
    def live_tokens(self) -> bool:
        return self in (self.LIVE_TOKENS, self.COMPACT)


@dataclass(frozen=True)
class InferenceExecution:
    profile: InferenceProfile
    backend: BackendName
    device: EvalTarget
    precision: EvalPrecision
    bucketed_shapes: bool
    attention: AttentionLayout
    facts: FactLayout


def inference_execution(
    profile: InferenceProfile,
    backend: BackendName,
    device: EvalTarget,
    precision: EvalPrecision,
    *,
    attention_on: bool,
) -> InferenceExecution:
    attention: AttentionLayout
    facts: FactLayout
    if profile == InferenceProfile.PADDED:
        attention, facts = "padded", "padded"
    else:
        attention, facts = device_layout(
            backend,
            device,
            attention_on=attention_on,
            bucketed=profile.bucketed,
            live_tokens=profile.live_tokens,
        )
    return InferenceExecution(
        profile, backend, device, precision, profile.bucketed, attention, facts
    )


def device_layout(
    backend: BackendName,
    device: str,
    *,
    attention_on: bool,
    bucketed: bool,
    live_tokens: bool,
) -> tuple[AttentionLayout, FactLayout]:
    """Resolve the attention and fact layouts used to prepare inference rows."""
    if backend == "mlx":
        attention: AttentionLayout = (
            "live_tokens" if live_tokens and attention_on else "used_columns"
        )
        return attention, "padded" if bucketed else "used_columns"

    attention = "padded"
    if attention_on:
        if live_tokens:
            attention = "live_tokens"
        elif device == "cpu":
            attention = "used_columns"
        elif device == "mps":
            attention = "bucketed_columns"
    if device == "mps":
        return attention, "bucketed_live_rows"
    if device == "cpu" and not bucketed:
        return attention, "used_columns"
    return attention, "padded"


def checkpoint_projection(
    spec: Spec,
    *,
    bucketed: bool = False,
    attention: AttentionLayout = "padded",
    facts: FactLayout = "padded",
) -> CheckpointProjection:
    """Bind the host layout once. The placed checkpoint already owns its catalog."""
    binding = spec.binding
    model = spec.model

    def project(batch: PolicyObservation) -> Prepared[np.ndarray]:
        return prepare(
            native_rows(batch, spec, bucketed=bucketed),
            spec.packed_input,
            binding=binding,
            attention=attention,
            facts=facts,
            include_programs=False,
            value_token=model.value_aggregation == "value_token",
            memory_summaries=model.decision_memory_summaries
            if model.decision_memory != "none"
            else 0,
            memory_fold=model.decision_memory == "gru",
        )

    return project


@dataclass(frozen=True)
class PolicyEvaluator:
    """A resident checkpoint, its input layout and its synchronous host forward."""

    policy: BackendPolicy
    execution: InferenceExecution
    project: CheckpointProjection
    run: HostForward
    profiler: Profiler
    metrics: ForwardMetrics | None

    def prepare(self, batch: PolicyObservation) -> Prepared[np.ndarray]:
        with self.profiler.track("prepare"):
            return self.project(batch)

    def _forward(
        self, batch: Prepared[np.ndarray], *, values: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        start = perf_counter() if self.metrics is not None else 0.0
        with self.profiler.track("forward"):
            logits, critic = self.run(batch, values)
            with self.profiler.track("mask"):
                logits = np.where(batch.legal, logits, -np.inf)
        if self.metrics is not None:
            self.metrics.calls += 1
            self.metrics.rows += batch.batch
            self.metrics.forward_seconds += perf_counter() - start
        return logits, critic

    def __call__(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        return self._forward(batch, values=False)[0]

    def forward(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        logits, critic = self._forward(batch, values=True)
        assert critic is not None
        return logits, critic
