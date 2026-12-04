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
type HostForward = Callable[
    [Prepared[np.ndarray], bool], tuple[np.ndarray, np.ndarray | None]
]


class InferenceProfile(StrEnum):
    ARENA = "arena"
    INTERACTIVE = "interactive"
    BUCKETED = "bucketed"
    LIVE_TOKENS = "live_tokens"
    COMPACT = "compact"

    @classmethod
    def from_shapes(cls, *, bucketed: bool, live_tokens: bool) -> "InferenceProfile":
        if live_tokens:
            return cls.COMPACT if bucketed else cls.LIVE_TOKENS
        return cls.BUCKETED if bucketed else cls.INTERACTIVE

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
    attention, facts = inference_layout(profile, backend, device, attention_on)
    return InferenceExecution(
        profile, backend, device, precision, profile.bucketed, attention, facts
    )


def inference_layout(
    profile: InferenceProfile, backend: BackendName, device: str, attention_on: bool
) -> tuple[AttentionLayout, FactLayout]:
    """Resolve the attention and fact layouts used to prepare inference rows."""
    if profile == InferenceProfile.ARENA:
        return "padded", "padded"
    if backend == "mlx":
        attention: AttentionLayout = (
            "live_tokens" if profile.live_tokens and attention_on else "used_columns"
        )
        return attention, "padded" if profile.bucketed else "used_columns"

    attention = "padded"
    if attention_on:
        if profile.live_tokens:
            attention = "live_tokens"
        elif device == "cpu":
            attention = "used_columns"
        elif device == "mps":
            attention = "bucketed_columns"
    if device == "mps":
        return attention, "bucketed_live_rows"
    if device == "cpu" and not profile.bucketed:
        return attention, "used_columns"
    return attention, "padded"


def prepare_arena(batch: PolicyObservation, spec: Spec) -> Prepared[np.ndarray]:
    """Project the arena reference using its admitted per-policy capacities."""
    model = spec.model
    return prepare(
        native_rows(batch, spec, bucketed=False),
        spec.packed_input,
        include_programs=False,
        binding=spec.binding,
        memory_summaries=model.decision_memory_summaries
        if model.decision_memory != "none"
        else 0,
        memory_fold=model.decision_memory == "gru",
    )


@dataclass(frozen=True)
class PolicyEvaluator:
    """A resident checkpoint, its input layout and its synchronous host forward."""

    policy: BackendPolicy
    execution: InferenceExecution
    run: HostForward
    profiler: Profiler
    metrics: ForwardMetrics | None

    def prepare(
        self, batch: PolicyObservation, spec: Spec | None = None
    ) -> Prepared[np.ndarray]:
        with self.profiler.track("prepare"):
            if self.execution.profile == InferenceProfile.ARENA:
                assert spec is not None, "arena preparation requires admitted inputs"
                return prepare_arena(batch, spec)
            return self.policy.prepare(batch, inference=True)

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
