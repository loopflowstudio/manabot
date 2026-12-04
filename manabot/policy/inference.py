"""Device layouts and host inputs for fixed-weight policy inference."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import ClassVar, Literal, Protocol

import numpy as np

from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.admission import Spec, native_rows
from manabot.policy.prepare import AttentionLayout, FactLayout, Prepared, prepare
from manabot.policy.protocol import BackendName
from manabot.policy.spans import PolicyObservation
from manabot.scene.rows import SceneRows
from manabot.sim.registration import EvalPrecision

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
type PolicyRows = PolicyObservation | SceneRows
type CheckpointProjection = Callable[[PolicyRows], Prepared[np.ndarray]]
type HostForward = Callable[
    [Prepared[np.ndarray], bool], tuple[np.ndarray, np.ndarray | None]
]


@dataclass(frozen=True)
class InferenceLayout:
    """The host row extents and device routes used by a v11 forward."""

    bucketed_shapes: bool
    attention: AttentionLayout
    facts: FactLayout
    PADDED: ClassVar["InferenceLayout"]

    @classmethod
    def fastest(
        cls, device: EvalTarget, attention_on: bool, *, rows: int
    ) -> "InferenceLayout":
        """The measured fastest layout for `rows` expected rows per forward.

        `device` names the MLX backend as "mlx" and a Torch device otherwise.
        CUDA buckets batches and attends live tokens through the jagged kernel
        at every size (MTG-677 search, MTG-693 L4 evaluation). Elsewhere,
        batched forwards (collection, learning, search, vector evaluation) pad
        to bucketed extents, as self-play has collected since before this
        table, while one-row interactive play prepares faster unbucketed.
        """
        bucketed = device == "cuda" or rows > 1
        attention, facts = device_layout(
            "mlx" if device == "mlx" else "torch",
            device,
            attention_on=attention_on,
            bucketed=bucketed,
            live_tokens=device == "cuda",
        )
        return cls(bucketed, attention, facts)


InferenceLayout.PADDED = InferenceLayout(False, "padded", "padded")


@dataclass(frozen=True)
class InferenceExecution:
    backend: BackendName
    device: EvalTarget
    precision: EvalPrecision
    layout: InferenceLayout | None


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
    layout: InferenceLayout = InferenceLayout.PADDED,
) -> CheckpointProjection:
    """Bind the host layout once. The placed checkpoint already owns its catalog."""
    binding = spec.binding
    model = spec.model

    def project(batch: PolicyRows) -> Prepared[np.ndarray]:
        if isinstance(batch, SceneRows):
            raise TypeError("v11 checkpoint requires v11 rows")
        return prepare(
            native_rows(batch, spec, bucketed=layout.bucketed_shapes),
            spec.packed_input,
            binding=binding,
            attention=layout.attention,
            facts=layout.facts,
            include_programs=False,
            value_token=model.value_aggregation == "value_token",
            memory_summaries=model.decision_memory_summaries
            if model.decision_memory != "none"
            else 0,
            memory_fold=model.decision_memory == "gru",
        )

    return project


class Evaluator(Protocol):
    """A fixed policy that projects its own rows and serves host predictions."""

    @property
    def execution(self) -> InferenceExecution: ...

    @property
    def supports_search(self) -> bool: ...

    def prepare(self, batch: PolicyRows) -> Prepared[np.ndarray]: ...

    def __call__(self, batch: Prepared[np.ndarray]) -> np.ndarray: ...

    def forward(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]: ...


class CriticPolicy(Protocol):
    @property
    def value_semantic(self) -> str | None: ...


@dataclass(frozen=True)
class PolicyEvaluator[P: CriticPolicy]:
    """A resident checkpoint, its input layout and its synchronous host forward."""

    policy: P
    execution: InferenceExecution
    project: CheckpointProjection
    run: HostForward
    profiler: Profiler
    metrics: ForwardMetrics | None
    supports_search: bool

    def prepare(self, batch: PolicyRows) -> Prepared[np.ndarray]:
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
        if not np.isfinite(critic).all():
            raise ValueError("Policy returned a nonfinite value estimate.")
        if self.policy.value_semantic == "signed_outcome":
            # Regression can overshoot the signed outcome targets.
            critic = critic.clip(-1, 1)
        return logits, critic
