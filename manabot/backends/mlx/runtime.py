"""MLX device setup and fresh policy construction."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import mlx.core as mx
from mlx.utils import tree_flatten

from manabot.backends.mlx.arrays import all_finite, mlx_device, training_precision
from manabot.backends.mlx.learner import Learner
from manabot.backends.mlx.policy import MLXActorCritic, ObjectEncoder
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.catalog import fresh_policy_tables
from manabot.policy.checkpoint import (
    Dimensions,
    memory_parameter,
    pretrained_memory_branch,
)
from manabot.policy.prepare import Layout
from manabot.policy.protocol import Precision as MLXPrecision
from manabot.policy.readings import fresh_readings
from manabot.training.learning import Precision


def configure(threads: int, precision: Precision, device: str) -> None:
    """Set the MLX device. MLX manages its own CPU thread pool."""
    training_precision(precision)
    mx.set_default_device(mlx_device(device))


@contextmanager
def scoped(threads: int, precision: Precision, device: str) -> Iterator[None]:
    previous_device = mx.default_device()
    try:
        configure(threads, precision, device)
        yield
    finally:
        mx.set_default_device(previous_device)


@contextmanager
def preserve_rng(device: str | None = None) -> Iterator[None]:
    # MLX exposes the current key as two uint32 words and seeds from a uint64.
    high, low = mx.random.state[0].tolist()
    try:
        yield
    finally:
        mx.random.seed((high << 32) | low)


def synchronize(device: str) -> None:
    mx.synchronize(mlx_device(device))


def memory_metrics(device: str) -> dict[str, int]:
    return (
        {"memory/active_mlx_bytes": mx.get_active_memory()}
        if device in {"mps", "gpu"}
        else {}
    )


def create_learner(
    agent: MLXActorCritic,
    device: str,
    *,
    minibatch_rows: int,
    precision: Precision,
    execution_rows: int | None,
    bootstrap_rows: int | None,
) -> Learner:
    if training_precision(precision) != agent.precision:
        raise ValueError(
            f"self-play precision {precision} differs from MLX policy precision {agent.precision}"
        )
    return Learner(
        agent,
        device,
        minibatch_rows=minibatch_rows,
        execution_rows=execution_rows,
        bootstrap_rows=bootstrap_rows,
    )


@dataclass
class Runtime:
    """Coherent policy precision and memory windows for one MLX backend."""

    precision: MLXPrecision | None
    _memory_at_reset: int = field(default=0, init=False)
    configure = staticmethod(configure)
    scoped = staticmethod(scoped)
    preserve_rng = staticmethod(preserve_rng)
    synchronize = staticmethod(synchronize)
    memory_metrics = staticmethod(memory_metrics)
    create_learner = staticmethod(create_learner)

    def vram_peak_bytes(self, device: str) -> int | None:
        if device in {"mps", "gpu"}:
            return max(mx.get_peak_memory(), self._memory_at_reset)
        return None

    def reset_peak_memory(self, device: str) -> None:
        if device in {"mps", "gpu"}:
            # MLX resets to zero even while buffers are still live. Those
            # buffers can be freed before the next allocation or reading.
            self._memory_at_reset = mx.get_active_memory()
            mx.reset_peak_memory()

    @staticmethod
    def admit_execution(device: str, *, live_tokens: bool) -> None:
        mlx_device(device)

    def create_policy(
        self,
        space: ObservationSpace,
        config: ModelConfig,
        *,
        pretrained: MLXActorCritic | None = None,
        precision: Precision | None = None,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
        object_encoder: bool = False,
    ) -> MLXActorCritic:
        requested = training_precision(precision) if precision is not None else None
        if (
            self.precision is not None
            and requested is not None
            and requested != self.precision
        ):
            raise ValueError(
                f"self-play precision {precision} differs from MLX policy precision {self.precision}"
            )
        effective = requested or self.precision
        same_model = False
        if pretrained is None:
            layout = Layout(fresh_readings(space))
            catalog = fresh_policy_tables(space, config)
            dims = Dimensions.from_layout(
                config,
                space,
                layout,
                token_rows=catalog.token_rows,
                name_rows=len(catalog.definitions),
            )
            tables = catalog.preparation_tables(layout)
        else:
            same_model = not pretrained_memory_branch(
                pretrained.config, config, space.config
            )
            weights = list(tree_flatten(pretrained.parameters()))
            if not all_finite(value for _, value in weights):
                raise ValueError("pretrained policy contains nonfinite tensors")
            if same_model:
                effective = effective or pretrained.precision
            # The published table binds the writer's reading widths and vocabulary.
            dims, tables = pretrained.dims, pretrained._static.tables
        policy_type = ObjectEncoder if object_encoder else MLXActorCritic
        # A full weight replacement needs no draws from the run's RNG.
        with preserve_rng() if same_model else nullcontext():
            policy = policy_type(
                dims,
                tables,
                config,
                space,
                precision=effective,
                bucketed_shapes=bucketed_shapes,
                live_tokens=live_tokens,
            )
        if pretrained is not None:
            if same_model:
                policy.value_semantic = pretrained.value_semantic
                policy.belief_binding = pretrained.belief_binding
                if hasattr(pretrained, "world_binding"):
                    policy.world_binding = pretrained.world_binding
            else:
                common = {
                    name: array.shape
                    for name, array in tree_flatten(policy.parameters())
                    if not memory_parameter(name)
                }
                if common != {name: array.shape for name, array in weights}:
                    raise ValueError(
                        "pretrained copy would leave non-memory parameters unused or uninitialized"
                    )
            policy.load_weights(
                [(name, mx.array(value)) for name, value in weights],
                strict=same_model,
            )
        mx.eval(policy.parameters())
        return policy
