"""JAX device setup, global RNG state, execution admission and policy construction."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import (
    all_finite,
    device_name,
    jax_device,
    training_precision,
)
from manabot.backends.jax.learner import Learner
from manabot.backends.jax.policy import JAXActorCritic
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.catalog import fresh_policy_tables
from manabot.policy.checkpoint import (
    Dimensions,
    memory_parameter,
    pretrained_memory_branch,
)
from manabot.policy.prepare import Layout
from manabot.policy.protocol import Precision as JAXPrecisionArg
from manabot.policy.readings import fresh_readings
from manabot.training.learning import Precision

# Backend-level PRNG key seeded via `backend.seed(...)` and preserved across scopes.
_GLOBAL_KEY: jax.Array = jax.random.key(0)


def get_global_key() -> jax.Array:
    return _GLOBAL_KEY


def set_global_key(key: jax.Array) -> None:
    global _GLOBAL_KEY
    _GLOBAL_KEY = key


def seed_global(seed: int) -> None:
    global _GLOBAL_KEY
    _GLOBAL_KEY = jax.random.key(seed)


def next_global_seed() -> int:
    global _GLOBAL_KEY
    _GLOBAL_KEY, sub = jax.random.split(_GLOBAL_KEY)
    data = np.asarray(jax.random.key_data(sub), dtype=np.uint32)
    return (int(data[0]) ^ (int(data[1]) << 32)) & 0x7FFF_FFFF_FFFF_FFFF


def configure(threads: int, precision: Precision, device: str) -> None:
    """Validate device and precision for JAX execution."""
    target = jax_device(device)
    training_precision(precision, device=target)


@contextmanager
def scoped(threads: int, precision: Precision, device: str) -> Iterator[None]:
    configure(threads, precision, device)
    yield


@contextmanager
def preserve_rng(device: str | None = None) -> Iterator[None]:
    saved = _GLOBAL_KEY
    try:
        yield
    finally:
        set_global_key(saved)


def synchronize(device: str) -> None:
    target = jax_device(device)
    jax.device_put(jnp.asarray(0, dtype=jnp.int32), target).block_until_ready()


def memory_metrics(device: str) -> dict[str, int]:
    target = jax_device(device)
    if device_name(target) != "cuda":
        return {}
    stats = target.memory_stats()
    if not stats:
        return {}
    out: dict[str, int] = {}
    if "peak_bytes_in_use" in stats:
        out["memory/peak_allocated_jax_bytes"] = int(stats["peak_bytes_in_use"])
    if "bytes_in_use" in stats:
        out["memory/allocated_jax_bytes"] = int(stats["bytes_in_use"])
    return out


def create_learner(
    agent: JAXActorCritic,
    device: str,
    *,
    minibatch_rows: int,
    precision: Precision,
    execution_rows: int | None,
    bootstrap_rows: int | None,
) -> Learner:
    target = jax_device(device)
    resolved = training_precision(precision, device=target)
    if resolved != agent.precision:
        raise ValueError(
            f"self-play precision {precision} differs from JAX policy precision {agent.precision}"
        )
    return Learner(
        agent,
        target,
        minibatch_rows=minibatch_rows,
        execution_rows=execution_rows,
        bootstrap_rows=bootstrap_rows,
    )


@dataclass(frozen=True)
class Runtime:
    """The same configured precision constructs fresh and restored JAX policies."""

    precision: JAXPrecisionArg | None
    configure = staticmethod(configure)
    scoped = staticmethod(scoped)
    preserve_rng = staticmethod(preserve_rng)
    synchronize = staticmethod(synchronize)
    memory_metrics = staticmethod(memory_metrics)
    create_learner = staticmethod(create_learner)

    @staticmethod
    def admit_execution(device: str, *, live_tokens: bool) -> None:
        jax_device(device)

    def create_policy(
        self,
        space: ObservationSpace,
        config: ModelConfig,
        *,
        pretrained: JAXActorCritic | None = None,
        precision: Precision | None = None,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
    ) -> JAXActorCritic:
        requested = (
            training_precision(precision) if precision is not None else None
        )
        if (
            self.precision is not None
            and requested is not None
            and requested != self.precision
        ):
            raise ValueError(
                f"self-play precision {precision} differs from JAX policy precision {self.precision}"
            )
        effective = requested or self.precision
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
            device: str | jax.Device = "cpu"
        else:
            branch = pretrained_memory_branch(pretrained.config, config, space.config)
            if not bool(all_finite(pretrained.params.values())):
                raise ValueError("pretrained policy contains nonfinite tensors")
            if not branch:
                if effective is not None:
                    pretrained.set_precision(effective)
                pretrained.live_tokens = live_tokens
                pretrained.bucketed_shapes = bucketed_shapes
                return pretrained
            dims, tables = pretrained.dims, pretrained._static.tables
            device = pretrained.device

        policy = JAXActorCritic(
            dims,
            tables,
            config,
            space,
            device=device,
            precision=effective,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
            seed=next_global_seed(),
        )
        if pretrained is not None:
            common = {
                name: value.shape
                for name, value in policy.params.items()
                if not memory_parameter(name)
            }
            source_shapes = {
                name: value.shape for name, value in pretrained.params.items()
            }
            if common != source_shapes:
                raise ValueError(
                    "pretrained copy would leave non-memory parameters unused or uninitialized"
                )
            for name, value in pretrained.params.items():
                policy.params[name] = jax.device_put(value, policy.device)
        return policy
