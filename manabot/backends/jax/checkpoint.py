"""Load and save the shared checkpoint container in the JAX policy.

JAX stores parameters directly under their canonical names
(`manabot.policy.checkpoint`), so `jax_parameters` and `canonical_from_jax`
only validate float32 C-contiguous storage without renaming or splitting.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

import jax
import numpy as np

from manabot.backends.jax import arrays, rl
from manabot.backends.jax.arrays import (
    flat_numpy,
    gpu_available,
    jax_device,
    precision_dtype,
)
from manabot.backends.jax.policy import JAXActorCritic
from manabot.belief.encoding import BeliefCheckpointBinding, BeliefEncodingSchema
from manabot.env.observation import ObservationSpace
from manabot.model.architecture import architecture_receipt
from manabot.model.world import validate_policy_input
from manabot.policy.checkpoint import (
    ParameterArrays,
    PolicyCheckpoint,
    read_container,
    read_metadata,
    restore_value_semantic,
    save_policy_checkpoint,
)
from manabot.policy.protocol import Precision

if TYPE_CHECKING:
    from manabot.backends.jax.learner import Learner
    from manabot.backends.jax.runtime import Runtime
    import managym


def jax_parameters(canonical: ParameterArrays) -> dict[str, np.ndarray]:
    """Canonical arrays in JAX's canonical parameter layout."""
    return {
        name: np.asarray(value, dtype=np.float32, order="C")
        for name, value in canonical.items()
    }


def canonical_from_jax(jax_named: ParameterArrays) -> dict[str, np.ndarray]:
    """Inverse of `jax_parameters`: identity with float32 C-contiguous arrays."""
    return jax_parameters(jax_named)


def assemble(
    checkpoint: PolicyCheckpoint,
    *,
    device: str | jax.Device = "cpu",
    precision: Precision | None = None,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> JAXActorCritic:
    """A JAX policy holding the checkpoint's weights; names and shapes must match."""
    parameters = jax_parameters(checkpoint.parameters)
    target = jax_device(device)
    policy = JAXActorCritic(
        checkpoint.dimensions(),
        checkpoint.tables(),
        checkpoint.model,
        checkpoint.space,
        device=target,
        precision=precision,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )
    unmapped = sorted(set(parameters) ^ set(policy.params))
    if unmapped:
        raise KeyError(f"canonical and JAX parameters differ: {unmapped}")
    for key, value in parameters.items():
        expected_shape = tuple(policy.params[key].shape)
        if expected_shape != value.shape:
            raise ValueError(
                f"{key}: canonical {value.shape}, JAX {expected_shape}"
            )
    policy.params = {
        key: jax.device_put(value, target) for key, value in parameters.items()
    }
    return policy


def policy_arrays(agent: JAXActorCritic) -> dict[str, np.ndarray]:
    if agent._in_forward_precision:
        raise ValueError("close the forward precision scope before saving")
    return flat_numpy(agent.params)


def policy_buffers(agent: JAXActorCritic) -> dict[str, np.ndarray]:
    return agent.buffers()


def save_checkpoint(
    agent: JAXActorCritic,
    obs_space: ObservationSpace,
    path: str | Path,
    *,
    player_configs: "Sequence[managym.PlayerConfig] | None",
    extra: dict[str, Any] | None = None,
    belief_schema: BeliefEncodingSchema | None = None,
) -> None:
    """Save a JAX policy into the shared portable safetensors container."""
    parameters = policy_arrays(agent)
    receipt = architecture_receipt(
        agent.config,
        obs_space,
        {name: (int(value.size), True) for name, value in parameters.items()},
    )
    save_policy_checkpoint(
        agent,
        obs_space,
        path,
        parameters=parameters,
        buffers=policy_buffers(agent),
        readings=agent.readings,
        architecture=receipt,
        player_configs=player_configs,
        extra=extra,
        belief_schema=belief_schema,
    )


class JAXBackend:
    """`manabot.policy.protocol.Backend` for JAX."""

    name: Literal["jax"] = "jax"

    arrays = arrays
    rl = rl

    @staticmethod
    def gpu_available() -> bool:
        return gpu_available()

    @staticmethod
    def clear_allocator_cache() -> None:
        jax.clear_caches()

    @staticmethod
    def configure_cpu_inference() -> None:
        # JAX policies default to CPU unless explicitly moved via `.to("cuda")`.
        return None

    @property
    def learner(self) -> ModuleType:
        return importlib.import_module("manabot.backends.jax.learner")

    @property
    def runtime(self) -> "Runtime":
        from manabot.backends.jax.runtime import Runtime

        return Runtime(self.precision)

    @property
    def state(self) -> ModuleType:
        return importlib.import_module("manabot.backends.jax.state")

    save_policy = staticmethod(save_checkpoint)

    @property
    def collection(self) -> ModuleType:
        return importlib.import_module("manabot.backends.jax.collection")

    @staticmethod
    @contextmanager
    def seeded_inference(seed: int, *, cpu_only: bool = False) -> Iterator[None]:
        from manabot.backends.jax.runtime import preserve_rng, seed_global

        with preserve_rng("cpu" if cpu_only else None):
            seed_global(seed)
            yield

    @property
    def rollout(self) -> ModuleType:
        return importlib.import_module("manabot.backends.jax.rollout")

    def __init__(self, precision: Precision | None = None) -> None:
        if precision is not None:
            precision_dtype(precision)
        self.precision = precision

    def load_policy(
        self,
        path: str | Path | PolicyCheckpoint,
        *,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
    ) -> tuple[JAXActorCritic, ObservationSpace]:
        checkpoint = (
            path if isinstance(path, PolicyCheckpoint) else read_container(str(path))
        )
        policy = assemble(
            checkpoint,
            precision=self.precision,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
        )
        world_binding = json.loads(checkpoint.metadata["world_binding"])
        validate_policy_input(policy, world_binding)
        policy.world_binding = world_binding
        if policy.belief_count_buckets:
            policy.belief_binding = BeliefCheckpointBinding.from_checkpoint(
                checkpoint.record()
            )
        training = json.loads(checkpoint.metadata.get("bc", "{}"))
        restore_value_semantic(policy, training.get("value_semantic"))
        return policy, checkpoint.space

    read_policy = staticmethod(read_container)

    metadata = staticmethod(read_metadata)

    @staticmethod
    def seed(seed: int, *, deterministic: bool | None = None) -> None:
        from manabot.backends.jax.runtime import seed_global

        seed_global(seed)

    def load(
        self,
        checkpoint: PolicyCheckpoint,
        *,
        device: str | None = None,
        precision: Precision | None = None,
        bucketed_shapes: bool = False,
        minibatch_rows: int = 1,
        execution_rows: int | None = None,
        bootstrap_rows: int | None = None,
    ) -> tuple[JAXActorCritic, "Learner"]:
        target_device = (
            ("cuda" if gpu_available() else "cpu") if device is None else device
        )
        policy = assemble(
            checkpoint,
            device=target_device,
            precision=self.precision if precision is None else precision,
            bucketed_shapes=bucketed_shapes,
        )
        return policy, self.learner.Learner(
            policy,
            target_device,
            minibatch_rows=minibatch_rows,
            execution_rows=execution_rows,
            bootstrap_rows=bootstrap_rows,
        )

    parameter_layout = staticmethod(jax_parameters)
    gradient_layout = staticmethod(jax_parameters)


BACKEND = JAXBackend()
