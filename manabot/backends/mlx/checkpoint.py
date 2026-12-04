"""Load portable policy weights into the MLX forward.

Packed attention projections split into query, key and value leaves. GRUs
retain their reset, update and new gate order and rename the weight leaves.
Sequential module indices gain an MLX `layers` component.
"""

import json
from pathlib import Path
import re
from typing import Literal

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from manabot.backends.mlx.arrays import precision_dtype
from manabot.backends.mlx.policy import MLXActorCritic
from manabot.env.observation import ObservationSpace
from manabot.model.world import validate_policy_input
from manabot.policy.checkpoint import (
    GRUS,
    ParameterArrays,
    PolicyCheckpoint,
    read_container,
    restore_value_semantic,
)
from manabot.policy.protocol import Precision

_SEQUENCES = r"(^|\.)(projection|policy_head|value_head|mlp|detail_map|reference_map|member_map|record_output)"
_SEQUENTIAL = re.compile(_SEQUENCES + r"\.(\d+)\.")
_GRU = {
    "input_weight": "Wx",
    "hidden_weight": "Wh",
    "input_bias": "input_bias",
    "hidden_bias": "hidden_bias",
}
_QKV = ("query", "key", "value")


def gru_name(name: str, leaves: dict[str, str]) -> str:
    """Both frameworks keep the GRU prefix and rename its four leaves."""
    for prefix in GRUS:
        if name.startswith(prefix + "."):
            leaf = name[len(prefix) + 1 :]
            if leaf not in leaves:
                raise KeyError(f"unmapped GRU tensor {name}")
            return f"{prefix}.{leaves[leaf]}"
    return name


def put_parameter(out: dict[str, np.ndarray], name: str, value: np.ndarray) -> None:
    if name in out:
        raise KeyError(f"two tensors map to {name}")
    # Preserve rank-zero memory gates when requiring contiguous storage.
    out[name] = np.asarray(value, dtype=np.float32, order="C")


def mlx_names(canonical: str) -> tuple[str, ...]:
    """Native leaves of a canonical parameter, in packed tensor order."""
    name = _SEQUENTIAL.sub(r"\1\2.layers.\3.", gru_name(canonical, _GRU))
    if name.endswith(
        (
            ".mha.qkv_weight",
            ".mha.qkv_bias",
            ".self_attn.qkv_weight",
            ".self_attn.qkv_bias",
        )
    ):
        stem, leaf = name.rsplit(".", 1)
        return tuple(f"{stem}.{part}_proj.{leaf.removeprefix('qkv_')}" for part in _QKV)
    return (name,)


def mlx_parameters(canonical: ParameterArrays) -> dict[str, np.ndarray]:
    """Canonical arrays in MLX names; renamed and split to match the forward."""
    out: dict[str, np.ndarray] = {}
    for name, tensor in canonical.items():
        names = mlx_names(name)
        parts = (tensor,) if len(names) == 1 else np.split(tensor, len(names))
        for leaf, value in zip(names, parts, strict=True):
            put_parameter(out, leaf, value)
    return out


def assemble(
    checkpoint: PolicyCheckpoint, *, precision: Precision | None = None
) -> MLXActorCritic:
    """Verify the checkpoint's parameter names and shapes before installing weights."""
    parameters = mlx_parameters(checkpoint.parameters)
    policy = MLXActorCritic(
        checkpoint.dimensions(),
        checkpoint.tables(),
        checkpoint.model,
        checkpoint.space,
        precision=precision,
    )
    expected = dict(tree_flatten(policy.parameters()))
    unmapped = sorted(set(parameters) ^ set(expected))
    if unmapped:
        raise KeyError(f"canonical and MLX parameters differ: {unmapped}")
    for key, value in parameters.items():
        if tuple(expected[key].shape) != value.shape:
            raise ValueError(
                f"{key}: canonical {value.shape}, MLX {expected[key].shape}"
            )
    policy.update(
        tree_unflatten([(key, mx.array(value)) for key, value in parameters.items()])
    )
    return policy


class MLXBackend:
    """Load fixed-weight MLX policies at the requested or width-derived precision."""

    name: Literal["mlx"] = "mlx"

    def __init__(self, precision: Precision | None = None) -> None:
        if precision is not None:
            precision_dtype(precision)
        self.precision = precision

    @staticmethod
    def gpu_available() -> bool:
        """Whether MLX can run inference on Metal."""
        return mx.metal.is_available()

    @staticmethod
    def clear_allocator_cache() -> None:
        mx.clear_cache()

    def load_policy(
        self, path: str | Path | PolicyCheckpoint
    ) -> tuple[MLXActorCritic, ObservationSpace]:
        checkpoint = (
            path if isinstance(path, PolicyCheckpoint) else read_container(path)
        )
        policy = assemble(checkpoint, precision=self.precision)
        validate_policy_input(policy, json.loads(checkpoint.metadata["world_binding"]))
        training = json.loads(checkpoint.metadata.get("bc", "{}"))
        restore_value_semantic(policy, training.get("value_semantic"))
        return policy, checkpoint.space
