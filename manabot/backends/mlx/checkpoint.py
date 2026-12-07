"""Load portable policy weights into the MLX forward.

Packed attention projections split into query, key and value leaves. GRUs
retain their reset, update and new gate order and rename the weight leaves.
Sequential module indices gain an MLX `layers` component.
"""

import json
from pathlib import Path
import re
from typing import Literal, overload

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from manabot.backends.mlx.arrays import precision_dtype
from manabot.backends.mlx.policy import MLXActorCritic
from manabot.backends.mlx.scene_policy import MLXScenePolicy
from manabot.env.observation import ObservationSpace
from manabot.model.world import validate_policy_input
from manabot.policy.checkpoint import (
    GRUS,
    NotAContainer,
    ParameterArrays,
    PolicyCheckpoint,
    read_container,
    read_metadata,
    restore_value_semantic,
)
from manabot.policy.protocol import Precision
from manabot.scene.checkpoint import (
    SceneCheckpoint,
    SceneVocabulary,
    read_scene_checkpoint,
    rebind_embeddings,
    scene_family,
)
from manabot.scene.rows import SceneSpace

_SEQUENCES = r"(^|\.)(projection|policy_head|value_head|mlp|detail_map|reference_map|member_map|record_output|score|value)"
_SEQUENTIAL = re.compile(_SEQUENCES + r"\.(\d+)\.")
_GRU = {
    "input_weight": "Wx",
    "hidden_weight": "Wh",
    "input_bias": "input_bias",
    "hidden_bias": "hidden_bias",
}
_SCENE_GRU = {
    "gru.weight_ih_l0": "gru.Wx",
    "gru.weight_hh_l0": "gru.Wh",
    "gru.bias_ih_l0": "gru.input_bias",
    "gru.bias_hh_l0": "gru.hidden_bias",
}
_QKV = ("query", "key", "value")


def mlx_names(canonical: str) -> tuple[str, ...]:
    """Native leaves of a canonical parameter, in packed tensor order."""
    prefix, _, leaf = canonical.rpartition(".")
    if prefix in GRUS:
        if leaf not in _GRU:
            raise KeyError(f"unmapped GRU tensor {canonical}")
        return (f"{prefix}.{_GRU[leaf]}",)
    name = _SEQUENTIAL.sub(r"\1\2.layers.\3.", canonical)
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
            if leaf in out:
                raise KeyError(f"two tensors map to {leaf}")
            # Keep rank-zero memory gates scalar when making contiguous arrays.
            out[leaf] = np.asarray(value, dtype=np.float32, order="C")
    return out


def _install(policy: nn.Module, parameters: ParameterArrays) -> None:
    """Verify the checkpoint's parameter names and shapes before installing weights."""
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


def assemble(
    checkpoint: PolicyCheckpoint, *, precision: Precision | None = None
) -> MLXActorCritic:
    policy = MLXActorCritic(
        checkpoint.dimensions(),
        checkpoint.tables(),
        checkpoint.model,
        checkpoint.space,
        precision=precision,
    )
    _install(policy, mlx_parameters(checkpoint.parameters))
    return policy


def scene_mlx_parameters(
    checkpoint: SceneCheckpoint, current: SceneVocabulary
) -> dict[str, np.ndarray]:
    parameters = {}
    for name, tensor in checkpoint.parameters.items():
        leaf = _SCENE_GRU.get(name, _SEQUENTIAL.sub(r"\1\2.layers.\3.", name))
        if leaf in parameters:
            raise KeyError(f"two tensors map to {leaf}")
        parameters[leaf] = tensor
    if "words.weight" in parameters:
        parameters["words.weight"] = rebind_embeddings(
            checkpoint.vocabulary.words, current.words, parameters["words.weight"]
        )
    return parameters


def assemble_scene(
    checkpoint: SceneCheckpoint, *, precision: Precision | None = None
) -> MLXScenePolicy:
    policy = MLXScenePolicy(checkpoint.model, checkpoint.space, precision=precision)
    current = SceneVocabulary.from_vocabulary(policy.vocabulary)
    _install(policy, scene_mlx_parameters(checkpoint, current))
    policy.world_binding = checkpoint.world_binding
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

    @overload
    def load_policy(
        self, path: PolicyCheckpoint
    ) -> tuple[MLXActorCritic, ObservationSpace]: ...

    @overload
    def load_policy(
        self, path: SceneCheckpoint
    ) -> tuple[MLXScenePolicy, SceneSpace]: ...

    @overload
    def load_policy(
        self, path: str | Path
    ) -> (
        tuple[MLXActorCritic, ObservationSpace] | tuple[MLXScenePolicy, SceneSpace]
    ): ...

    def load_policy(
        self, path: str | Path | PolicyCheckpoint | SceneCheckpoint
    ) -> tuple[MLXActorCritic, ObservationSpace] | tuple[MLXScenePolicy, SceneSpace]:
        if isinstance(path, (str, Path)):
            target = Path(path)
            try:
                record = read_metadata(target)
            except NotAContainer:
                pass  # The v11 reader gives the portable checkpoint conversion remedy.
            else:
                if scene_family(record):
                    path = read_scene_checkpoint(target, record)
        if isinstance(path, SceneCheckpoint):
            scene_policy = assemble_scene(path, precision=self.precision)
            scene_policy.prepare_inference()
            return scene_policy, path.space
        checkpoint = (
            path if isinstance(path, PolicyCheckpoint) else read_container(path)
        )
        policy = assemble(checkpoint, precision=self.precision)
        validate_policy_input(policy, json.loads(checkpoint.metadata["world_binding"]))
        training = json.loads(checkpoint.metadata.get("bc", "{}"))
        restore_value_semantic(policy, training.get("value_semantic"))
        policy.prepare_inference()
        return policy, checkpoint.space
