"""Bind Scene checkpoint metadata to the installed viewer row contract."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from manabot.env.decision_settings import DecisionSettings
from manabot.infra.identity import canonical_sha256
from manabot.model.world import written_at
from manabot.policy.checkpoint import (
    NotAContainer,
    ParameterArrays,
    UnsupportedPolicy,
    read_metadata,
    read_safetensors,
)
from manabot.scene.config import SceneConfig
from manabot.scene.input import SceneColumns, Vocabulary, Word, scene_columns
from manabot.scene.rows import SceneSpace

PROGRAM_TRANSFORMER_ARCHITECTURE = "rope_qk_norm"
# The settings used by checkpoints before these fields were recorded.
_HISTORICAL_SETTINGS = {
    "program_depth": 2,
    "mlp_mult": None,
    "backbone": "layernorm_relu",
}


class SceneVocabulary(BaseModel):
    """Learned row keys and the ordered columns of each visible node kind."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    words: tuple[Word, ...]
    columns: SceneColumns

    @classmethod
    def from_vocabulary(cls, vocabulary: Vocabulary) -> "SceneVocabulary":
        words = vocabulary.catalog.words
        return cls(
            words=tuple(sorted(words, key=words.__getitem__)),
            columns=scene_columns(vocabulary.card_frames),
        )


def scene_architecture(model: SceneConfig) -> dict[str, object]:
    """Record the Scene computation as well as its configurable dimensions."""
    architecture: dict[str, object] = {
        **asdict(model),
        "edge_messages": "committed_and_offered",
        "node_attention": "log_count",
        "edge_labels": "separate",
        "card_content": "expanded_programs",
        "node_projection": "normalized_streams",
        "actor": "silu" if model.uses_swiglu else "relu",
        "critic": "count_weighted_silu" if model.uses_swiglu else "count_weighted_relu",
    }
    if model.encoder == "transformer":
        architecture["program_encoder"] = PROGRAM_TRANSFORMER_ARCHITECTURE
    return architecture


def training_input(model: SceneConfig, vocabulary: Vocabulary) -> str:
    """Bind the architecture, lookup indices and printed text used in training."""
    architecture = scene_architecture(model)
    # Preserve saved input hashes when the effective computation has not changed.
    for key, historical in _HISTORICAL_SETTINGS.items():
        if architecture[key] == historical:
            del architecture[key]
    if model.mlp_mult == model.heads:
        del architecture["mlp_mult"]
    return canonical_sha256(
        {
            "architecture": architecture,
            "vocabulary": SceneVocabulary.from_vocabulary(vocabulary).model_dump(),
            "printed": vocabulary.catalog.card_bank,
        }
    )


@dataclass(frozen=True)
class SceneCheckpoint:
    model: SceneConfig
    space: SceneSpace
    vocabulary: SceneVocabulary
    parameters: ParameterArrays
    world_binding: dict[str, Any]

    def bound_parameters(self, vocabulary: Vocabulary) -> dict[str, np.ndarray]:
        parameters = dict(self.parameters)
        parameters["words.weight"] = rebind_embeddings(
            self.vocabulary.words,
            SceneVocabulary.from_vocabulary(vocabulary).words,
            parameters["words.weight"],
        )
        return parameters


def scene_family(record: Mapping[str, Any]) -> bool:
    """Identify a named family before loading parameters."""
    if "policy_input" not in record:
        return False
    family = record["policy_input"]
    if family != "scene":
        raise UnsupportedPolicy(f"unknown checkpoint policy input {family!r}")
    if "policy_input_version" in record["hypers"]["observation_hypers"]:
        raise UnsupportedPolicy("checkpoint names both Scene and a v11 input version")
    return True


def scene_metadata(path: Path) -> dict[str, Any] | None:
    """Return the header for Scene, or None for v11 and non-container files."""
    try:
        record = read_metadata(path)
    except NotAContainer:
        return None
    return record if scene_family(record) else None


def read_scene_checkpoint(path: Path, record: Mapping[str, Any]) -> SceneCheckpoint:
    if not scene_family(record):
        raise UnsupportedPolicy("checkpoint does not name the Scene input")
    architecture = record["architecture"]
    if isinstance(architecture, Mapping) and "card_content" not in architecture:
        raise UnsupportedPolicy(
            f"Scene checkpoint predates the printed-program architecture; {written_at(record)}"
        )
    hypers = record["hypers"]
    # Omitted encoders in older hypers meant GRU, regardless of fresh defaults.
    model_hypers = {"encoder": "gru", **hypers["agent_hypers"]}
    if model_hypers.get("encoder") == "transformer" and (
        not isinstance(architecture, Mapping)
        or architecture.get("program_encoder") != PROGRAM_TRANSFORMER_ARCHITECTURE
    ):
        raise UnsupportedPolicy(
            f"unsupported Scene program Transformer ({written_at(record)})"
        )
    if record.keys() & {"belief_schema_identity", "belief_content_manifest_identity"}:
        raise UnsupportedPolicy("this Scene checkpoint requires belief input")
    vocabulary = SceneVocabulary.model_validate(record["writer_catalog"])
    # Earlier writers declared their layout through the column names alone.
    if (
        isinstance(architecture, Mapping)
        and "card_frames" not in architecture
        and "card_frames" not in model_hypers
    ):
        card_frames = vocabulary.columns == scene_columns(True)
        model_hypers = {**model_hypers, "card_frames": card_frames}
        architecture = {**architecture, "card_frames": card_frames}
    if isinstance(architecture, Mapping):
        architecture = dict(architecture)
        # compatibility: remove in 0.4.0 (scene-backbone)
        for key, historical in _HISTORICAL_SETTINGS.items():
            if (key in architecture) != (key in model_hypers):
                raise ValueError(f"Scene architecture receipt differs on {key}")
            if key not in architecture:
                architecture[key] = model_hypers[key] = historical
    model = TypeAdapter(SceneConfig).validate_python(model_hypers)
    if architecture != scene_architecture(model):
        raise ValueError(
            "Scene architecture receipt differs from its model configuration"
        )
    if vocabulary.columns != scene_columns(model.card_frames):
        raise UnsupportedPolicy(
            f"Scene checkpoint uses a different node layout; {written_at(record)}"
        )
    if len(set(vocabulary.words)) != len(vocabulary.words):
        raise ValueError("duplicate learned row key in Scene checkpoint")
    if record.get("bc", {}).get("value_semantic", "signed_outcome") != "signed_outcome":
        raise UnsupportedPolicy("Scene checkpoints require a signed-outcome critic")
    binding = record["world_binding"]
    if not isinstance(binding, dict) or ("setups" in binding) == (
        "world_digest" in binding
    ):
        raise ValueError("Scene checkpoint requires a world or an exact setup binding")
    parameters, _ = read_safetensors(path)
    for name, parameter in parameters.items():
        if parameter.dtype != np.float32:
            raise TypeError(
                f"parameter {name}: expected float32, got {parameter.dtype}"
            )
    settings = DecisionSettings.model_validate(hypers["observation_hypers"])
    return SceneCheckpoint(
        model, SceneSpace(settings, model.card_frames), vocabulary, parameters, binding
    )


def rebind_embeddings[K](
    saved: tuple[K, ...],
    current: tuple[K, ...],
    weights: np.ndarray,
) -> np.ndarray:
    """Copy matching learned rows and give new keys a zero embedding."""
    if weights.ndim != 2 or weights.shape[0] != len(saved):
        raise ValueError("Scene embedding rows differ from their key table")
    if saved == current:
        return weights
    rows = {key: row for row, key in enumerate(saved)}
    matches = [(row, rows[key]) for row, key in enumerate(current) if key in rows]
    weights_bound = np.zeros((len(current), weights.shape[1]), weights.dtype)
    if matches:
        destination, source = zip(*matches, strict=True)
        weights_bound[list(destination)] = weights[list(source)]
    return weights_bound
