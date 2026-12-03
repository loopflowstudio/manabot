"""Bind Scene checkpoint metadata to the installed viewer row contract."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter

from manabot.env.decision_settings import DecisionSettings
from manabot.infra.identity import canonical_sha256
from manabot.policy.checkpoint import (
    ParameterArrays,
    UnsupportedPolicy,
    read_safetensors,
)
from manabot.scene.config import SceneConfig
from manabot.scene.input import Vocabulary, Word, program_vocabulary
from manabot.scene.rows import SceneSpace


class SceneVocabulary(BaseModel):
    """Learned row keys and the ordered columns of each visible node kind."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    words: tuple[Word, ...]
    cards: tuple[str, ...]
    columns: tuple[
        tuple[Word, tuple[tuple[str, str, int | None, int | None], ...]], ...
    ]

    @classmethod
    def from_vocabulary(cls, vocabulary: Vocabulary) -> "SceneVocabulary":
        return cls(
            words=tuple(sorted(vocabulary.words, key=vocabulary.words.__getitem__)),
            cards=vocabulary.card_keys,
            columns=tuple(
                (
                    kind,
                    tuple(
                        (field.name, field.kind, field.scale, field.size)
                        for field in fields
                    ),
                )
                for kind, fields in vocabulary.column_kinds.items()
            ),
        )


def scene_architecture(model: SceneConfig) -> dict[str, object]:
    """Record the Scene computation as well as its configurable dimensions."""
    return {
        **asdict(model),
        "edge_messages": "committed_and_offered",
        "node_attention": "log_count",
        "edge_labels": "separate",
    }


def training_input(model: SceneConfig, vocabulary: Vocabulary) -> str:
    """Bind the architecture, lookup indices and printed text used in training."""
    return canonical_sha256(
        {
            "architecture": scene_architecture(model),
            "vocabulary": SceneVocabulary.from_vocabulary(vocabulary).model_dump(),
            "printed": vocabulary.printed,
            "cards": vocabulary.cards,
        }
    )


@dataclass(frozen=True)
class SceneCheckpoint:
    model: SceneConfig
    space: SceneSpace
    vocabulary: SceneVocabulary
    parameters: ParameterArrays
    world_binding: dict[str, Any]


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


def read_scene_checkpoint(path: Path, record: Mapping[str, Any]) -> SceneCheckpoint:
    if not scene_family(record):
        raise UnsupportedPolicy("checkpoint does not name the Scene input")
    hypers = record["hypers"]
    if record.keys() & {"belief_schema_identity", "belief_content_manifest_identity"}:
        raise UnsupportedPolicy("this Scene checkpoint requires belief input")
    model = TypeAdapter(SceneConfig).validate_python(hypers["agent_hypers"])
    architecture = record["architecture"]
    if isinstance(architecture, Mapping) and "node_attention" not in architecture:
        raise UnsupportedPolicy(
            "Scene checkpoint predates node multiplicity; use its writing revision"
        )
    if isinstance(architecture, Mapping) and "edge_labels" not in architecture:
        raise UnsupportedPolicy(
            "Scene checkpoint predates typed edge labels. Open it from its writing revision."
        )
    if architecture != scene_architecture(model):
        raise ValueError(
            "Scene architecture receipt differs from its model configuration"
        )
    vocabulary = SceneVocabulary.model_validate(record["writer_catalog"])
    if (
        vocabulary.columns
        != SceneVocabulary.from_vocabulary(program_vocabulary()).columns
    ):
        raise UnsupportedPolicy("Scene checkpoint uses a different node layout")
    if len(set(vocabulary.words)) != len(vocabulary.words) or len(
        set(vocabulary.cards)
    ) != len(vocabulary.cards):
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
    return SceneCheckpoint(model, SceneSpace(settings), vocabulary, parameters, binding)


def rebind_embeddings[K](
    saved: tuple[K, ...],
    current: tuple[K, ...],
    weights: np.ndarray,
    *,
    reserved: int = 0,
) -> np.ndarray:
    """Copy matching learned rows and give new keys a zero embedding."""
    if weights.ndim != 2 or weights.shape[0] != len(saved) + reserved:
        raise ValueError("Scene embedding rows differ from their key table")
    if saved == current:
        return weights
    rows = {key: row for row, key in enumerate(saved, reserved)}
    matches = [
        (row, rows[key]) for row, key in enumerate(current, reserved) if key in rows
    ]
    weights_bound = np.zeros((len(current) + reserved, weights.shape[1]), weights.dtype)
    weights_bound[:reserved] = weights[:reserved]
    if matches:
        destination, source = zip(*matches, strict=True)
        weights_bound[list(destination)] = weights[list(source)]
    return weights_bound
