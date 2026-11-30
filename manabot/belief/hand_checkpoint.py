"""Portable safetensors contract for the object encoder and conditional hand head."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.files import atomic_output
from manabot.model.interface import saved_readings, world_fields
from manabot.model.world import checkpoint_source
from manabot.policy.checkpoint import (
    PolicyCheckpoint,
    admit_checkpoint,
    checkpoint_metadata,
    decode_safetensors,
    read_safetensor_metadata,
    safetensor_parts,
)
from manabot.policy.readings import Readings

FORMAT = "opponent-hand-predictor/v1"
# These modules read actions or produce the policy and value. The encoder
# still admits the policy's observation schema, including decision memory.
EXCLUDED_MODULES = frozenset(
    {
        "action_embedding",
        "action_layer",
        "focus_film",
        "policy_film",
        "policy_head",
        "value_head",
        "value_readout",
        "value_token",
    }
)


@dataclass(frozen=True)
class HandPredictorMetadata:
    model: ModelConfig
    observation: ObservationConfig


@dataclass(frozen=True)
class HandCheckpoint:
    identity: str
    encoder: PolicyCheckpoint
    head: dict[str, np.ndarray]


def parse_hand_predictor_metadata(metadata: Mapping[str, str]) -> HandPredictorMetadata:
    if metadata.get("format") != FORMAT or "hand_predictor" in metadata:
        raise ValueError(f"expected a format-free {FORMAT} checkpoint")
    hypers = json.loads(metadata["hypers"])
    return HandPredictorMetadata(
        ModelConfig.from_checkpoint(hypers["agent_hypers"]),
        ObservationConfig.from_checkpoint(hypers["observation_hypers"]),
    )


def read_hand_predictor_metadata(path: Path) -> HandPredictorMetadata:
    return parse_hand_predictor_metadata(read_safetensor_metadata(path))


def hand_encoder_exclusions(model: ModelConfig) -> frozenset[str]:
    if model.definition_names or model.decision_memory != "none":
        return EXCLUDED_MODULES
    return EXCLUDED_MODULES | {"name_candidates"}


def write_hand_checkpoint(
    path: Path,
    model: ModelConfig,
    space: ObservationSpace,
    readings: Readings,
    parameters: Mapping[str, np.ndarray],
    buffers: Mapping[str, np.ndarray],
    head: Mapping[str, np.ndarray],
) -> None:
    excluded = hand_encoder_exclusions(model)
    header = checkpoint_metadata(
        {
            **world_fields(space, readings),
            "source": checkpoint_source(),
            "hypers": {
                "agent_hypers": model.checkpoint_payload(),
                "observation_hypers": space.config.model_dump(),
            },
        }
    )
    header["format"] = FORMAT
    tensors = {
        **{
            name: value
            for name, value in parameters.items()
            if name.partition(".")[0] not in excluded
        },
        **{
            f"buffer/{name}": value
            for name, value in buffers.items()
            if name.partition(".")[0] not in excluded
        },
        **{f"hand.{name}": value for name, value in head.items()},
    }
    with atomic_output(path) as output:
        output.writelines(safetensor_parts(tensors, header))


def read_hand_checkpoint(path: Path) -> HandCheckpoint:
    raw = path.read_bytes()
    arrays, header = decode_safetensors(raw)
    metadata = parse_hand_predictor_metadata(header)
    record = {
        name: json.loads(header[name])
        for name in (
            "hypers",
            "world_binding",
            "input_readings",
            "input_columns",
            "source",
            "writer_catalog",
        )
    }
    space = ObservationSpace(metadata.observation)
    model = metadata.model
    excluded = hand_encoder_exclusions(model)
    if any(
        name.removeprefix("buffer/").partition(".")[0] in excluded for name in arrays
    ):
        raise ValueError("hand predictor checkpoint contains unused encoder tensors")
    params = {
        key: value
        for key, value in arrays.items()
        if not key.startswith(("buffer/", "hand."))
    }
    head = {
        key.removeprefix("hand."): value
        for key, value in arrays.items()
        if key.startswith("hand.")
    }
    if any(value.dtype != np.float32 for value in (*params.values(), *head.values())):
        raise ValueError("hand predictor checkpoint parameters must be float32")
    buffers = {
        key.removeprefix("buffer/"): value
        for key, value in arrays.items()
        if key.startswith("buffer/")
    }
    encoder = admit_checkpoint(
        PolicyCheckpoint(
            model=model,
            space=space,
            parameters=params,
            buffers=buffers,
            metadata={key: header[key] for key in record},
            readings=saved_readings(record, space),
        )
    )
    return HandCheckpoint(sha256(raw).hexdigest(), encoder, head)
