"""Portable safetensors contract for the object encoder and conditional hand head."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from manabot.belief.deck_belief import FormatCards
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.files import atomic_output
from manabot.infra.identity import StrictModel
from manabot.model.interface import saved_readings, world_fields
from manabot.model.world import checkpoint_source
from manabot.policy.checkpoint import (
    PolicyCheckpoint,
    admit_checkpoint,
    checkpoint_metadata,
    read_safetensor_metadata,
    read_safetensors,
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


class HandPredictorMetadata(StrictModel):
    format_identity: str
    keys: tuple[str, ...]


@dataclass(frozen=True)
class HandCheckpoint:
    encoder: PolicyCheckpoint
    head: dict[str, np.ndarray]


def parse_hand_predictor_metadata(metadata: Mapping[str, str]) -> HandPredictorMetadata:
    if metadata.get("format") != FORMAT or "hand_predictor" not in metadata:
        raise ValueError(f"expected a {FORMAT} checkpoint")
    return HandPredictorMetadata.model_validate_json(metadata["hand_predictor"])


def read_hand_predictor_metadata(path: Path) -> HandPredictorMetadata:
    return parse_hand_predictor_metadata(read_safetensor_metadata(path))


def write_hand_checkpoint(
    path: Path,
    cards: FormatCards,
    model: ModelConfig,
    space: ObservationSpace,
    readings: Readings,
    parameters: Mapping[str, np.ndarray],
    buffers: Mapping[str, np.ndarray],
    head: Mapping[str, np.ndarray],
) -> HandPredictorMetadata:
    metadata = HandPredictorMetadata(
        format_identity=cards.format_identity, keys=cards.keys
    )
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
    header.update(format=FORMAT, hand_predictor=metadata.model_dump_json())
    tensors = {
        **{
            name: value
            for name, value in parameters.items()
            if name.partition(".")[0] not in EXCLUDED_MODULES
        },
        **{f"buffer/{name}": value for name, value in buffers.items()},
        **{f"hand.{name}": value for name, value in head.items()},
    }
    with atomic_output(path) as output:
        output.writelines(safetensor_parts(tensors, header))
    return metadata


def read_hand_checkpoint(path: Path, cards: FormatCards) -> HandCheckpoint:
    arrays, header = read_safetensors(path)
    metadata = parse_hand_predictor_metadata(header)
    if metadata.format_identity != cards.format_identity or metadata.keys != cards.keys:
        raise ValueError("hand predictor checkpoint is bound to a different format")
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
    hypers = record["hypers"]
    space = ObservationSpace(
        ObservationConfig.from_checkpoint(hypers["observation_hypers"])
    )
    model = ModelConfig.from_checkpoint(hypers["agent_hypers"])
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
    return HandCheckpoint(encoder, head)
