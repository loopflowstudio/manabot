"""The policy checkpoint container every framework backend reads.

A container is one [safetensors](https://huggingface.co/docs/safetensors) file:
float32 parameters under canonical, framework-neutral names, the integer
lookup buffers under `buffer/<name>`, and string metadata holding the
checkpoint's `hypers`, `world_binding`, `architecture` and `source` record as
JSON (`_METADATA_KEYS`) plus the PyTorch file it came from (`converted_from`).
`manabot.backends.convert` writes one from a PyTorch `.pt` checkpoint, which
stays readable as before; `read_container` validates the same world
binding as `manabot.backends.torch.checkpoint.load_checkpoint`, so a refusal names the
revision that wrote the original.

Canonical names are the PyTorch state-dict names with the framework's own
idioms renamed (`canonical_name`): a GRU holds `input_weight` [3H,I],
`hidden_weight` [3H,H], `input_bias` [3H] and `hidden_bias` [3H], gates reset,
update, new; attention keeps its packed in-projection as `qkv_weight` [3D,D]
and `qkv_bias` [3D], query then key then value. A backend maps these to its own
layout (`manabot.backends.<name>.checkpoint`).

This module reads and writes the file format with NumPy; it imports no array
framework.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
import logging
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from manabot.belief.encoding import BeliefEncodingSchema, belief_checkpoint_fields
from manabot.env.observation import FACT_KINDS, ObservationSpace
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import (
    ArchitectureReceipt,
    architecture_receipt,
    validate_architecture_receipt,
)
from manabot.model.interface import model_interface, saved_readings, world_fields
from manabot.model.world import checkpoint_source, validate_policy_input, written_at
from manabot.policy.binding import BindingReport, RowBinding, bind_catalog, bind_records
from manabot.policy.catalog import name_buffers
from manabot.policy.prepare import Layout, Tables
from manabot.policy.readings import Readings

if TYPE_CHECKING:
    from manabot.policy.protocol import BackendPolicy
    import managym

type ParameterArrays = Mapping[str, np.ndarray]

# GRUs of the policy (PyTorch `nn.GRU` modules) by parameter prefix.
GRUS = (
    "semantic_cards.encoder",
    "facts.program_sequence",
    "shared_effects.reducer.gru",
    "decision_memory.gru",
)
_GRU_LEAVES = {
    "weight_ih_l0": "input_weight",
    "weight_hh_l0": "hidden_weight",
    "bias_ih_l0": "input_bias",
    "bias_hh_l0": "hidden_bias",
}
_ATTENTION_LEAVES = {
    ".mha.in_proj_weight": ".mha.qkv_weight",
    ".mha.in_proj_bias": ".mha.qkv_bias",
    ".self_attn.in_proj_weight": ".self_attn.qkv_weight",
    ".self_attn.in_proj_bias": ".self_attn.qkv_bias",
}
# Checkpoint fields carried, JSON-encoded, in the container metadata.
_METADATA_KEYS = ("hypers", "world_binding", "architecture", "source")
_OPTIONAL_METADATA_KEYS = (
    "policy_input",
    "bc",
    "global_step",
    "writer_catalog",
    "input_columns",
    "input_readings",
    "belief_schema_identity",
    "belief_content_manifest_identity",
)
_BUFFER = "buffer/"
LEARNER_KIND = "learner"


class NotAContainer(ValueError):
    """The file is not a policy checkpoint container (for example a PyTorch
    `.pt` file, or a conversion that predates the container metadata)."""


class UnsupportedPolicy(ValueError):
    """The checkpoint enables something the framework backends do not implement."""


def memory_parameter(name: str) -> bool:
    """The new weights in a memory branch, in either backend's parameter layout."""
    return name.startswith("decision_memory.") or name.endswith(
        (".memory_gate", ".memory_projection.weight")
    )


def pretrained_memory_branch(
    source: ModelConfig, target: ModelConfig, observation: ObservationConfig
) -> bool:
    """Admit identical models or a memory encoder over a same-layout control.

    Observation and deck compatibility are checked by published-policy admission.
    Only the three memory settings may differ; disabled history cannot supply
    the reserved vocabulary required by a branch.
    """
    if source == target:
        return False
    excluded = {
        "decision_memory",
        "decision_memory_summaries",
        "decision_memory_gate_scale",
    }
    branch = source.decision_memory == "none" and target.decision_memory != "none"
    differ = [
        f"{key}: {getattr(source, key)!r} -> {getattr(target, key)!r}"
        for key in type(source).model_fields
        if not (branch and key in excluded)
        and getattr(source, key) != getattr(target, key)
    ]
    if differ or not branch:
        raise ValueError(
            "pretrained model settings differ from requested arm"
            + (
                f" ({', '.join(differ)}); set the requested model to the "
                "pretrained policy's values"
                if differ
                else ""
            )
        )
    if not all(
        (
            observation.max_decision_records,
            observation.max_decision_reference_details,
            observation.max_decision_references,
            observation.max_decision_members,
        )
    ):
        raise ValueError(
            "pretrained memory branch requires positive decision capacities"
        )
    return True


# -- architecture --------------------------------------------------------------------


@dataclass(frozen=True)
class Dimensions:
    """Architecture and projection widths for a policy with the given input readings."""

    hidden: int
    heads: int
    layers: int
    feedforward: int
    player: int
    card: int
    permanent: int
    action: int
    focus: int
    relation: int
    effect: int
    fact: int
    fact_kinds: int
    token_rows: int
    name_rows: int
    links: int
    stack: int

    @classmethod
    def from_layout(
        cls,
        model: ModelConfig,
        space: ObservationSpace,
        columns: Layout,
        *,
        token_rows: int,
        name_rows: int,
        fact_kinds: int = FACT_KINDS,
    ) -> "Dimensions":
        """Use the policy's input readings and its actual embedding sizes."""
        return cls(
            hidden=model.hidden_dim,
            heads=model.num_attention_heads,
            layers=model.attention_layers,
            feedforward=model.attention_feedforward_dim
            or model.num_attention_heads * model.hidden_dim,
            player=columns.numeric_width("agent_player")
            + columns.numeric_width("player_turn_state"),
            card=columns.numeric_width("agent_cards") + 1,
            permanent=columns.numeric_width("agent_permanents"),
            action=columns.numeric_width("actions"),
            focus=space.config.max_focus_objects,
            relation=columns.numeric_width("relations"),
            effect=columns.numeric_width("effects"),
            fact=columns.fact_width(catalog_ids=model.catalog_records()),
            fact_kinds=fact_kinds,
            token_rows=token_rows,
            name_rows=name_rows,
            links=len(columns.link_columns),
            stack=columns.numeric_width("stack"),
        )


# -- canonical names -----------------------------------------------------------------


def canonical_name(torch_name: str) -> str:
    """The canonical name of one PyTorch parameter (or of its gradient)."""
    for prefix in GRUS:
        if torch_name.startswith(prefix + "."):
            leaf = torch_name[len(prefix) + 1 :]
            if leaf not in _GRU_LEAVES:
                raise KeyError(f"unmapped GRU tensor {torch_name}")
            return f"{prefix}.{_GRU_LEAVES[leaf]}"
    for packed, canonical in _ATTENTION_LEAVES.items():
        if torch_name.endswith(packed):
            return torch_name[: -len(packed)] + canonical
    return torch_name


def torch_name(canonical: str) -> str:
    """The PyTorch name of one canonical parameter: `canonical_name`'s inverse."""
    for prefix in GRUS:
        if canonical.startswith(prefix + "."):
            leaf = canonical[len(prefix) + 1 :]
            for torch_leaf, canonical_leaf in _GRU_LEAVES.items():
                if leaf == canonical_leaf:
                    return f"{prefix}.{torch_leaf}"
            raise KeyError(f"unmapped GRU tensor {canonical}")
    for packed, renamed in _ATTENTION_LEAVES.items():
        if canonical.endswith(renamed):
            return canonical[: -len(renamed)] + packed
    return canonical


def canonical_parameters(
    torch_named: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """PyTorch parameters (or gradients, or deltas) under canonical names.
    Only names change, so the map is linear."""
    return {
        canonical_name(name): np.asarray(value) for name, value in torch_named.items()
    }


@dataclass(frozen=True)
class PolicyCheckpoint:
    """A policy's configuration, canonical float32 parameters and lookup
    buffers, as every backend loads them."""

    model: ModelConfig
    space: ObservationSpace
    parameters: ParameterArrays
    buffers: Mapping[str, np.ndarray]
    metadata: Mapping[str, str]
    # The readings the checkpoint was written with (`saved_readings`), one per
    # column of each buffer's saved prefix.
    readings: Readings
    report: BindingReport | None = None
    # Admission records how to move other arrays stored in the same row order.
    row_bindings: Mapping[str, RowBinding] = field(default_factory=dict)

    def receipt(self) -> ArchitectureReceipt:
        return architecture_receipt(
            self.model,
            self.space,
            {k: (int(v.size), True) for k, v in self.parameters.items()},
        )

    def record(self) -> dict[str, Any]:
        return {
            key: json.loads(value)
            for key, value in self.metadata.items()
            if key != "converted_from"
        }

    @property
    def writer_revision(self) -> str | None:
        source = json.loads(self.metadata.get("source", "null"))
        return source.get("commit") if isinstance(source, dict) else None

    @property
    def stored_programs(self) -> int:
        """Count writer programs in use, excluding new runtime definitions."""
        if self.report is not None:
            return self.report.stored_programs
        # With no catalog rebind the backend uses the saved buffers directly.
        programs = self.buffers.get("semantic_cards.tokens")
        return len(programs) if programs is not None else 0

    @property
    def fact_kinds(self) -> int:
        """The last fact kind with a learned embedding in this policy."""
        return self.parameters["facts.kind.weight"].shape[0] - 1

    def tables(self) -> Tables:
        buffers = self.buffers
        if "name_candidates.embedding.weight" not in self.parameters:
            buffers = {
                **buffers,
                **name_buffers(buffers.get("semantic_cards.definition_rows")),
            }
        return Tables.from_buffers(
            buffers, Layout(self.readings), fact_kinds=self.fact_kinds
        )

    def dimensions(self) -> Dimensions:
        token_rows = (
            self.parameters["semantic_cards.token_embedding.weight"].shape[0]
            if self.model.world is not None
            else 0
        )
        names = self.parameters.get("name_candidates.embedding.weight")
        return Dimensions.from_layout(
            self.model,
            self.space,
            Layout(self.readings),
            token_rows=token_rows,
            name_rows=names.shape[0] if names is not None else 0,
            fact_kinds=self.fact_kinds,
        )


def from_torch_state(
    model: ModelConfig,
    observation: ObservationConfig,
    state: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
    *,
    parameter_names: Iterable[str],
    readings: Readings,
) -> PolicyCheckpoint:
    """The container contents of a PyTorch state dict (as NumPy arrays).
    Every tensor becomes one canonical parameter or one lookup buffer;
    `readings` are the policy's input readings."""
    names = tuple(parameter_names)
    missing = sorted(set(names) - set(state))
    if missing:
        raise KeyError(f"checkpoint lacks parameters {missing}")
    parameters: dict[str, np.ndarray] = {}
    for name in names:
        value = np.asarray(state[name])
        if value.dtype != np.float32:
            raise TypeError(f"parameter {name}: expected float32, got {value.dtype}")
        key = canonical_name(name)
        if key in parameters:
            raise KeyError(f"two torch parameters share canonical name {key}")
        parameters[key] = (
            value if value.flags.c_contiguous else np.ascontiguousarray(value)
        )
    parameter_set = set(names)
    meta = dict(metadata or {})
    # Adam snapshots address parameters positionally. A safetensors header sorts
    # tensor names, so preserve the writer's order explicitly for warm starts.
    meta["parameter_names"] = json.dumps(names)
    return PolicyCheckpoint(
        model=model,
        space=ObservationSpace(observation),
        parameters=parameters,
        buffers={
            name: np.asarray(value)
            for name, value in state.items()
            if name not in parameter_set
        },
        metadata=meta,
        readings=readings,
    )


# -- files ---------------------------------------------------------------------------


def checkpoint_metadata(
    record: Mapping[str, Any], converted_from: Path | None = None
) -> dict[str, str]:
    """Container metadata of a PyTorch checkpoint record (`torch.load` output)."""
    metadata = {key: json.dumps(record.get(key), default=str) for key in _METADATA_KEYS}
    metadata.update(
        {
            key: json.dumps(record[key])
            for key in _OPTIONAL_METADATA_KEYS
            if key in record
        }
    )
    if converted_from is not None:
        metadata["converted_from"] = str(converted_from)
    return metadata


class _PolicyWithCritic(Protocol):
    value_semantic: Literal["signed_outcome", "win_logit"] | None


def restore_value_semantic(policy: _PolicyWithCritic, semantic: object) -> None:
    """Apply the saved critic units in place. Older files can omit the declaration."""
    if semantic is None:
        return
    if semantic not in ("signed_outcome", "win_logit"):
        raise ValueError("unsupported checkpoint value semantic")
    if policy.value_semantic is not None and policy.value_semantic != semantic:
        raise ValueError("checkpoint value semantic conflicts with its critic")
    policy.value_semantic = semantic


def save_policy_checkpoint(
    agent: "BackendPolicy",
    obs_space: ObservationSpace,
    path: str | Path,
    *,
    parameters: Mapping[str, np.ndarray],
    buffers: Mapping[str, np.ndarray],
    readings: Readings,
    architecture: ArchitectureReceipt,
    player_configs: "Sequence[managym.PlayerConfig] | None",
    extra: dict[str, Any] | None = None,
    belief_schema: BeliefEncodingSchema | None = None,
) -> None:
    """Save a portable policy container from canonical float32 parameters and buffers.

    Shared across every framework backend: metadata, world binding, belief
    binding and container serialization live here once.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        **world_fields(obs_space, readings, player_configs),
        "source": checkpoint_source(),
        "architecture": architecture.model_dump(mode="json"),
        "global_step": 0,
        "hypers": {
            "agent_hypers": agent.config.checkpoint_payload(),
            "observation_hypers": obs_space.config.model_dump(),
            "train_hypers": {},
            # The collector applies the policy's decision settings to both seats.
            # Training provenance is independent of strict world/ABI admission.
            "training_setup": {
                "mana_payment": [obs_space.config.mana_payment] * 2,
                "mana_floats": [obs_space.config.mana_floats] * 2,
                "skip_trivial": True,
            },
        },
        "bc": extra or {},
    }
    validate_policy_input(agent, record["world_binding"])
    record.update(
        belief_checkpoint_fields(
            belief_schema,
            count_buckets=agent.belief_count_buckets,
            card_vocab_size=agent.config.belief_card_vocab_size,
        )
    )
    for name, value in parameters.items():
        if value.dtype != np.float32:
            raise TypeError(f"parameter {name}: expected float32, got {value.dtype}")
    meta = checkpoint_metadata(record)
    # Keep the writer's parameter order for positional Adam snapshots.
    meta["parameter_names"] = json.dumps([torch_name(name) for name in parameters])
    container = PolicyCheckpoint(
        model=agent.config,
        space=obs_space,
        parameters=parameters,
        buffers=buffers,
        metadata=meta,
        readings=readings,
    )
    write_container(target, container)


def write_container(path: Path, checkpoint: PolicyCheckpoint) -> None:
    arrays = {**checkpoint.parameters, **checkpoint_buffer_arrays(checkpoint.buffers)}
    metadata = dict(checkpoint.metadata)
    if checkpoint.report is not None:
        # read_container returns runtime-bound arrays. Serializing those arrays
        # makes this runtime their writer, while conversion uses the originals.
        record = {
            **world_fields(checkpoint.space, checkpoint.readings),
            "architecture": checkpoint.receipt().model_dump(mode="json"),
            "source": checkpoint_source(),
        }
        metadata.update({key: json.dumps(value) for key, value in record.items()})
    write_safetensors(path, arrays, metadata)


def checkpoint_buffer_arrays(
    buffers: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {_BUFFER + name: value for name, value in buffers.items()}


def take_checkpoint_buffers(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Remove the lookup buffers from a decoded container in place."""
    return {
        name.removeprefix(_BUFFER): arrays.pop(name)
        for name in list(arrays)
        if name.startswith(_BUFFER)
    }


def read_safetensor_metadata(path: Path) -> dict[str, str]:
    """Read the string metadata without allocating tensor payloads."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        if length > path.stat().st_size - 8:
            raise ValueError("truncated header")
        header = json.loads(file.read(length))
        metadata = header.get("__metadata__", {}) if isinstance(header, dict) else None
        if not isinstance(metadata, dict):
            raise ValueError("invalid safetensors metadata")
        return metadata


def read_metadata(path: str | Path) -> dict[str, Any]:
    """Decode a container's JSON metadata without reading its tensor payload.

    The four original binding records are required; optional records remain
    absent on earlier containers. Legacy pickle files belong to a backend reader.
    """
    path = Path(path)
    try:
        metadata = read_safetensor_metadata(path)
    except (struct.error, ValueError) as error:
        raise NotAContainer(f"{path} is not a policy checkpoint container") from error
    require_policy_kind(path, metadata)
    missing = [key for key in _METADATA_KEYS if key not in metadata]
    if missing:
        raise NotAContainer(f"{path} has no {', '.join(missing)} metadata")
    try:
        return {
            key: value if key == "converted_from" else json.loads(value)
            for key, value in metadata.items()
        }
    except (ValueError, TypeError) as error:
        raise NotAContainer(f"{path} is not a policy checkpoint container") from error


def require_policy_kind(path: Path, metadata: Mapping[str, str]) -> None:
    if metadata.get("kind") == LEARNER_KIND:
        raise ValueError(
            f"{path} is a learner file. Use SelfPlay.pretrained to fork training, "
            "or its raw or EMA policy for inference"
        )


def read_container(path: str | Path) -> PolicyCheckpoint:
    """Read a container, validating its world binding. Backend support is separate.

    Raises `NotAContainer` for a file that is not safetensors or lacks the
    container metadata; convert its PyTorch checkpoint again.
    """
    return admit_checkpoint(read_saved_container(path))


def read_saved_container(path: str | Path) -> PolicyCheckpoint:
    """A container's tensors and metadata as written, before admission."""
    path = Path(path)
    remedy = "convert the PyTorch .pt with `uv run python -m manabot.backends.convert`"
    try:
        arrays, metadata = read_safetensors(path)
    except ValueError as error:
        raise NotAContainer(f"{path} is not a safetensors file; {remedy}") from error
    require_policy_kind(path, metadata)
    missing = [key for key in _METADATA_KEYS if key not in metadata]
    if missing:
        raise NotAContainer(
            f"{path} has no {', '.join(missing)} metadata, so it is not a policy "
            f"checkpoint container; {remedy}"
        )
    buffers = take_checkpoint_buffers(arrays)
    return policy_from_arrays(arrays, buffers, metadata)


def policy_from_arrays(
    parameters: ParameterArrays,
    buffers: Mapping[str, np.ndarray],
    metadata: Mapping[str, str],
) -> PolicyCheckpoint:
    """Recover the writer's model from the policy record and decoded tensors."""
    meta = {
        key: json.loads(value)
        for key, value in metadata.items()
        if key != "converted_from"
    }
    if "policy_input" in meta:
        raise UnsupportedPolicy(
            f"this reader requires v11, got {meta['policy_input']!r}"
        )
    hypers = meta["hypers"]
    space = ObservationSpace(
        ObservationConfig.from_checkpoint(hypers["observation_hypers"])
    )
    model = ModelConfig.from_checkpoint(hypers["agent_hypers"])
    for name, value in parameters.items():
        if value.dtype != np.float32:
            raise TypeError(f"parameter {name}: expected float32, got {value.dtype}")
    return PolicyCheckpoint(
        model=model,
        space=space,
        parameters=parameters,
        buffers=buffers,
        metadata=metadata,
        readings=saved_readings(meta, space),
    )


def admit_checkpoint(checkpoint: PolicyCheckpoint) -> PolicyCheckpoint:
    """Verify the receipt against the tensors that were written, before adding rows."""
    record = checkpoint.record()
    interface = model_interface(record, checkpoint.space)
    if record.get("architecture") is not None:
        validate_architecture_receipt(checkpoint.receipt(), record["architecture"])
    width = len(checkpoint.readings["agent_player"])
    projection = checkpoint.parameters.get("player_embedding.projection.0.weight")
    if projection is None:
        raise ValueError(
            f"checkpoint has no player projection weights; {written_at(record)}"
        )
    if projection.shape[1] != checkpoint.dimensions().player:
        raise ValueError("checkpoint player columns differ from its projection")
    if not checkpoint.model.catalog_records() and (
        interface is None or interface.writer == interface.current
    ):
        return checkpoint
    try:
        if interface is None:
            bound, report = bind_records(checkpoint)
        else:
            bound, report = bind_catalog(
                checkpoint, interface.writer, interface.current
            )
    except ValueError as error:
        raise ValueError(f"{error}; {written_at(record)}") from error
    logging.getLogger(__name__).info(
        "Policy input v%s (%s). Player columns %d/%d. %s.",
        checkpoint.space.config.policy_input_version,
        written_at(record),
        width,
        checkpoint.space.shapes["agent_player"][-1],
        report.summary(),
    )
    return replace(bound, report=report)


# safetensors: an 8-byte little-endian header length, a JSON header naming each
# tensor's dtype, shape and byte range, then the little-endian tensor bytes.
_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U64": np.uint64,
    "U32": np.uint32,
    "U16": np.uint16,
    "U8": np.uint8,
    "BOOL": np.bool_,
}
_CODES = {np.dtype(dtype): code for code, dtype in _DTYPES.items()}


def write_safetensors(
    path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, str]
) -> None:
    parts = safetensor_parts(arrays, metadata)
    with path.open("wb") as file:
        file.writelines(parts)


def encode_safetensors(
    arrays: Mapping[str, np.ndarray], metadata: Mapping[str, str]
) -> bytes:
    return b"".join(safetensor_parts(arrays, metadata))


def safetensor_parts(
    arrays: Mapping[str, np.ndarray], metadata: Mapping[str, str]
) -> Iterable[bytes]:
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        code = _CODES.get(array.dtype)
        if code is None:
            raise TypeError(f"{name}: dtype {array.dtype} has no safetensors code")
        blob = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": code,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return (struct.pack("<Q", len(encoded)), encoded, *blobs)


def read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    return decode_safetensors(path.read_bytes())


def decode_safetensors(data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    if len(data) < 8:
        raise ValueError("truncated safetensors header")
    (length,) = struct.unpack("<Q", data[:8])
    if length > len(data) - 8:
        raise ValueError("invalid safetensors header length")
    header = json.loads(data[8 : 8 + length])
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
    ):
        raise ValueError("invalid safetensors metadata")
    body = memoryview(data)[8 + length :]
    arrays = {}
    for name, entry in header.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid safetensors entry {name!r}")
        try:
            start, end = entry["data_offsets"]
            dtype = np.dtype(_DTYPES[entry["dtype"]]).newbyteorder("<")
            arrays[name] = (
                np.frombuffer(body[start:end], dtype=dtype)
                .reshape(entry["shape"])
                .astype(dtype.newbyteorder("="))
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid safetensors tensor {name!r}") from error
    return arrays, metadata
