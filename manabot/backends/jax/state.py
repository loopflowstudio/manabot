"""JAX policy, Adam and sampling arrays for portable self-play recovery.

Numerical incidents retain native float32/int32 arrays and failure-time sampling
keys serialized in safetensors format using pure NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import random
import struct
from typing import TYPE_CHECKING, BinaryIO

import jax
import jax.numpy as jnp
import numpy as np

from manabot.backends.jax.arrays import to_numpy
from manabot.backends.jax.checkpoint import (
    policy_arrays as policy_arrays,
    policy_buffers as policy_buffers,
)
from manabot.backends.jax.learner import Learner
from manabot.backends.jax.policy import JAXActorCritic
from manabot.backends.jax.runtime import get_global_key, set_global_key
from manabot.training.rollout.numerics import CollectionSession
from manabot.training.state.backend import IncidentCapture, NumericalIncident
from manabot.training.state.optimizer import AdamState, admit_adam, admit_policy_arrays

if TYPE_CHECKING:
    from manabot.training.rollout.collection import Collector, RolloutBatch

_SAFETENSORS_DTYPE = {
    np.dtype(np.bool_): "BOOL",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint16): "U16",
    np.dtype(np.int16): "I16",
    np.dtype(np.uint32): "U32",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint64): "U64",
    np.dtype(np.int64): "I64",
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
}


def parameter_shapes(agent: JAXActorCritic) -> dict[str, tuple[int, ...]]:
    return {name: tuple(value.shape) for name, value in agent.params.items()}


def load_policy_arrays(
    agent: JAXActorCritic, arrays: Mapping[str, np.ndarray]
) -> None:
    """Install validated float32 master weights and drop cached inference programs."""
    admit_policy_arrays(arrays, parameter_shapes(agent))
    agent.params = {
        name: jax.device_put(np.asarray(value, dtype=np.float32, order="C"), agent.device)
        for name, value in arrays.items()
    }
    agent.clear_cache()


def adam_state(learner: Learner, *, step: int) -> AdamState:
    if learner.step_count != step:
        raise ValueError("adam/step differs from the optimizer count")
    shapes = parameter_shapes(learner.agent)
    steps: dict[str, int] = {}
    first: dict[str, np.ndarray] = {}
    second: dict[str, np.ndarray] = {}
    if step:
        for name in shapes:
            lag = int(learner.adam_lag[name])
            age = step - lag
            steps[name] = age
            if age:
                first[name] = to_numpy(learner.adam_m[name]).copy()
                second[name] = to_numpy(learner.adam_v[name]).copy()
    adam = AdamState(step, steps, first, second)
    admit_adam(adam, shapes, step=step)
    return adam


def load_adam(learner: Learner, adam: AdamState) -> int:
    """Retain each leaf's bias-correction clock across dense JAX updates."""
    shapes = parameter_shapes(learner.agent)
    admit_adam(adam, shapes, step=adam.step)
    target = learner.device
    learner.step_count = adam.step
    new_m: dict[str, jax.Array] = {}
    new_v: dict[str, jax.Array] = {}
    new_lag: dict[str, jax.Array] = {}
    for name, count in adam.param_steps.items():
        if count:
            new_m[name] = jax.device_put(
                np.asarray(adam.exp_avg[name], dtype=np.float32, order="C"), target
            )
            new_v[name] = jax.device_put(
                np.asarray(adam.exp_avg_sq[name], dtype=np.float32, order="C"), target
            )
        else:
            new_m[name] = jax.device_put(
                jnp.zeros(shapes[name], dtype=jnp.float32), target
            )
            new_v[name] = jax.device_put(
                jnp.zeros(shapes[name], dtype=jnp.float32), target
            )
        new_lag[name] = jax.device_put(
            jnp.asarray(adam.step - count, dtype=jnp.int32), target
        )
    learner.adam_m = new_m
    learner.adam_v = new_v
    learner.adam_lag = new_lag
    return sum(count < adam.step for count in adam.param_steps.values())


def framework() -> dict[str, str | None]:
    return {"jax": jax.__version__}


def sampling_domain(device: str) -> str:
    return f"jax:{device}"


def sampling_state(session: CollectionSession) -> dict[str, np.ndarray]:
    return {
        "rng.collector": np.asarray(session.snapshot_rng(), dtype=np.uint32),
        "rng.jax": np.asarray(jax.random.key_data(get_global_key()), dtype=np.uint32),
    }


def validate_sampling(device: str, arrays: Mapping[str, np.ndarray]) -> None:
    if differing := arrays.keys() ^ {"rng.collector", "rng.jax"}:
        raise ValueError(f"sampling.safetensors: incompatible keys {sorted(differing)}")
    for name, key in arrays.items():
        if key.shape != (2,) or key.dtype != np.uint32:
            raise ValueError(f"sampling.safetensors: {name} needs a uint32 key pair")


def restore_sampling(
    session: CollectionSession, arrays: Mapping[str, np.ndarray]
) -> None:
    session.restore_rng(arrays["rng.collector"])
    set_global_key(jax.random.wrap_key_data(np.asarray(arrays["rng.jax"], np.uint32)))


@dataclass
class IncidentTensors:
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)


def save(value: object, stream: BinaryIO) -> None:
    """Serialize `IncidentTensors` in standard safetensors format to `stream`."""
    if not isinstance(value, IncidentTensors):
        raise TypeError("expected JAX incident tensors")
    header: dict[str, object] = {}
    if value.metadata:
        header["__metadata__"] = dict(value.metadata)
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(value.arrays):
        arr = np.ascontiguousarray(value.arrays[name])
        if arr.dtype.name == "bfloat16":
            arr = arr.astype(np.float32)
        dtype_name = _SAFETENSORS_DTYPE[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_name,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("<Q", len(header_bytes)))
    stream.write(header_bytes)
    for chunk in chunks:
        stream.write(chunk)


def _training_arrays(
    learner: Learner, ema: JAXActorCritic | None
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        f"learner.{k}": to_numpy(v).copy() for k, v in learner.agent.params.items()
    }
    out["adam.step"] = np.asarray(learner.step_count, dtype=np.int64)
    for k in learner.agent.params:
        out[f"adam.m.{k}"] = to_numpy(learner.adam_m[k]).copy()
        out[f"adam.v.{k}"] = to_numpy(learner.adam_v[k]).copy()
    if ema is not None:
        for k, v in ema.params.items():
            out[f"ema.{k}"] = to_numpy(v).copy()
    return out


def capture_incident(
    error: NumericalIncident,
    learner: Learner,
    collector: Collector,
    batch: RolloutBatch | None,
    ema: JAXActorCritic | None,
    rng: np.random.Generator,
    *,
    evidence_bytes: int,
    max_rows: int,
) -> IncidentCapture:
    """Retain bounded failure samples, their rollout coordinates, and failure-time state."""
    evidence = IncidentTensors()
    shapes: dict[str, object] = {}
    remaining = evidence_bytes

    def as_host(val: object) -> np.ndarray:
        return val if isinstance(val, np.ndarray) else to_numpy(val)  # type: ignore[arg-type]

    def retain(name: str, value: np.ndarray, sample: np.ndarray) -> None:
        nonlocal remaining
        detail = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if sample.nbytes <= remaining:
            evidence.arrays[name] = np.ascontiguousarray(sample)
            remaining -= sample.nbytes
        else:
            detail["omitted"] = "evidence byte budget"
        shapes[name] = detail

    failed_raw = error.tensors.get("failed")
    valid_raw = error.tensors.get("valid")
    indexes_raw = error.tensors.get("minibatch_indexes")
    failed = as_host(failed_raw) if failed_raw is not None else None
    valid = as_host(valid_raw) if valid_raw is not None else None
    indexes = as_host(indexes_raw) if indexes_raw is not None else None

    positions = None
    row_shape: tuple[int, ...] = ()
    if failed is not None:
        if valid is not None and failed.shape == valid.shape:
            failed = failed.any(axis=-1)
        row_shape = failed.shape
        if row_shape:
            positions = np.flatnonzero(failed)[:max_rows]
    if positions is None and indexes is not None:
        row_shape = indexes.shape

    for name, raw in error.tensors.items():
        value = as_host(raw)
        if (
            row_shape
            and value.shape[: len(row_shape)] == row_shape
            and not name.startswith(("parameter/", "gradient/"))
        ):
            row_values = value.reshape(
                math.prod(row_shape), *value.shape[len(row_shape) :]
            )
            sample = (
                row_values[:max_rows] if positions is None else row_values[positions]
            )
        else:
            sample = value.reshape(-1)[:2048]
        retain(name, value, sample)

    if batch is not None:
        rows = np.arange(min(batch.actions.size, max_rows))
        if indexes is not None:
            mapped = indexes.reshape(-1)
            if np.any((mapped < 0) | (mapped >= batch.actions.size)):
                raise ValueError("invalid incident rollout indexes")
            rows = (
                mapped[positions]
                if positions is not None and failed is not None and failed.size == mapped.size
                else mapped[:max_rows]
            )
        elif positions is not None and failed is not None and failed.size == batch.actions.size:
            rows = positions
        shapes["batch_layout"] = {
            "trajectory_shape": list(batch.actions.shape),
            "selected_flat_indexes": rows.tolist(),
        }
        for name in ("actions", "logprobs", "values", "rewards", "dones"):
            selected = getattr(batch, name).reshape(-1)[rows]
            retain(f"batch/{name}", selected, selected)
        if len(rows):
            packed = batch.action_data.select(rows)
            for name, value in {
                "offsets": packed.offsets,
                "slots": packed.slots,
                "capacity": np.array(packed.capacity),
                "log_probabilities": packed.log_probabilities,
            }.items():
                retain(f"packed_actions/{name}", value, value)
        source = batch.observation_selection
        selected_obs = source.select(rows)
        for name in source.fields:
            size = (
                np.prod(source.space.shapes[name])
                * np.dtype(source.space.dtypes[name]).itemsize
            )
            if len(rows) * size > remaining:
                shapes[f"observation/{name}"] = {"omitted": "evidence byte budget"}
                continue
            sample = selected_obs.project(name)
            retain(f"observation/{name}", sample, sample)

    state = IncidentTensors(
        _training_arrays(learner, ema),
        {
            "numpy_rng": json.dumps(rng.bit_generator.state),
            "python_rng": json.dumps(random.getstate()),
        },
    )
    state.arrays["rng.collector"] = np.asarray(
        collector.numerics.snapshot_rng(), dtype=np.uint32
    )
    state.arrays["rng.jax"] = np.asarray(
        jax.random.key_data(get_global_key()), dtype=np.uint32
    )
    return IncidentCapture(
        evidence,
        state,
        shapes,
        sum(v.nbytes for v in state.arrays.values()),
        False,
        ".safetensors",
    )
