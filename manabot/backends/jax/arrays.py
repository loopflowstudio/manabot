"""NumPy at the JAX backend's boundary: conversion, dtype and device placement.

Every array crossing into the backend is float32, an integer index or a bool
mask; JAX runs with 32-bit default precision (`jax_enable_x64=False`), so
`from_numpy` narrows float64 input to float32. `to_numpy` copies back to the
host and widens bfloat16 to float32.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import jax
import jax.numpy as jnp
import numpy as np

from manabot.infra.config import BF16_MIN_HIDDEN_DIM
from manabot.policy.protocol import Precision

if TYPE_CHECKING:
    from manabot.policy.prepare import CatalogPrograms, Prepared
    from manabot.training.learning import Precision as TrainingPrecision

FLOAT = jnp.float32
type JAXPrecision = Literal["float32", "tf32", "bfloat16"]


def gpu_available() -> bool:
    """Whether JAX sees at least one CUDA/GPU device."""
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def jax_device(name: str | jax.Device) -> jax.Device:
    """Resolve a Manabot device name to a concrete JAX device; never fall back silently."""
    if isinstance(name, jax.Device):
        return name
    if name == "cpu":
        return jax.devices("cpu")[0]
    if name in {"cuda", "gpu"}:
        try:
            devices = jax.devices("gpu")
        except RuntimeError as error:
            raise ValueError(
                "CUDA requested but unavailable in JAX; CPU fallback is forbidden"
            ) from error
        if not devices:
            raise ValueError(
                "CUDA requested but unavailable in JAX; CPU fallback is forbidden"
            )
        return devices[0]
    if name == "mps":
        raise ValueError("JAX does not support MPS")
    raise ValueError(f"JAX does not support device {name!r}")


def device_name(device: jax.Device) -> str:
    """Normalize a JAX device platform to Manabot's device vocabulary."""
    return "cuda" if device.platform in {"gpu", "cuda"} else "cpu"


def training_precision(
    precision: "TrainingPrecision | Precision",
    *,
    device: str | jax.Device | None = None,
) -> JAXPrecision:
    """Translate the recipe's precision to the JAX compute precision name."""
    if precision == "tf32":
        if device is not None and device_name(jax_device(device)) != "cuda":
            raise ValueError("precision tf32 requires CUDA")
        return "tf32"
    if precision in {"bf16", "bfloat16"}:
        return "bfloat16"
    if precision == "float32":
        return "float32"
    raise ValueError(
        f"unsupported JAX precision: {precision!r}; expected float32, tf32, bf16 or bfloat16"
    )


def precision_dtype(precision: JAXPrecision | Precision) -> jnp.dtype:
    """The compute dtype; master parameters and optimizer state remain float32."""
    if precision == "bfloat16":
        return jnp.bfloat16
    if precision in {"float32", "tf32"}:
        return jnp.float32
    raise ValueError(
        f"unsupported JAX precision: {precision!r}; expected float32, tf32 or bfloat16"
    )


def matmul_precision_mode(precision: JAXPrecision | Precision) -> str:
    """XLA default matmul precision: strict IEEE fp32 for float32, TF32 for tf32/bf16."""
    if precision == "float32":
        return "highest"
    return "tensorfloat32"


def default_precision(hidden_dim: int) -> Precision:
    """Default for unconfigured policies, bfloat16 from `BF16_MIN_HIDDEN_DIM`."""
    return "bfloat16" if hidden_dim >= BF16_MIN_HIDDEN_DIM else "float32"


def from_numpy(
    array: np.ndarray, device: str | jax.Device | None = None
) -> jax.Array:
    """`array` as a JAX array on `device`; float64 becomes float32."""
    host = np.asarray(array)
    if host.dtype == np.float64:
        host = host.astype(np.float32)
    elif host.dtype == np.int64:
        host = host.astype(np.int32)
    target = jax_device(device) if device is not None else None
    return jax.device_put(host, target)


def to_numpy(array: jax.Array) -> np.ndarray:
    """Copy a JAX array to host NumPy, widening bfloat16 to float32."""
    host = array
    if host.dtype == jnp.bfloat16:
        host = host.astype(jnp.float32)
    return np.asarray(host)


def float32(array: jax.Array) -> jax.Array:
    """A forward output in float32, whatever precision the forward ran in."""
    return jnp.asarray(array, dtype=FLOAT)


def all_finite(arrays: Iterable[jax.Array]) -> jax.Array:
    """Reduce each leaf before stacking so the check never packs a second model."""
    checks = [jnp.all(jnp.isfinite(value)) for value in arrays]
    if not checks:
        return jnp.array(True)
    return jnp.all(jnp.stack(checks))


def flat_numpy(params: Mapping[str, jax.Array]) -> dict[str, np.ndarray]:
    """A canonical parameter or gradient mapping as float32 host NumPy arrays."""
    return {name: to_numpy(value).copy() for name, value in params.items()}


@lru_cache(maxsize=64)
def device_fields(record: type) -> tuple[str, ...]:
    """Skip host metadata by field, including entire packed schedules of integers."""
    return tuple(f.name for f in fields(record) if not f.metadata.get("host_only"))


def array_fields[A](value: object, leaf: type[A], prefix: str = "") -> dict[str, A]:
    """Flatten the dataclass tree; tuples preserve their field coordinates."""
    if isinstance(value, leaf):
        return {prefix: value}
    if is_dataclass(value) and not isinstance(value, type):
        children = ((name, getattr(value, name)) for name in device_fields(type(value)))
    elif isinstance(value, tuple):
        children = ((str(i), child) for i, child in enumerate(value))
    else:
        return {}
    arrays: dict[str, A] = {}
    for name, child in children:
        arrays.update(array_fields(child, leaf, f"{prefix}/{name}"))
    return arrays


def _put_tree(value: Any, target: jax.Device) -> Any:
    if isinstance(value, np.ndarray):
        return from_numpy(value, target)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                name: _put_tree(getattr(value, name), target)
                for name in device_fields(type(value))
            },
        )
    if isinstance(value, tuple):
        return tuple(_put_tree(child, target) for child in value)
    return value


@overload
def on_device(
    batch: "Prepared[np.ndarray]", device: str | jax.Device
) -> "Prepared[jax.Array]": ...


@overload
def on_device(
    batch: "CatalogPrograms[np.ndarray]", device: str | jax.Device
) -> "CatalogPrograms[jax.Array]": ...


def on_device(
    batch: "Prepared[np.ndarray] | CatalogPrograms[np.ndarray]",
    device: str | jax.Device,
) -> "Prepared[jax.Array] | CatalogPrograms[jax.Array]":
    return transfer(batch, device)[0]


def transfer(
    batch: "Prepared[np.ndarray] | CatalogPrograms[np.ndarray]",
    device: str | jax.Device,
) -> "tuple[Prepared[jax.Array] | CatalogPrograms[jax.Array], int, int]":
    target = jax_device(device)
    leaves = array_fields(batch, np.ndarray)
    transferred = sum(int(arr.nbytes) for arr in leaves.values())
    moved = cast(
        "Prepared[jax.Array] | CatalogPrograms[jax.Array]", _put_tree(batch, target)
    )
    return moved, transferred, len(leaves)
