"""NumPy at the torch backend's boundary: conversion, dtype and device.

`from_numpy` shares memory with its input on CPU and copies to another
device. CUDA copies queue from pinned memory. `to_numpy` detaches and
copies to the host (a CPU tensor is viewed).
Conversions preserve dtype except for bfloat16, which `to_numpy` widens to float32.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from functools import lru_cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "on_device",
]

if TYPE_CHECKING:
    from manabot.policy.prepare import CatalogPrograms, Prepared


def from_numpy(array: np.ndarray, device: torch.device | str = "cpu") -> Tensor:
    device = torch.device(device)
    if device.type == "cuda":
        return host_tensor(array).pin_memory().to(device, non_blocking=True)
    return torch.as_tensor(array, device=device)


def to_numpy(tensor: Tensor) -> np.ndarray:
    host = tensor.detach().cpu()
    if host.dtype == torch.bfloat16:
        host = host.float()
    return host.numpy()


def all_flags(flags: list[Tensor]) -> Tensor:
    """Combine scalar checks where the policy runs, including MPS host losses."""
    device = flags[0].device
    return torch.stack([flag.to(device) for flag in flags]).all()


def read_diagnostics(values: list[Tensor]) -> np.ndarray:
    """Read packed diagnostics once per device, preserving float64 loss metrics."""
    flat = [value.reshape(-1) for value in values]
    groups: dict[torch.device, list[int]] = {}
    for index, value in enumerate(flat):
        groups.setdefault(value.device, []).append(index)
    if len(groups) == 1:
        return to_numpy(torch.cat(flat))

    # MPS computes float64 loss terms on CPU. Pack on each original device
    # so those metrics keep their precision.
    offsets = list(accumulate((value.numel() for value in flat), initial=0))
    result = np.empty(offsets[-1], np.float64)
    for indexes in groups.values():
        packed = to_numpy(torch.cat([flat[i] for i in indexes]))
        start = 0
        for index in indexes:
            end = start + flat[index].numel()
            result[offsets[index] : offsets[index + 1]] = packed[start:end]
            start = end
    return result


def readback(*tensors: Tensor) -> tuple[np.ndarray, ...]:
    """Read results from one device, waiting after all CUDA copies are queued."""
    device = tensors[0].device
    if device.type != "cuda":
        return tuple(to_numpy(tensor) for tensor in tensors)
    copies = [
        torch.empty_like(tensor, device="cpu", pin_memory=True).copy_(
            tensor.detach(), non_blocking=True
        )
        for tensor in tensors
    ]
    finished = torch.cuda.current_stream(device).record_event()
    finished.synchronize()
    return tuple(host.numpy() for host in copies)


def float32(tensor: Tensor) -> Tensor:
    """A forward output in float32, whatever precision the forward ran in."""
    return tensor.float()


def device_of(module: nn.Module) -> torch.device:
    """Where a module computes: the device of its first parameter."""
    return next(module.parameters()).device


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


def host_tensor(array: np.ndarray) -> Tensor:
    """Writable exports can share CPU storage with Torch."""
    return torch.from_numpy(array if array.flags.writeable else array.copy())


def cpu_input(array: np.ndarray) -> Tensor:
    """Share aligned policy inputs and give external float views Torch storage."""
    if not array.flags.writeable:
        return torch.tensor(array, device="cpu")
    tensor = torch.from_numpy(array)
    # The AVX-512 linear kernel can round differently at different alignments.
    # Native leaves already start at the same boundary as a Torch allocation.
    if tensor.is_floating_point() and tensor.data_ptr() % 64:
        return tensor.clone()
    return tensor


def _replace_arrays(value: Any, move: Callable[[np.ndarray], Tensor]) -> Any:
    if isinstance(value, np.ndarray):
        return move(value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                name: _replace_arrays(getattr(value, name), move)
                for name in device_fields(type(value))
            },
        )
    if isinstance(value, tuple):
        children = tuple(_replace_arrays(child, move) for child in value)
        return type(value)(*children) if hasattr(type(value), "_fields") else children
    return value


@overload
def on_device(
    batch: Prepared[np.ndarray], device: torch.device | str
) -> Prepared[Tensor]: ...


@overload
def on_device(
    batch: CatalogPrograms[np.ndarray], device: torch.device | str
) -> CatalogPrograms[Tensor]: ...


def on_device(
    batch: Prepared[np.ndarray] | CatalogPrograms[np.ndarray],
    device: torch.device | str,
) -> Prepared[Tensor] | CatalogPrograms[Tensor]:
    return transfer(batch, device)[0]


@overload
def transfer(
    batch: Prepared[np.ndarray], device: torch.device | str
) -> tuple[Prepared[Tensor], int, int]: ...


@overload
def transfer(
    batch: CatalogPrograms[np.ndarray], device: torch.device | str
) -> tuple[CatalogPrograms[Tensor], int, int]: ...


def transfer(
    batch: Prepared[np.ndarray] | CatalogPrograms[np.ndarray],
    device: torch.device | str,
) -> tuple[Prepared[Tensor] | CatalogPrograms[Tensor], int, int]:
    """Copy each occupied slab once, plus one grouped copy per dtype of Python extras.

    The counts cover accelerator transfers. CUDA copies use pinned memory.
    CPU tensors share writable NumPy storage when its floats are aligned.
    Metadata stays on the host and moved leaves retain their shape and dtype.
    """
    device = torch.device(device)
    if device.type == "cpu":
        return _replace_arrays(batch, cpu_input), 0, 0

    # Native leaves already share a backing buffer by dtype. Python-owned
    # catalog, memory and belief arrays still need grouping.
    if getattr(batch, "slab_type", None) is None:
        extras = batch
    else:
        prepared = cast("Prepared[np.ndarray]", batch)
        extras = (prepared.programs, prepared.memory, prepared.belief)
    moved, transferred, copies = _transfer_fields(extras, device)

    def copy_block(array: np.ndarray) -> Tensor:
        nonlocal transferred, copies
        host = host_tensor(array)
        if not array.size:
            return torch.empty_like(host, device=device)
        if device.type == "cuda":
            host = host.pin_memory()
        copied = host.to(device, non_blocking=device.type == "cuda")
        copies += 1
        transferred += array.nbytes
        return copied

    moved_batch = copy_slab_views(batch, copy_block, moved)
    return moved_batch, transferred, copies


@overload
def copy_slab_views(
    batch: Prepared[np.ndarray],
    copy: Callable[[np.ndarray], Tensor],
    moved: dict[int, Tensor] | None = None,
) -> Prepared[Tensor]: ...


@overload
def copy_slab_views(
    batch: CatalogPrograms[np.ndarray],
    copy: Callable[[np.ndarray], Tensor],
    moved: dict[int, Tensor] | None = None,
) -> CatalogPrograms[Tensor]: ...


def copy_slab_views(
    batch: Prepared[np.ndarray] | CatalogPrograms[np.ndarray],
    copy: Callable[[np.ndarray], Tensor],
    moved: dict[int, Tensor] | None = None,
) -> Prepared[Tensor] | CatalogPrograms[Tensor]:
    """Copy each native slab once and rebuild its views on the destination.

    When supplied, `moved` caches copies of non-slab arrays by identity.
    """
    slab_type = getattr(batch, "slab_type", None)
    slabs: dict[int, tuple[int, Tensor]] = {}

    def move(array: np.ndarray) -> Tensor:
        key = id(array)
        if moved is not None and key in moved:
            return moved[key]
        owner = array.base
        if (
            slab_type is None
            or not isinstance(owner, slab_type)
            or not array.flags.c_contiguous
        ):
            copied = copy(array)
            if moved is not None:
                moved[key] = copied
            return copied
        block = slabs.get(id(owner))
        if block is None:
            values = np.frombuffer(owner, array.dtype)
            block = (values.ctypes.data, copy(values))
            slabs[id(owner)] = block
        address, values = block
        start = (array.ctypes.data - address) // array.itemsize
        return values.narrow(0, start, array.size).view(array.shape)

    return _replace_arrays(batch, move)


def _transfer_fields(
    value: object, device: torch.device
) -> tuple[dict[int, Tensor], int, int]:
    groups: dict[torch.dtype, list[tuple[int, Tensor]]] = {}
    for array in array_fields(value, np.ndarray).values():
        tensor = host_tensor(array)
        groups.setdefault(tensor.dtype, []).append((id(array), tensor))

    moved: dict[int, Tensor] = {}
    transferred = 0
    copies = 0
    for dtype, group in groups.items():
        sizes = [tensor.numel() for _, tensor in group]
        size = sum(sizes)
        if size:
            block = torch.empty(size, dtype=dtype, pin_memory=device.type == "cuda")
            torch.cat([tensor.reshape(-1) for _, tensor in group], out=block)
            transferred += block.numel() * block.element_size()
            block = block.to(device, non_blocking=device.type == "cuda")
            copies += 1
        else:
            block = torch.empty(0, dtype=dtype, device=device)
        for (key, tensor), part in zip(group, block.split(sizes), strict=True):
            moved[key] = part.view(tensor.shape)
    return moved, transferred, copies
