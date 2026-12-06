"""Torch device capabilities and precision-specific frozen forwards."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
import torch

from manabot.backends.torch.compile import compilation_allowed
from manabot.backends.torch.precision import (
    apply_matmul_precision,
    forward_precision,
    validate_precision,
)
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.inference import HostForward
from manabot.policy.prepare import Prepared
from manabot.sim.registration import EvalPrecision

if TYPE_CHECKING:
    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.scene_policy import ScenePolicy


def device_available(device: Literal["cuda", "mps"]) -> bool:
    return (
        torch.cuda.is_available()
        if device == "cuda"
        else torch.backends.mps.is_available()
    )


def cuda_total_memory_bytes() -> int:
    return torch.cuda.get_device_properties(0).total_memory


def bf16_unavailable_reason(device: Literal["cuda", "mps"]) -> str | None:
    if device == "cuda":
        return (
            None
            if torch.cuda.is_bf16_supported()
            else "precision bf16 is not supported on this CUDA device"
        )
    if not torch.backends.mps.is_available():
        return "precision bf16 on MPS requires an available MPS device"
    if not torch.backends.mps.is_macos_or_newer(14, 0):
        return "precision bf16 on MPS requires macOS 14.0 or newer"
    return None


def clear_cache(device: Literal["cuda", "mps"]) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
    else:
        torch.mps.empty_cache()


@contextmanager
def torch_forward_context(
    precision: EvalPrecision, device: torch.device
) -> Iterator[None]:
    if device.type == "cuda":
        apply_matmul_precision(precision)
    with torch.inference_mode(), forward_precision(precision, device):
        yield


def _load_placed_policy(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device: torch.device,
) -> ActorCritic | ScenePolicy:
    from manabot.backends.torch.checkpoint import BACKEND

    validate_precision(precision, device)
    if precision == "bf16" and device.type == "mps":
        if reason := bf16_unavailable_reason("mps"):
            raise ValueError(reason)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, _ = BACKEND.load_policy(path)
    return model.to(device).eval()


def load_torch_policy(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device: torch.device,
) -> ActorCritic:
    """Load a v11 policy and cache its catalog at the declared precision."""
    from manabot.backends.torch.policy import ActorCritic

    model = _load_placed_policy(path, precision, device)
    if not isinstance(model, ActorCritic):
        raise ValueError("This forward requires a v11 checkpoint.")
    with torch_forward_context(precision, device):
        model.cache_programs()
    return model


@overload
def load_forward(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
    *,
    scene: Literal[False] = False,
    compiled: bool = False,
    profiler: Profiler,
    metrics: ForwardMetrics | None,
) -> tuple[ActorCritic, HostForward]: ...


@overload
def load_forward(
    path: Path,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
    *,
    scene: Literal[True],
    profiler: Profiler,
    metrics: ForwardMetrics | None,
) -> tuple[ScenePolicy, HostForward]: ...


def load_forward(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
    *,
    scene: bool = False,
    compiled: bool = False,
    profiler: Profiler,
    metrics: ForwardMetrics | None,
) -> tuple[ActorCritic | ScenePolicy, HostForward]:
    """Place a frozen policy and return its host forward.

    `compiled` routes a CUDA ActorCritic through `torch.compile` and the
    shared compile cache (`manabot.backends.torch.compile`), as training does.
    """
    from manabot.backends.torch import policy
    from manabot.backends.torch.arrays import to_numpy, transfer
    from manabot.backends.torch.scene_policy import ScenePolicy

    device = torch.device(device_name)
    if scene:
        model = _load_placed_policy(path, precision, device)
        if not isinstance(model, ScenePolicy):
            raise ValueError("This forward requires a Scene checkpoint.")
        distributions = model.scene_inference().forward_distribution

        def predictions(
            batch: Prepared[torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            logits, critic = distributions(batch)
            return logits, critic[:, 0]
    else:
        model = load_torch_policy(path, precision, device)
        model._compile_forward = (
            compiled and device.type == "cuda" and compilation_allowed()
        )
        distributions = model.forward_distribution
        predictions = model

    # Frozen weights and module modes belong to this resource.
    def run(
        batch: Prepared[np.ndarray], values: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        synchronize = profiler.enabled and device.type == "cuda"
        if synchronize and metrics is not None:
            start, copied, dispatched = (
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            )
            start.record()
        else:
            start = copied = dispatched = None
        if device.type == "cuda":
            apply_matmul_precision(precision)
        with torch.inference_mode():
            with profiler.track("transfer"):
                device_batch, nbytes, ncopies = transfer(batch, device)
            if copied is not None:
                copied.record()
            logits, critic = policy.forward_inference(
                predictions if values else distributions,
                device_batch,
                precision,
                device,
                profiler,
            )
            if dispatched is not None:
                dispatched.record()
            if synchronize:
                with profiler.track("sync"):
                    torch.cuda.synchronize(device)
            with profiler.track("readback"):
                scores = to_numpy(logits.float())
                host_critic = to_numpy(critic) if values else None
        if metrics is not None:
            metrics.transfer_bytes += nbytes
            metrics.transfer_copies += ncopies
            if start is not None and copied is not None and dispatched is not None:
                metrics.cuda_transfer_seconds += start.elapsed_time(copied) / 1000.0
                metrics.cuda_model_seconds += copied.elapsed_time(dispatched) / 1000.0
                metrics.cuda_total_seconds += start.elapsed_time(dispatched) / 1000.0
        return scores, host_critic

    return model, run
