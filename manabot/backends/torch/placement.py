"""Torch device capabilities and precision-specific frozen forwards."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from manabot.backends.torch.precision import (
    forward_precision,
    matmul_precision,
    validate_precision,
)
from manabot.infra.profiler import ForwardMetrics, ForwardProfiler
from manabot.policy.checkpoint import PolicyCheckpoint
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
    stage = (
        matmul_precision(precision, device) if device.type == "cuda" else nullcontext()
    )
    with stage, torch.inference_mode(), forward_precision(precision, device):
        yield


def _load_placed_policy(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device: torch.device,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> ActorCritic | ScenePolicy:
    from manabot.backends.torch.checkpoint import BACKEND

    validate_precision(precision, device)
    if precision == "bf16" and device.type == "mps":
        if reason := bf16_unavailable_reason("mps"):
            raise ValueError(reason)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, _ = BACKEND.load_policy(
        path,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens and device.type == "cuda",
    )
    return model.to(device).eval()


def load_torch_policy(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device: torch.device,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> ActorCritic:
    """Load a v11 policy and cache its catalog at the declared precision."""
    from manabot.backends.torch.policy import ActorCritic

    model = _load_placed_policy(
        path,
        precision,
        device,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )
    if not isinstance(model, ActorCritic):
        raise ValueError("This forward requires a v11 checkpoint.")
    with torch_forward_context(precision, device):
        model.cache_programs()
    return model


def load_scene_logits(
    path: Path, precision: EvalPrecision, device_name: Literal["cpu", "cuda", "mps"]
) -> Callable[[Prepared[np.ndarray]], np.ndarray]:
    from manabot.backends.torch.arrays import on_device, to_numpy
    from manabot.backends.torch.scene_policy import ScenePolicy

    device = torch.device(device_name)
    model = _load_placed_policy(path, precision, device)
    if not isinstance(model, ScenePolicy):
        raise ValueError("This forward requires a Scene checkpoint.")
    inference = model.scene_inference()

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = inference.forward_distribution(on_device(batch, device))
        return np.where(batch.legal, to_numpy(scores), -np.inf)

    return logits


def load_forward(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
    *,
    profiler: ForwardProfiler | None = None,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
    compile_forward: bool = False,
) -> tuple[
    ActorCritic,
    Callable[[Prepared[np.ndarray]], np.ndarray],
    Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray]],
]:
    from manabot.backends.torch.arrays import on_device, to_numpy, transfer
    from manabot.backends.torch.policy import evaluation_mode

    device = torch.device(device_name)
    model = load_torch_policy(
        path,
        precision,
        device,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )
    model._compile_forward = compile_forward and device.type == "cuda"

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = model(on_device(batch, device))
        return scores.float().cpu().numpy()

    def evaluate(batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        with torch_forward_context(precision, device):
            if profiler is None or not profiler.enabled:
                return model.evaluate(batch)
            with evaluation_mode(model):
                return profiled_forward(batch, profiler)

    def profiled_forward(
        batch: Prepared[np.ndarray], profile: ForwardProfiler
    ) -> tuple[np.ndarray, np.ndarray]:
        if profile.device_totals is None:
            profile.device_totals = ForwardMetrics()
        totals = profile.device_totals
        if device.type == "cuda":
            start, transferred, computed = (
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            )
            start.record()
        with profile.track("transfer"):
            device_batch, nbytes, copies = transfer(batch, device)
        if device.type == "cuda":
            transferred.record()
        with profile.track("model"):
            scores, values = model(device_batch)
        if device.type == "cuda":
            computed.record()
            with profile.track("sync"):
                torch.cuda.synchronize(device)
            totals.cuda_transfer_seconds += start.elapsed_time(transferred) / 1000
            totals.cuda_model_seconds += transferred.elapsed_time(computed) / 1000
            totals.cuda_total_seconds += start.elapsed_time(computed) / 1000
        totals.transfer_bytes += nbytes
        totals.transfer_copies += copies
        with profile.track("readback"):
            return to_numpy(scores), to_numpy(values)

    return model, logits, evaluate
