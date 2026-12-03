"""Torch device capabilities and precision-specific frozen forwards."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from manabot.backends.torch.precision import (
    apply_matmul_precision,
    forward_precision,
    validate_precision,
)
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.prepare import Prepared
from manabot.sim.registration import EvalPrecision

if TYPE_CHECKING:
    from manabot.backends.torch.policy import ActorCritic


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


def load_torch_policy(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device: torch.device,
    *,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> ActorCritic:
    """Load the evaluation policy and cache its catalog at the declared precision."""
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
    model.to(device).eval()
    with torch_forward_context(precision, device):
        model.cache_programs()
    return model


def load_forward(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
    *,
    profiler: Profiler | None = None,
    metrics: ForwardMetrics | None = None,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> tuple[
    ActorCritic,
    Callable[[Prepared[np.ndarray]], np.ndarray],
    Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray]],
]:
    from manabot.backends.torch.arrays import on_device, to_numpy, transfer

    device = torch.device(device_name)
    model = load_torch_policy(
        path,
        precision,
        device,
        bucketed_shapes=bucketed_shapes,
        live_tokens=live_tokens,
    )

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = model(on_device(batch, device))
        return scores.float().cpu().numpy()

    def evaluate(batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if profiler is None or not profiler.enabled:
            with torch_forward_context(precision, device):
                return model.evaluate(batch)
        with torch_forward_context(precision, device):
            modes = [(module, module.training) for module in model.modules()]
            model.eval()
            try:
                is_cuda = device.type == "cuda"
                ev_start = ev_transfer = ev_model = None
                if is_cuda and metrics is not None:
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_transfer = torch.cuda.Event(enable_timing=True)
                    ev_model = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                with profiler.track("transfer"):
                    device_batch, nbytes, ncopies = transfer(batch, device)
                if ev_transfer is not None:
                    ev_transfer.record()
                with profiler.track("model"):
                    scores_t, values_t = model(device_batch)
                if ev_model is not None:
                    ev_model.record()
                if is_cuda:
                    with profiler.track("sync"):
                        torch.cuda.synchronize(device)
                with profiler.track("readback"):
                    scores, values = to_numpy(scores_t), to_numpy(values_t)
                if metrics is not None:
                    metrics.calls += 1
                    metrics.rows += batch.batch
                    metrics.transfer_bytes += nbytes
                    metrics.transfer_copies += ncopies
                    if (
                        ev_start is not None
                        and ev_transfer is not None
                        and ev_model is not None
                    ):
                        metrics.cuda_transfer_seconds += (
                            ev_start.elapsed_time(ev_transfer) / 1000.0
                        )
                        metrics.cuda_model_seconds += (
                            ev_transfer.elapsed_time(ev_model) / 1000.0
                        )
                        metrics.cuda_total_seconds += (
                            ev_start.elapsed_time(ev_model) / 1000.0
                        )
                return scores, values
            finally:
                for module, training in modes:
                    module.training = training

    return model, logits, evaluate
