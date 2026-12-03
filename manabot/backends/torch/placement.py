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
) -> ActorCritic:
    """Load the padded evaluation policy and cache its catalog at the declared precision."""
    from manabot.backends.torch.checkpoint import BACKEND

    validate_precision(precision, device)
    if precision == "bf16" and device.type == "mps":
        if reason := bf16_unavailable_reason("mps"):
            raise ValueError(reason)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, _ = BACKEND.load_policy(path)
    model.to(device).eval()
    with torch_forward_context(precision, device):
        model.cache_programs()
    return model


def torch_logits(
    path: Path,
    precision: EvalPrecision,
    device_name: Literal["cuda", "mps", "cpu"],
) -> Callable[[Prepared[np.ndarray]], np.ndarray]:
    from manabot.backends.torch.arrays import on_device

    device = torch.device(device_name)
    model = load_torch_policy(path, precision, device)

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = model(on_device(batch, device))
        return scores.float().cpu().numpy()

    return logits


def load_forward(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    device_name: Literal["cpu", "cuda", "mps"],
) -> tuple[
    ActorCritic, Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray]]
]:
    device = torch.device(device_name)
    model = load_torch_policy(path, precision, device)

    def evaluate(batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        with torch_forward_context(precision, device):
            return model.evaluate(batch)

    return model, evaluate
