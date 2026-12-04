"""Shared CUDA matmul settings and policy-forward autocast.

BF16 applies to the forward pass. Callers read outputs and accumulate learning
terms in float32, and weights and optimizer state keep their original dtype.
"""

from contextlib import AbstractContextManager, nullcontext

import torch

# The process's switches before any stage set them. float32 keeps them, so float32
# runs train exactly as before these options existed (cuDNN's default allows TF32).
_PROCESS_TF32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


def apply_matmul_precision(precision: str) -> None:
    """Set the TF32 switches a stage runs under: on for tf32, else the process's own."""
    matmul, cudnn = (True, True) if precision == "tf32" else _PROCESS_TF32
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


def validate_precision(precision: str, device: torch.device) -> None:
    if precision not in ("float32", "tf32", "bf16"):
        raise ValueError(f"unsupported Torch precision: {precision!r}")
    if precision == "tf32" and device.type != "cuda":
        raise ValueError("precision tf32 requires CUDA")
    if precision == "bf16":
        if device.type not in {"cuda", "mps"}:
            raise ValueError("precision bf16 requires CUDA or MPS")
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("precision bf16 is not supported on this CUDA device")


def forward_precision(
    precision: str, device: torch.device
) -> AbstractContextManager[object]:
    """The context one policy forward runs in: bf16 autocast on `device`
    (CUDA or MPS), else nothing."""
    validate_precision(precision, device)
    if precision != "bf16":
        return nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16)
