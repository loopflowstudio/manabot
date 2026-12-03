"""Load synchronous host forwards for registered checkpoint seats."""

from pathlib import Path

from etude.checkpoints import CheckpointRef
import numpy as np

from manabot.backends.inference import (
    EVAL_DEVICES as EVAL_DEVICES,
    EvalTarget as EvalTarget,
    Logits as Logits,
    PolicyEvaluator,
    bf16_supported as bf16_supported,
    clear_backend_cache as clear_backend_cache,
    cuda_total_memory_bytes as cuda_total_memory_bytes,
    device_available as device_available,
    load_evaluator,
    mlx_available as mlx_available,
    mlx_logits as mlx_logits,
    recommended_eval_precision as recommended_eval_precision,
    resolve_eval_precision as resolve_eval_precision,
    select_device as select_device,
    validate_eval_precision as validate_eval_precision,
)
from manabot.policy.prepare import Prepared
from manabot.sim.registration import EvalPrecision


def load_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
) -> Logits:
    if device is None:
        device = select_device()
    path = Path(checkpoint.path)
    if device == "mlx":
        logits = mlx_logits(path, precision)
    else:
        from manabot.backends.torch.placement import torch_logits

        validate_eval_precision(device, precision)
        logits = torch_logits(path, precision, device)

    def forward(batch: Prepared[np.ndarray]) -> np.ndarray:
        values = logits(batch)
        values[~batch.legal] = -np.inf
        return values

    return forward


def load_evaluator_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
) -> PolicyEvaluator:
    return load_evaluator(
        Path(checkpoint.path), precision, device=select_device(device)
    )
