"""Etude's model-loading entry point, selecting the framework and device.

Device order is cuda -> mlx -> mps -> cpu, overridable by MANABOT_EVAL_DEVICE.
Precision is declared explicitly (`load`, `load_tf32`, `load_bf16`) because it
alters logits and compute identity. Each returned forward accepts Prepared
batches of any positive batch size and returns float32 masked logits of shape
[batch, A] in input order. Etude owns lifetime, residency, request batching
and process allocation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import platform
from typing import TYPE_CHECKING, Literal, cast

from etude.checkpoints import CheckpointRef
import numpy as np

from manabot.backends import resolve
from manabot.infra.config import BF16_MIN_HIDDEN_DIM, has_aligned_head_width
from manabot.policy.batching import concatenate
from manabot.policy.prepare import Prepared
from manabot.sim.registration import EvalPrecision, etude_compute_class

if TYPE_CHECKING:
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.infra.config import ModelConfig

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")
Logits = Callable[[Prepared[np.ndarray]], np.ndarray]


def mlx_available() -> bool:
    """Check for the optional MLX extra and usable Metal on Apple Silicon."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        return resolve("mlx").gpu_available()
    except (ImportError, RuntimeError):
        return False


def device_available(device: EvalTarget) -> bool:
    if device == "cpu":
        return True
    if device == "mlx":
        return mlx_available()

    if device == "cuda" and platform.system() == "Darwin":
        return False

    import torch

    if device == "cuda":
        return torch.cuda.is_available()
    return torch.backends.mps.is_available()


def cuda_total_memory_bytes() -> int:
    """Return the total capacity of the evaluation workers' CUDA device."""
    import torch

    return torch.cuda.get_device_properties(0).total_memory


def select_device(device: EvalTarget | None = None) -> EvalTarget:
    """Use the requested device, the environment override, or the first available."""
    source = "--device" if device is not None else "MANABOT_EVAL_DEVICE"
    requested = device or os.environ.get("MANABOT_EVAL_DEVICE")
    if not requested:
        return next(target for target in EVAL_DEVICES if device_available(target))
    if requested not in EVAL_DEVICES:
        accepted = ", ".join(EVAL_DEVICES)
        raise ValueError(f"unknown {source} {requested!r}; expected one of: {accepted}")
    target = cast(EvalTarget, requested)
    if not device_available(target):
        extra = (
            " (requires Apple Silicon and uv sync --extra mlx)"
            if target == "mlx"
            else ""
        )
        raise ValueError(
            f"{source}={target!r} requested, but {target.upper()} is unavailable{extra}"
        )
    return target


def recommended_eval_precision(device: EvalTarget, model: ModelConfig) -> EvalPrecision:
    """Choose precision from device family and model shape, independent of this host."""
    if model.hidden_dim < BF16_MIN_HIDDEN_DIM:
        return "float32"
    if device == "mlx":
        return "bf16"
    # The measured L4 padded SDPA kernel needs 8-aligned head widths.
    if device == "cuda" and model.attention_on and has_aligned_head_width(model):
        return "bf16"
    return "float32"


def bf16_unavailable_reason(device: EvalTarget) -> str | None:
    """Explain why this host cannot run the requested bfloat16 forward."""
    if device == "mlx":
        return (
            None
            if mlx_available()
            else "precision bf16 requires MLX with Metal support"
        )
    if device == "cpu":
        return "precision bf16 requires CUDA, MLX, or MPS"

    import torch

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


def bf16_supported(device: EvalTarget) -> bool:
    """Check bfloat16 support on the host where the forward will run."""
    return bf16_unavailable_reason(device) is None


def resolve_eval_precision(device: EvalTarget, model: ModelConfig) -> EvalPrecision:
    """Select the recommended precision if available on this host."""
    precision = recommended_eval_precision(device, model)
    if precision == "bf16" and not bf16_supported(device):
        return "float32"
    return precision


def validate_eval_precision(device: EvalTarget, precision: EvalPrecision) -> None:
    """Reject unknown precisions and precisions the evaluation device cannot run."""
    etude_compute_class(precision)
    if precision == "tf32" and device != "cuda":
        raise ValueError("precision tf32 requires CUDA")
    if precision == "bf16":
        reason = bf16_unavailable_reason(device)
        if reason is not None:
            raise ValueError(reason)


def mlx_logits(path: Path, precision: EvalPrecision) -> Logits:
    validate_eval_precision("mlx", precision)
    backend = resolve("mlx", precision="bfloat16" if precision == "bf16" else "float32")
    model, _ = backend.load_policy(path)
    model.to("gpu").eval()
    model.prepare_inference()
    return model.evaluate_logits


@contextmanager
def torch_forward_context(
    precision: EvalPrecision, device: torch.device
) -> Iterator[None]:
    import torch

    from manabot.backends.torch.learner import apply_matmul_precision, forward_precision

    if device.type == "cuda":
        apply_matmul_precision(precision)
    with torch.inference_mode(), forward_precision(precision, device):
        yield


def load_torch_policy(
    path: Path,
    precision: EvalPrecision,
    device: torch.device,
) -> ActorCritic:
    """Load the padded evaluation policy and cache its catalog under the declared precision."""
    import torch

    from manabot.backends.torch.checkpoint import load_checkpoint

    validate_eval_precision(cast(EvalTarget, device.type), precision)

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, _ = load_checkpoint(str(path))
    model.to(device).eval()
    with torch_forward_context(precision, device):
        model.cache_programs()
    return model


def torch_logits(
    path: Path,
    precision: EvalPrecision,
    device_name: Literal["cuda", "mps", "cpu"],
) -> Logits:
    import torch

    from manabot.backends.torch.arrays import on_device

    device = torch.device(device_name)
    model = load_torch_policy(path, precision, device)

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = model(on_device(batch, device))
        return scores.float().cpu().numpy()

    return logits


def load_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
) -> Callable[[list[object]], list[object]]:
    if device is None:
        device = select_device()
    path = Path(checkpoint.path)
    logits = (
        mlx_logits(path, precision)
        if device == "mlx"
        else torch_logits(path, precision, device)
    )

    def forward(inputs: list[object]) -> list[object]:
        if not inputs:
            return []
        if any(not isinstance(row, Prepared) or row.batch < 1 for row in inputs):
            raise TypeError("Manabot inference takes nonempty host Prepared inputs")
        rows = cast(list[Prepared[np.ndarray]], inputs)
        batch = rows[0] if len(rows) == 1 else concatenate(rows)
        values = logits(batch)
        values[~batch.legal] = -np.inf
        found: list[object] = []
        offset = 0
        for row in rows:
            end = offset + row.batch
            found.append(values[offset:end].copy())
            offset = end
        return found

    return forward


def clear_backend_cache(device: EvalTarget) -> None:
    """Release unused allocator memory after a resident policy is evicted."""
    if device == "mlx":
        resolve("mlx").clear_allocator_cache()
    elif device in ("cuda", "mps"):
        import torch

        if device == "cuda":
            torch.cuda.empty_cache()
        else:
            torch.mps.empty_cache()


def load(checkpoint: CheckpointRef) -> Callable[[list[object]], list[object]]:
    """Load an Etude checkpoint under float32 precision."""
    return load_with_precision(checkpoint, "float32")


def load_tf32(checkpoint: CheckpointRef) -> Callable[[list[object]], list[object]]:
    """Load an Etude checkpoint under declared CUDA TF32 precision."""
    return load_with_precision(checkpoint, "tf32")


def load_bf16(checkpoint: CheckpointRef) -> Callable[[list[object]], list[object]]:
    """Load an Etude checkpoint under declared bfloat16 autocast precision."""
    return load_with_precision(checkpoint, "bf16")
