"""Device placement and precision for frozen policy forwards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import platform
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from manabot.backends import resolve
from manabot.infra.config import BF16_MIN_HIDDEN_DIM, cuda_bf16_model_supported
from manabot.infra.profiler import ForwardProfiler
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import BackendPolicy
from manabot.sim.registration import EvalPrecision, etude_compute_class

if TYPE_CHECKING:
    from manabot.infra.config import ModelConfig

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")
Logits = Callable[[Prepared[np.ndarray]], np.ndarray]
Evaluation = Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray]]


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

    from manabot.backends.torch import placement

    return placement.device_available(device)


def cuda_total_memory_bytes() -> int:
    """Return the total capacity of the evaluation workers' CUDA device."""
    from manabot.backends.torch import placement

    return placement.cuda_total_memory_bytes()


def select_device(
    device: EvalTarget | None = None,
    *,
    etude_device: str | None = None,
    preferred: tuple[EvalTarget, ...] = EVAL_DEVICES,
    scene: bool = False,
) -> EvalTarget:
    """Use the requested device, the environment override, or the first available."""
    source = "--device" if device is not None else "MANABOT_EVAL_DEVICE"
    eligible = tuple(target for target in preferred if target != "mlx" or not scene)
    requested = device
    if requested is None and etude_device is None:
        requested = os.environ.get("MANABOT_EVAL_DEVICE")
    if not requested:
        source = "ETUDE_EVAL_DEVICE"
        requested = etude_device or os.environ.get(source)
        if not requested:
            return next(target for target in eligible if device_available(target))
        if requested == "metal":
            if "mlx" in eligible and mlx_available():
                requested = "mlx"
            elif "mps" in eligible and (not scene or device_available("mps")):
                requested = "mps"
            else:
                requested = "cpu"
        elif requested not in ("cuda", "cpu"):
            raise ValueError(
                f"unknown {source} {requested!r}; expected one of: metal, cuda, cpu"
            )
    if requested not in EVAL_DEVICES:
        accepted = ", ".join(EVAL_DEVICES)
        raise ValueError(f"unknown {source} {requested!r}; expected one of: {accepted}")
    target = cast(EvalTarget, requested)
    if scene and target == "mlx":
        raise ValueError("Scene checkpoints require Torch and cannot use MLX")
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
    if device == "mlx":
        return "bf16" if model.hidden_dim >= BF16_MIN_HIDDEN_DIM else "float32"
    # The measured L4 padded SDPA kernel needs 8-aligned head widths.
    if device == "cuda" and cuda_bf16_model_supported(model):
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

    from manabot.backends.torch import placement

    return placement.bf16_unavailable_reason(device)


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


def clear_backend_cache(device: EvalTarget) -> None:
    """Release unused allocator memory after a resident policy is evicted."""
    if device == "mlx":
        resolve("mlx").clear_allocator_cache()
    elif device in ("cuda", "mps"):
        from manabot.backends.torch import placement

        placement.clear_cache(device)


@dataclass(frozen=True)
class PolicyEvaluator:
    """An admitted policy and its precision-specific host forward."""

    policy: BackendPolicy
    logits: Logits
    evaluate_batch: Evaluation

    def __call__(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        return np.where(batch.legal, self.logits(batch), -np.inf)

    def forward(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        logits, values = self.evaluate_batch(batch)
        if not np.isfinite(values).all():
            raise ValueError("Policy returned a nonfinite value estimate.")
        if self.policy.value_semantic == "signed_outcome":
            # A regressed scalar may overshoot its signed outcome targets.
            values = values.clip(-1, 1)
        return logits, values


def load_evaluator(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision,
    *,
    device: EvalTarget,
    profiler: ForwardProfiler | None = None,
    bucketed_shapes: bool = False,
    live_tokens: bool = False,
) -> PolicyEvaluator:
    """Return masked host logits and critic values in one precision-aware forward."""
    validate_eval_precision(device, precision)
    if device == "mlx":
        backend = resolve(
            "mlx", precision="bfloat16" if precision == "bf16" else "float32"
        )
        model, _ = backend.load_policy(path)
        model.to("gpu")
        model.prepare_inference()
        logits = model.evaluate_logits
        forward = model.evaluate
    else:
        from manabot.backends.torch import placement

        model, logits, forward = placement.load_forward(
            path,
            precision,
            device,
            profiler=profiler,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
        )

    def evaluate(batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if profiler is None or not profiler.enabled:
            scores, values = forward(batch)
            return np.where(batch.legal, scores, -np.inf), values
        with profiler.track("forward"):
            scores, values = forward(batch)
            with profiler.track("mask"):
                masked = np.where(batch.legal, scores, -np.inf)
            return masked, values

    return PolicyEvaluator(model, logits, evaluate)
