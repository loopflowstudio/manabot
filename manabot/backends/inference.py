"""Device placement and precision for frozen policy forwards."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from typing import TYPE_CHECKING, cast

from manabot.backends import resolve
from manabot.infra.config import BF16_MIN_HIDDEN_DIM, cuda_bf16_model_supported
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.inference import (
    EvalTarget as EvalTarget,
    InferenceExecution,
    InferenceProfile,
    Logits as Logits,
    PolicyEvaluator,
)
from manabot.policy.prepare import AttentionLayout, FactLayout
from manabot.sim.registration import EvalPrecision, etude_compute_class

if TYPE_CHECKING:
    from manabot.infra.config import ModelConfig

EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")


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
) -> EvalTarget:
    """Use the requested device, the environment override, or the first available."""
    source = "--device" if device is not None else "MANABOT_EVAL_DEVICE"
    requested = device
    if requested is None and etude_device is None:
        requested = os.environ.get("MANABOT_EVAL_DEVICE")
    if not requested:
        source = "ETUDE_EVAL_DEVICE"
        requested = etude_device or os.environ.get(source)
        if not requested:
            return next(target for target in preferred if device_available(target))
        if requested == "metal":
            metal_fallback = "mps" if "mps" in preferred else "cpu"
            requested = "mlx" if mlx_available() else metal_fallback
        elif requested not in ("cuda", "cpu"):
            raise ValueError(
                f"unknown {source} {requested!r}; expected one of: metal, cuda, cpu"
            )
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


def load_evaluator(
    path: Path | PolicyCheckpoint,
    precision: EvalPrecision | None,
    *,
    device: EvalTarget,
    profile: InferenceProfile,
    profiler: Profiler | None = None,
    metrics: ForwardMetrics | None = None,
) -> PolicyEvaluator:
    """Place an admitted policy and bind the execution choices for its lifetime."""
    if precision is None:
        if isinstance(path, Path):
            path = resolve("torch").read_policy(str(path))
        precision = resolve_eval_precision(device, path.model)
    validate_eval_precision(device, precision)
    if (profile.bucketed or profile.live_tokens) and device != "cuda":
        raise ValueError(f"inference profile {profile} requires CUDA")
    profiler = profiler if profiler is not None else Profiler(enabled=False)

    if device == "mlx":
        backend = resolve(
            "mlx", precision="bfloat16" if precision == "bf16" else "float32"
        )
        model, _ = backend.load_policy(path)
        model.to("gpu")
        model.prepare_inference()
        run = model.host_forward(profiler)
    else:
        from manabot.backends.torch import placement

        model, run = placement.load_forward(
            path, precision, device, profile=profile, profiler=profiler, metrics=metrics
        )

    attention: AttentionLayout = "padded"
    facts: FactLayout = "padded"
    if profile != InferenceProfile.ARENA:
        match device:
            case "cpu" | "mlx":
                if device == "mlx" or model.config.attention_on:
                    attention = "used_columns"
                facts = "used_columns"
            case "mps":
                if model.config.attention_on:
                    attention = "bucketed_columns"
                facts = "bucketed_live_rows"
            case "cuda" if profile.live_tokens and model.config.attention_on:
                attention = "live_tokens"

    execution = InferenceExecution(
        profile=profile,
        backend="mlx" if device == "mlx" else "torch",
        device=device,
        precision=precision,
        bucketed_shapes=profile.bucketed,
        attention=attention,
        facts=facts,
    )
    return PolicyEvaluator(model, execution, run, profiler, metrics)
