"""Device placement and precision for frozen policy forwards."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from typing import TYPE_CHECKING, cast

from manabot.backends import resolve
from manabot.infra.config import (
    BF16_MIN_HIDDEN_DIM,
    ModelConfig,
    cuda_bf16_model_supported,
)
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.checkpoint import (
    NotAContainer,
    PolicyCheckpoint,
    read_container,
    read_metadata,
)
from manabot.policy.inference import (
    EvalTarget as EvalTarget,
    InferenceExecution,
    InferenceLayout,
    PolicyEvaluator,
    PolicyRows,
    ScenePolicy,
    V11Policy,
    checkpoint_projection,
)
from manabot.scene.checkpoint import read_scene_checkpoint, scene_family
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneRows
from manabot.sim.registration import EvalPrecision, etude_compute_class

if TYPE_CHECKING:
    import numpy as np

    from manabot.policy.prepare import Prepared

EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")


# Declared here so checkpoint admission works without either framework.
MLX_MODEL_FIELDS = frozenset(
    {
        "attention_exclusive",
        "attention_feedforward_dim",
        "attention_layers",
        "attention_on",
        "attention_qk_norm",
        "attention_qk_norm_scale",
        "belief_card_vocab_size",
        "belief_count_buckets",
        "belief_hidden_zone_vocab_size",
        "belief_owner_role_vocab_size",
        "decision_memory",
        "decision_memory_gate_scale",
        "decision_memory_summaries",
        "definition_names",
        "focus_film",
        "hidden_dim",
        "num_attention_heads",
        "policy_film",
        "recent_events",
        "record_vocabulary",
        "stream_norm",
        "value_aggregation",
        "value_kind",
        "world",
    }
)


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
    checkpoints: tuple[Path, ...] = (),
) -> EvalTarget:
    """Honor device overrides and choose an available device for the checkpoints."""
    source = "--device" if device is not None else "MANABOT_EVAL_DEVICE"
    requested = device
    if requested is None and etude_device is None:
        requested = os.environ.get("MANABOT_EVAL_DEVICE")
    if not requested:
        source = "ETUDE_EVAL_DEVICE"
        requested = etude_device or os.environ.get(source)
        if not requested or requested == "metal":
            candidates = preferred
            if requested == "metal":
                # Etude's Metal lane prefers MLX, then MPS, with CPU as fallback.
                candidates = tuple(d for d in ("mlx", "mps") if d in preferred) + (
                    "cpu",
                )
            return next(
                target
                for target in candidates
                if device_available(target)
                and (target != "mlx" or _mlx_unavailable_reason(checkpoints) is None)
            )
        if requested not in ("cuda", "cpu"):
            raise ValueError(
                f"unknown {source} {requested!r}; expected one of: metal, cuda, cpu"
            )
    if requested not in EVAL_DEVICES:
        accepted = ", ".join(EVAL_DEVICES)
        raise ValueError(f"unknown {source} {requested!r}; expected one of: {accepted}")
    target = cast(EvalTarget, requested)
    if target == "mlx" and (reason := _mlx_unavailable_reason(checkpoints)):
        raise ValueError(reason)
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


def recommended_eval_precision(
    device: EvalTarget, model: ModelConfig | SceneConfig
) -> EvalPrecision:
    """Choose precision from device family and model shape, independent of this host."""
    if device == "mlx":
        width = model.width if isinstance(model, SceneConfig) else model.hidden_dim
        return "bf16" if width >= BF16_MIN_HIDDEN_DIM else "float32"
    # The measured L4 padded SDPA kernel needs 8-aligned head widths.
    if (
        device == "cuda"
        and isinstance(model, ModelConfig)
        and cuda_bf16_model_supported(model)
    ):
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


def resolve_eval_precision(
    device: EvalTarget, model: ModelConfig | SceneConfig
) -> EvalPrecision:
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


def _mlx_checkpoint_unavailable_reason(path: Path) -> str | None:
    """Check MLX support using the model config without importing a framework."""
    try:
        record = read_metadata(path)
    except NotAContainer:
        return "MLX requires a portable policy checkpoint"
    if scene_family(record):
        return None
    config = ModelConfig.from_checkpoint(record["hypers"]["agent_hypers"])
    for name, field in ModelConfig.model_fields.items():
        if name not in MLX_MODEL_FIELDS and getattr(config, name) != field.get_default(
            call_default_factory=True
        ):
            return f"MLX cannot score this checkpoint: unsupported ModelConfig field {name!r}"
    return None


def _mlx_unavailable_reason(checkpoints: tuple[Path, ...]) -> str | None:
    for path in checkpoints:
        if reason := _mlx_checkpoint_unavailable_reason(path):
            return reason
    return None


def load_evaluator(
    path: Path,
    precision: EvalPrecision | None,
    *,
    device: EvalTarget,
    layout: InferenceLayout | None = None,
    compiled: bool = True,
    profiler: Profiler | None = None,
    metrics: ForwardMetrics | None = None,
) -> PolicyEvaluator[V11Policy]:
    """Place an admitted policy and bind the execution choices for its lifetime.

    `compiled` runs the Torch forward through `torch.compile` and the shared
    compile cache, the same path as CUDA training. It applies on CUDA only;
    the execution records whether it took effect.
    """
    if precision is not None:
        validate_eval_precision(device, precision)
    if device == "mlx" and (reason := _mlx_checkpoint_unavailable_reason(path)):
        raise ValueError(reason)
    profiler = profiler if profiler is not None else Profiler(enabled=False)
    compiled = compiled and device == "cuda"

    if device == "mlx":
        checkpoint = read_container(path)
        precision = precision or resolve_eval_precision(device, checkpoint.model)
        backend = resolve(
            "mlx", precision="bfloat16" if precision == "bf16" else "float32"
        )
        model, _ = backend.load_policy(checkpoint)
        run = model.host_forward(profiler)
    else:
        from manabot.backends.torch import placement

        torch_checkpoint: Path | PolicyCheckpoint = path
        if precision is None:
            torch_checkpoint = resolve("torch").read_policy(str(path))
            precision = resolve_eval_precision(device, torch_checkpoint.model)
        model, run = placement.load_forward(
            torch_checkpoint,
            precision,
            device,
            compiled=compiled,
            profiler=profiler,
            metrics=metrics,
        )

    if layout is None:
        # Evaluators bind the one-row entry; no measurement yet favors
        # bucketed rows for batched evaluation off CUDA.
        layout = InferenceLayout.fastest(device, model.config.attention_on, rows=1)
    # The model reports whether compilation took effect (MANABOT_TORCH_COMPILE=0
    # turns a requested compile into an eager forward).
    compiled = bool(getattr(model, "_compile_forward", False))
    execution = InferenceExecution(
        "mlx" if device == "mlx" else "torch", device, precision, layout, compiled
    )
    project = checkpoint_projection(model._admission_spec(), layout=layout)
    return PolicyEvaluator(
        model,
        execution,
        project,
        run,
        profiler,
        metrics,
        model.config.belief_count_buckets == 0
        and model.value_semantic == "signed_outcome",
    )


def load_scene_evaluator(
    path: Path,
    precision: EvalPrecision | None,
    *,
    device: EvalTarget,
    profiler: Profiler | None = None,
    metrics: ForwardMetrics | None = None,
) -> PolicyEvaluator[ScenePolicy]:
    if precision is not None:
        validate_eval_precision(device, precision)
    checkpoint = read_scene_checkpoint(path, read_metadata(path))
    precision = precision or resolve_eval_precision(device, checkpoint.model)
    profiler = profiler if profiler is not None else Profiler(enabled=False)
    if device == "mlx":
        backend = resolve(
            "mlx", precision="bfloat16" if precision == "bf16" else "float32"
        )
        model, _ = backend.load_policy(checkpoint)
        run = model.host_forward(profiler)
    else:
        from manabot.backends.torch import placement

        model, run = placement.load_forward(
            checkpoint, precision, device, profiler=profiler, metrics=metrics
        )

    def project(rows: PolicyRows) -> Prepared[np.ndarray]:
        if not isinstance(rows, SceneRows):
            raise TypeError("Scene checkpoint requires Scene rows")
        return model.prepare(rows, inference=True)

    return PolicyEvaluator(
        model,
        InferenceExecution(
            "mlx" if device == "mlx" else "torch",
            device,
            precision,
            None,
            compiled=device == "mlx",
        ),
        project,
        run,
        profiler,
        metrics,
        # The checkpoint reader admits only observation-only signed outcomes.
        supports_search=True,
    )
