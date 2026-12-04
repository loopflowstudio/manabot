"""Device placement and precision for frozen policy forwards."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import platform
from typing import Literal, Protocol, cast

import numpy as np

from manabot.backends import resolve
from manabot.env.observation import ObservationSpace
from manabot.infra.config import (
    BF16_MIN_HIDDEN_DIM,
    ModelConfig,
    cuda_bf16_model_supported,
)
from manabot.infra.profiler import ForwardProfiler
from manabot.policy.checkpoint import NotAContainer, PolicyCheckpoint, read_metadata
from manabot.policy.prepare import Prepared
from manabot.policy.spans import PolicyObservation
from manabot.scene.checkpoint import scene_family
from manabot.sim.registration import EvalPrecision, etude_compute_class

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")
Logits = Callable[[Prepared[np.ndarray]], np.ndarray]
Evaluation = Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray]]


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
        if not requested:
            return next(
                target
                for target in preferred
                if device_available(target)
                and (target != "mlx" or _mlx_unavailable_reason(checkpoints) is None)
            )
        if requested == "metal":
            if (
                "mlx" in preferred
                and device_available("mlx")
                and _mlx_unavailable_reason(checkpoints) is None
            ):
                return "mlx"
            if "mps" in preferred and device_available("mps"):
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


def _mlx_checkpoint_unavailable_reason(path: Path | PolicyCheckpoint) -> str | None:
    """Check MLX support using the model config without importing a framework."""
    if isinstance(path, PolicyCheckpoint):
        config = path.model
    else:
        try:
            record = read_metadata(path)
        except NotAContainer:
            return "MLX requires a portable policy checkpoint"
        if scene_family(record):
            return "Scene checkpoints require Torch and cannot use MLX"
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


class EvaluationPolicy(Protocol):
    observation_space: ObservationSpace
    value_semantic: Literal["signed_outcome", "win_logit"] | None

    @property
    def config(self) -> ModelConfig: ...

    def prepare(
        self, obs: PolicyObservation, *, inference: bool = False
    ) -> Prepared[np.ndarray]: ...

    def clear_cache(self) -> None: ...


@dataclass(frozen=True)
class PolicyEvaluator:
    """An admitted policy and its precision-specific host forward."""

    policy: EvaluationPolicy
    logits: Logits
    evaluate_batch: Evaluation
    profiler: ForwardProfiler | None = None

    def __call__(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        return np.where(batch.legal, self.logits(batch), -np.inf)

    def forward(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        profiler = self.profiler
        with profiler.track("forward") if profiler else nullcontext():
            scores, values = self.evaluate_batch(batch)
            with profiler.track("mask") if profiler else nullcontext():
                logits = np.where(batch.legal, scores, -np.inf)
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
    compile_forward: bool = False,
) -> PolicyEvaluator:
    """Return masked host logits and critic values in one precision-aware forward."""
    validate_eval_precision(device, precision)
    if device == "mlx":
        if reason := _mlx_checkpoint_unavailable_reason(path):
            raise ValueError(reason)
        backend = resolve(
            "mlx", precision="bfloat16" if precision == "bf16" else "float32"
        )
        mlx_policy, _ = backend.load_policy(path)
        mlx_policy.to("gpu")
        mlx_policy.prepare_inference()
        model: EvaluationPolicy = mlx_policy
        logits = mlx_policy.evaluate_logits
        forward = mlx_policy.evaluate
    else:
        from manabot.backends.torch import placement

        model, logits, forward = placement.load_forward(
            path,
            precision,
            device,
            profiler=profiler,
            bucketed_shapes=bucketed_shapes,
            live_tokens=live_tokens,
            compile_forward=compile_forward,
        )

    return PolicyEvaluator(model, logits, forward, profiler)
