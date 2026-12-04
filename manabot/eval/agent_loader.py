"""Select the evaluation device and load synchronous masked policy logits.

A forward accepts host Prepared rows and returns float32 logits of shape
[batch, actions]. Each evaluation worker owns its loaded policies.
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
from manabot.infra.config import (
    BF16_MIN_HIDDEN_DIM,
    ModelConfig,
    cuda_bf16_model_supported,
)
from manabot.policy.checkpoint import read_metadata
from manabot.policy.prepare import Prepared
from manabot.scene.checkpoint import scene_family
from manabot.sim.registration import EvalPrecision, etude_compute_class

if TYPE_CHECKING:
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.scene_policy import ScenePolicy

EvalTarget = Literal["cuda", "mlx", "mps", "cpu"]
EVAL_DEVICES: tuple[EvalTarget, ...] = ("cuda", "mlx", "mps", "cpu")
Logits = Callable[[Prepared[np.ndarray]], np.ndarray]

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

    import torch

    if device == "cuda":
        return torch.cuda.is_available()
    return torch.backends.mps.is_available()


def cuda_total_memory_bytes() -> int:
    """Return the total capacity of the evaluation workers' CUDA device."""
    import torch

    return torch.cuda.get_device_properties(0).total_memory


def select_device(
    device: EvalTarget | None = None,
    *,
    etude_device: str | None = None,
    checkpoints: tuple[Path, ...] = (),
) -> EvalTarget:
    """Honor device overrides and select a backend that can score the checkpoints."""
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
                for target in EVAL_DEVICES
                if device_available(target)
                and (target != "mlx" or _mlx_unavailable_reason(checkpoints) is None)
            )
        if requested == "metal":
            if device_available("mlx") and _mlx_unavailable_reason(checkpoints) is None:
                return "mlx"
            return "mps" if device_available("mps") else "cpu"
        elif requested not in ("cuda", "cpu"):
            raise ValueError(
                f"unknown {source} {requested!r}; expected one of: metal, cuda, cpu"
            )
    if requested not in EVAL_DEVICES:
        accepted = ", ".join(EVAL_DEVICES)
        raise ValueError(f"unknown {source} {requested!r}; expected one of: {accepted}")
    target = cast(EvalTarget, requested)
    if target == "mlx":
        reason = _mlx_unavailable_reason(checkpoints)
        if reason is not None:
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


def _mlx_checkpoint_unavailable_reason(path: Path) -> str | None:
    """Determine whether MLX implements the checkpoint's model from its header."""
    record = read_metadata(path)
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
        reason = _mlx_checkpoint_unavailable_reason(path)
        if reason is not None:
            return reason
    return None


def mlx_logits(path: Path, precision: EvalPrecision) -> Logits:
    validate_eval_precision("mlx", precision)
    reason = _mlx_checkpoint_unavailable_reason(path)
    if reason is not None:
        raise ValueError(reason)
    backend = resolve("mlx", precision="bfloat16" if precision == "bf16" else "float32")
    model, _ = backend.load_policy(path)
    model.to("gpu")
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
) -> ActorCritic | ScenePolicy:
    """Load evaluation weights and initialize the v11 catalog at their precision."""
    import torch

    from manabot.backends.torch.checkpoint import TorchBackend
    from manabot.backends.torch.policy import ActorCritic

    validate_eval_precision(cast(EvalTarget, device.type), precision)

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, _ = TorchBackend.load_policy(path)
    model.to(device).eval()
    if isinstance(model, ActorCritic):
        # Reuse the local and R2 Inductor caches for CUDA v11 evaluation.
        model._compile_forward = device.type == "cuda"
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
    from manabot.backends.torch.scene_policy import ScenePolicy

    device = torch.device(device_name)
    model = load_torch_policy(path, precision, device)
    score = (
        model.scene_inference().forward_distribution
        if isinstance(model, ScenePolicy)
        else model
    )

    def logits(batch: Prepared[np.ndarray]) -> np.ndarray:
        with torch_forward_context(precision, device):
            scores, _ = score(on_device(batch, device))
        return scores.float().cpu().numpy()

    return logits


def load_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
) -> Logits:
    path = Path(checkpoint.path)
    if device is None:
        device = select_device(checkpoints=(path,))
    logits = (
        mlx_logits(path, precision)
        if device == "mlx"
        else torch_logits(path, precision, device)
    )

    def forward(batch: Prepared[np.ndarray]) -> np.ndarray:
        values = logits(batch)
        values[~batch.legal] = -np.inf
        return values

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
