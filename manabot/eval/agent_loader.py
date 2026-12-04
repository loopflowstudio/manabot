"""Load synchronous host forwards for registered checkpoint seats."""

from etude.checkpoints import CheckpointRef

from manabot.backends.inference import (
    EVAL_DEVICES as EVAL_DEVICES,
    EvalTarget as EvalTarget,
    Logits as Logits,
    bf16_supported as bf16_supported,
    clear_backend_cache as clear_backend_cache,
    cuda_total_memory_bytes as cuda_total_memory_bytes,
    device_available as device_available,
    load_evaluator,
    mlx_available as mlx_available,
    recommended_eval_precision as recommended_eval_precision,
    resolve_eval_precision as resolve_eval_precision,
    select_device as select_device,
    validate_eval_precision as validate_eval_precision,
)
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.inference import InferenceProfile, PolicyEvaluator
from manabot.sim.registration import EvalPrecision


def load_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
    profile: InferenceProfile = InferenceProfile.PADDED,
    profiler: Profiler | None = None,
    metrics: ForwardMetrics | None = None,
) -> PolicyEvaluator:
    return load_evaluator(
        checkpoint.path,
        precision,
        device=select_device(device),
        profile=profile,
        profiler=profiler,
        metrics=metrics,
    )
