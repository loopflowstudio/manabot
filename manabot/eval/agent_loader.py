"""Load synchronous host forwards for registered checkpoint seats."""

from pathlib import Path

from etude.checkpoints import CheckpointRef

from manabot.backends.inference import (
    EVAL_DEVICES as EVAL_DEVICES,
    EvalTarget as EvalTarget,
    Logits as Logits,
    PolicyEvaluator as PolicyEvaluator,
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
from manabot.policy.checkpoint import NotAContainer, read_metadata
from manabot.scene.checkpoint import scene_family
from manabot.sim.registration import EvalPrecision


def checkpoint_uses_scene(path: Path) -> bool:
    """Identify the input family from the header without loading tensor payloads."""
    try:
        record = read_metadata(path)
    except NotAContainer:
        return False
    return scene_family(record)


def load_with_precision(
    checkpoint: CheckpointRef,
    precision: EvalPrecision,
    *,
    device: EvalTarget | None = None,
) -> Logits:
    path = checkpoint.path
    scene = checkpoint_uses_scene(path)
    target = select_device(device, scene=scene)
    if scene:
        from manabot.backends.torch.placement import load_scene_logits

        assert target != "mlx"
        return load_scene_logits(path, precision, target)
    return load_evaluator(path, precision, device=target, compile_forward=True)
