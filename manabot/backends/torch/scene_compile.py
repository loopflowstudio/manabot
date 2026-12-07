"""MegaCache identity for the prepared Scene board scorer."""

from functools import cache
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

from manabot.backends.torch.compile_cache import (
    CACHE_SCHEMA,
    CacheKey,
    _active_precision,
    _gpu_identity,
    _triton_version,
    cache_enabled,
    forward_source_sha256,
    load_cache,
)
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.scene.checkpoint import training_input

if TYPE_CHECKING:
    from manabot.backends.torch.scene_policy import ScenePolicy


@cache
def _board_source_sha256() -> str:
    root = Path(__file__).parent
    return canonical_sha256(
        {
            "shared": forward_source_sha256(),
            **{
                name: file_sha256(root / name)
                for name in ("scene_compile.py", "scene_policy.py")
            },
        }
    )


def board_cache_key(policy: "ScenePolicy", device: torch.device) -> CacheKey:
    capability, gpu_name = _gpu_identity(device)
    meta = {
        "schema": CACHE_SCHEMA,
        "body": "scene._score_board",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _triton_version(),
        "gpu_capability": capability,
        "gpu_name": gpu_name,
        "precision": _active_precision(device),
        "inference_mode": torch.is_inference_mode_enabled(),
        "forward_source_sha256": _board_source_sha256(),
        "training_input": training_input(policy.config, policy.vocabulary),
        "param_dtype": str(policy.words.weight.dtype),
    }
    return CacheKey(canonical_sha256(meta), meta)


def warm_board_cache(policy: "ScenePolicy", device: torch.device) -> CacheKey | None:
    """Return the key to persist after the first compiled call on a cache miss."""
    if cache_enabled():
        key = board_cache_key(policy, device)
        if load_cache(key) == 0:
            return key
    return None
