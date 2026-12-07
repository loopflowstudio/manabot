"""CUDA forward compilation for Torch training and evaluation.

Inductor compiles the v11 forward and the Scene collection board scorer with
dynamic shapes. A weak-key cache holds one callable per policy and execution
mode, outside the module tree used by optimizers, checkpoints and EMA copies.

Before the first compiled call for a handle, `compile_cache` checks the
machine-wide local disk cache and then R2 (persisting R2 hits locally so later
processes and entry points reuse them without network traffic). On a cache
miss, the compiled MegaCache artifact is saved atomically to local disk and
best-effort published to R2.

Only CUDA forwards opt in; CPU, MPS, debug forwards, and explicit eager scopes
run eagerly. CUDA Graphs (`mode="reduce-overhead"`) are intentionally omitted
because variable bucketed/live-token shapes trigger excessive captures.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os
from weakref import WeakKeyDictionary

import torch

from manabot.backends.torch.compile_cache import (
    CacheKey,
    cache_enabled,
    load_cache,
    persist_cache,
)

_EAGER_OVERRIDE: ContextVar[bool] = ContextVar(
    "manabot_torch_eager_forward", default=False
)
type _ForwardBody = Callable[..., tuple[torch.Tensor, torch.Tensor]]
type _HandleKey = tuple[_ForwardBody, torch.device, bool, bool, torch.dtype | None]
_COMPILED_FORWARDS: WeakKeyDictionary[object, dict[_HandleKey, _ForwardBody]] = (
    WeakKeyDictionary()
)
_DEFAULT_MAX_COMPILE_THREADS = 4


def env_compile_enabled() -> bool:
    """Whether `MANABOT_TORCH_COMPILE` allows CUDA compilation (default: enabled)."""
    value = os.environ.get("MANABOT_TORCH_COMPILE", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


@contextmanager
def eager_forward() -> Iterator[None]:
    """Run Torch policy forwards eagerly within this scope (for parity/benchmarks)."""
    token = _EAGER_OVERRIDE.set(True)
    try:
        yield
    finally:
        _EAGER_OVERRIDE.reset(token)


def compilation_allowed() -> bool:
    """Whether ambient process/context controls allow compiled CUDA forwards."""
    return not _EAGER_OVERRIDE.get() and env_compile_enabled()


def _configure_inductor_threads() -> None:
    """Cap default Inductor worker processes unless the environment chose one.

    High-core hosts default Inductor to up to 32 compiler workers, multiplying
    host RSS during packed multi-seed training.
    """
    if "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:
        return
    import torch._inductor.config as inductor_config

    if inductor_config.compile_threads > _DEFAULT_MAX_COMPILE_THREADS:
        inductor_config.compile_threads = _DEFAULT_MAX_COMPILE_THREADS


def _configure_dynamic_shapes() -> None:
    """Keep bucketed axes symbolic instead of aliasing them to model widths.

    Duck sizing equates every dimension of the same size, so a bucket of 8
    facts specializes against an 8-wide feature axis and recompiles as buckets
    grow. With it off, bucket axes stop recompiling; the `B=1` versus `B>=2`
    split and optional-branch recompiles remain and still count toward the
    recompile limit. The flag is process-global: it also applies to every
    compiled learner forward and backward.
    """
    import torch.fx.experimental._config as fx_config

    fx_config.use_duck_shape = False


def run_compiled_forward(
    agent: object,
    body: _ForwardBody,
    *inputs: object,
    device: torch.device,
    make_key: Callable[[], CacheKey],
    grad_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the compiled forward body, warming from local/R2 MegaCache on first use."""
    dtype = (
        torch.get_autocast_dtype("cuda")
        if device.type == "cuda" and torch.is_autocast_enabled("cuda")
        else None
    )
    key = (body, device, grad_enabled, torch.is_inference_mode_enabled(), dtype)
    handles = _COMPILED_FORWARDS.setdefault(agent, {})
    compiled = handles.get(key)
    if compiled is not None:
        return compiled(agent, *inputs)

    # First call for this (agent, execution mode): warm Inductor from local
    # disk or R2 before compiling, then persist newly compiled artifacts.
    artifact_key = make_key() if cache_enabled() else None
    loaded = load_cache(artifact_key) if artifact_key is not None else 0
    _configure_inductor_threads()
    _configure_dynamic_shapes()
    compiled = torch.compile(body, backend="inductor", dynamic=True)
    result = compiled(agent, *inputs)
    handles[key] = compiled
    if artifact_key is not None and loaded == 0:
        persist_cache(artifact_key)
    return result
