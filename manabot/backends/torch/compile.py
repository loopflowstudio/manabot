"""CUDA forward compilation for Torch training and evaluation.

Compiles `ActorCritic._forward_distribution_body` with Inductor (`dynamic=True`)
per module instance and execution mode, keeping compiled handles in a weak-key
cache so `state_dict()`, `deepcopy(ema)`, optimizer parameter identities,
checkpoint serialization, and `PolicyInference` guards stay identical to eager.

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
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import torch

from manabot.backends.torch.compile_cache import (
    cache_enabled,
    cache_key,
    load_cache,
    persist_cache,
)

if TYPE_CHECKING:
    from manabot.backends.torch.policy import ActorCritic

_EAGER_OVERRIDE: ContextVar[bool] = ContextVar(
    "manabot_torch_eager_forward", default=False
)
_HandleKey = tuple[bool, bool, bool, str]
_COMPILED_FORWARDS: WeakKeyDictionary[
    object, dict[_HandleKey, Callable[..., tuple[torch.Tensor, torch.Tensor]]]
] = WeakKeyDictionary()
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


def _handle_key(device: torch.device, *, grad_enabled: bool) -> _HandleKey:
    in_inference = torch.is_inference_mode_enabled()
    autocast = torch.is_autocast_enabled("cuda") if device.type == "cuda" else False
    dtype = str(torch.get_autocast_dtype("cuda")) if autocast else "float32"
    return (grad_enabled, in_inference, autocast, dtype)


def compiled_forward_body(
    agent: object,
    body: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    *,
    grad_enabled: bool,
    device: torch.device | None = None,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Return the cached Inductor-compiled unbound forward body for `agent`.

    Splitting handles by `(grad_enabled, inference_mode, autocast, dtype)` keeps
    collection inference, standalone eval, and learner forward/backward on
    separate Dynamo caches without cross-mode recompiles.
    """
    key = _handle_key(device or torch.device("cpu"), grad_enabled=grad_enabled)
    handles = _COMPILED_FORWARDS.get(agent)
    if handles is None:
        handles = {}
        _COMPILED_FORWARDS[agent] = handles
    compiled = handles.get(key)
    if compiled is None:
        _configure_inductor_threads()
        _configure_dynamic_shapes()
        compiled = torch.compile(body, backend="inductor", dynamic=True)
        handles[key] = compiled
    return compiled


def run_compiled_forward(
    agent: ActorCritic,
    body: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    obs: Any,
    programs: torch.Tensor | None,
    *,
    grad_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the compiled forward body, warming from local/R2 MegaCache on first use."""
    device = obs.legal.device
    key = _handle_key(device, grad_enabled=grad_enabled)
    handles = _COMPILED_FORWARDS.get(agent)
    compiled = None if handles is None else handles.get(key)
    if compiled is not None:
        return compiled(agent, obs, programs)

    # First call for this (agent, execution mode): warm Inductor from local
    # disk or R2 before compiling, then persist newly compiled artifacts.
    artifact_key = (
        cache_key(agent, device, grad_enabled=grad_enabled, obs=obs)
        if cache_enabled()
        else None
    )
    loaded = load_cache(artifact_key) if artifact_key is not None else 0
    compiled = compiled_forward_body(
        agent, body, grad_enabled=grad_enabled, device=device
    )
    result = compiled(agent, obs, programs)
    if artifact_key is not None and loaded == 0:
        persist_cache(artifact_key)
    return result
