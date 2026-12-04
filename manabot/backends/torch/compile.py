"""CUDA forward compilation for Torch self-play training.

Compiles `ActorCritic._forward_distribution_body` with Inductor (`dynamic=True`)
per module instance and autograd mode, keeping compiled handles in a weak-key
cache so `state_dict()`, `deepcopy(ema)`, optimizer parameter identities,
checkpoint serialization, and `PolicyInference` guards stay identical to eager.

Only CUDA forwards opt in; CPU, MPS, debug forwards, and explicit eager scopes
run eagerly. CUDA Graphs (`mode="reduce-overhead"`) are intentionally omitted
because variable bucketed/live-token shapes trigger excessive captures.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os
from weakref import WeakKeyDictionary

import torch

_EAGER_OVERRIDE: ContextVar[bool] = ContextVar(
    "manabot_torch_eager_forward", default=False
)
_COMPILED_FORWARDS: WeakKeyDictionary[
    object, dict[bool, Callable[..., tuple[torch.Tensor, torch.Tensor]]]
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


def compiled_forward_body(
    agent: object,
    body: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    *,
    grad_enabled: bool,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Return the cached Inductor-compiled unbound forward body for `agent`.

    Splitting the cache by `grad_enabled` keeps collection inference and learner
    forward/backward on separate Dynamo caches, avoiding `grad_mode` recompiles
    and recompile-limit contention between them.
    """
    handles = _COMPILED_FORWARDS.get(agent)
    if handles is None:
        handles = {}
        _COMPILED_FORWARDS[agent] = handles
    compiled = handles.get(grad_enabled)
    if compiled is None:
        _configure_inductor_threads()
        compiled = torch.compile(body, backend="inductor", dynamic=True)
        handles[grad_enabled] = compiled
    return compiled
