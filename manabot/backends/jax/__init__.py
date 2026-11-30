"""The JAX backend: policy inference and learning on CPU and CUDA.

Requires the optional `jax` extra. It is the only manabot package that imports
JAX, and no other manabot module imports it. The updates take this module as
their `backend` argument and reach its files as attributes (`backend.rl`,
`backend.learner`, `backend.arrays`, `backend.rollout`), which load on first
use.
"""

import importlib
from types import ModuleType

try:
    import jax  # noqa: F401
except ImportError as error:  # pragma: no cover - depends on installed extras
    raise ImportError(
        "manabot.backends.jax requires the optional 'jax' extra (uv sync --extra jax)"
    ) from error

_FILES = frozenset(
    {
        "arrays",
        "checkpoint",
        "collection",
        "decision_memory",
        "gru",
        "learner",
        "live_tokens",
        "policy",
        "rl",
        "rollout",
        "runtime",
        "state",
    }
)


def __getattr__(name: str) -> ModuleType:
    if name in _FILES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
