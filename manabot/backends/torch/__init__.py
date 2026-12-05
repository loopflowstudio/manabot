"""PyTorch training and inference, with submodules loaded on demand."""

import importlib
from types import ModuleType

_FILES = frozenset(
    {
        "runtime",
        "state",
        "belief_fit",
        "deck_hypothesis",
        "deck_hypothesis_fit",
        "hand_prediction",
        "hand_prediction_fit",
        "belief",
        "collection",
        "arrays",
        "checkpoint",
        "learner",
        "policy",
        "rl",
        "rollout",
    }
)


def __getattr__(name: str) -> ModuleType:
    if name in _FILES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
