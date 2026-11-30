"""Scalar arena adapter over the viewer-safe `managym.Heuristic` selector.

This lives outside frozen `anchors.py`, whose bytes identify v1 registrations.
`heuristic_source_paths` binds new registrations to this adapter, the native
selector and knowledge modules, and the Python bindings. The rules, tie-breaks
and approximations are documented in `managym/src/agent/heuristic/mod.rs` and
`docs/engine.md`.
"""

from __future__ import annotations

from pathlib import Path

from manabot.env.env import Env
import managym

HEURISTIC_VERSION = "native-v4"
HEURISTIC_COMPUTE_CLASS = "heuristic-cpu-v4"


def require_heuristic_version(version: object) -> None:
    """Bind a runnable heuristic seat to the current native rules."""
    if version != HEURISTIC_VERSION:
        raise ValueError(
            f"built-in heuristic requires version {HEURISTIC_VERSION!r}; "
            f"got {version!r}. Use a new tournament for the current version"
        )


def heuristic_source_paths() -> list[Path]:
    """Native rules and adapter bytes identifying newly registered opponents."""
    root = Path(managym.__file__).resolve().parent
    # List required files so registration also fails on an incomplete wheel.
    rules = root / "src/agent/heuristic"
    return [
        Path(__file__).resolve(),
        rules / "choices.rs",
        rules / "combat.rs",
        rules / "impact.rs",
        rules / "knowledge.rs",
        rules / "mana.rs",
        rules / "mod.rs",
        rules / "priority.rs",
        rules / "prompt.rs",
        rules / "value.rs",
        root / "src/flow/mana/autotapper.rs",
        root / "src/agent/player_policy.rs",
        root / "src/python/heuristic_bindings.rs",
    ]


class HeuristicPlayer:
    """Stateful adapter to the engine's viewer-safe heuristic selector."""

    def __init__(self, *, max_actions: int | None = None) -> None:
        if max_actions is not None and (
            type(max_actions) is not int or max_actions < 1
        ):
            raise ValueError("heuristic max_actions must be a positive integer")
        self._native = managym.Heuristic(max_actions=max_actions)

    def act(self, env: Env, obs: managym.Observation) -> int:
        return self._native.select_action(obs)
