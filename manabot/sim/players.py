"""Torch-free code players for bounded simulation and their one builder.

`build_code_player` constructs every registered code player that needs no
policy network: the v1 anchors (`anchors`), the rule-of-thumb `heuristic` and
the demo flat search. Evaluation game children build these without loading
Torch. Search and checkpoint players are built by `guidance`.
"""

from __future__ import annotations

from typing import Any

from manabot.env.env import Env
from manabot.sim.anchors import RandomMatchupPlayer, ScriptedGreedyPlayer
from manabot.sim.heuristic import HeuristicPlayer, require_heuristic_version
from manabot.sim.registration import PlayerRegistration
import managym
from managym.bots import FlatSearchPolicy

CODE_PLAYER_KINDS = frozenset({"demo_search", "heuristic", "random", "scripted_greedy"})


class DemoSearchPlayer:
    """Run the exact demo policy, including its forced-offer seed behavior."""

    def __init__(self, spec: dict[str, Any], seed: int) -> None:
        self.policy = FlatSearchPolicy(
            sims=spec["sims"],
            rollouts_per_world=spec["rollouts_per_world"],
            max_steps=spec["max_steps"],
            seed=seed,
        )

    def act(self, env: Env, obs: managym.Observation) -> int:
        return self.policy(env._engine, env.last_raw_obs)


CodePlayer = (
    DemoSearchPlayer | HeuristicPlayer | RandomMatchupPlayer | ScriptedGreedyPlayer
)


def build_code_player(registration: PlayerRegistration, *, seed: int) -> CodePlayer:
    """Build a code player; `seed` drives the random anchor and demo search."""
    spec = registration.player_spec
    kind = spec["kind"]
    if kind == "demo_search":
        return DemoSearchPlayer(dict(spec), seed)
    if kind == "heuristic":
        require_heuristic_version(spec.get("version"))
        if "max_actions" in spec or "action_overflow" in spec:
            if (
                spec.get("action_overflow") != "first-legal"
                or type(spec.get("max_actions")) is not int
                or spec["max_actions"] < 1
            ):
                raise ValueError(
                    "bounded heuristic requires explicit first-legal support"
                )
            return HeuristicPlayer(max_actions=spec["max_actions"])
        return HeuristicPlayer()
    if kind == "scripted_greedy":
        return ScriptedGreedyPlayer()
    if kind == "random":
        return RandomMatchupPlayer(seed=seed)
    raise ValueError(f"not a code player kind: {kind}")
