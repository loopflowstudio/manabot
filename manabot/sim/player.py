"""Scalar simulation players; model players receive an admitted backend policy.

`Player` is the interface `manabot.sim.sim` plays: a name and one action per
viewer observation. `load_player` in that module picks the implementation.
"""

from threading import Lock
from typing import Protocol, runtime_checkable

import numpy as np

from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.policy.protocol import BackendPolicy
from manabot.scene.rows import SceneRows, SceneSpace
import managym


class Player(Protocol):
    name: str

    def get_action(self, obs: managym.Observation) -> int:
        """Choose an index from the viewer's legal actions."""
        ...


@runtime_checkable
class SceneDecisionPolicy(Protocol):
    observation_space: SceneSpace

    def sample_scene(self, rows: SceneRows, *, deterministic: bool) -> int: ...


class ModelPlayer:
    """Player that uses a trained model for inference."""

    def __init__(
        self,
        name: str,
        agent: BackendPolicy | SceneDecisionPolicy,
        deterministic: bool = False,
    ) -> None:
        self.name = name
        self.agent = agent
        self.deterministic = deterministic
        self._scene_lock = Lock()

    def get_action(
        self,
        obs: managym.Observation,
        *,
        space: ObservationSpace | None = None,
        engine: managym.Env | None = None,
        blank_decision_memory: bool = False,
    ) -> int:
        if isinstance(self.agent, SceneDecisionPolicy):
            if engine is None:
                raise ValueError("Scene play requires the live decision")
            if blank_decision_memory:
                raise ValueError("Scene does not support decision-memory ablation")
            rows = SceneRows.from_decision(engine, obs, self.agent.observation_space)
            with self._scene_lock:
                return self.agent.sample_scene(rows, deterministic=self.deterministic)
        batch = self.agent.prepare(
            encode_policy_batch(
                space or self.agent.observation_space,
                [obs],
                blank_decision_memory=blank_decision_memory,
            ),
            inference=True,
        )
        return int(self.agent.sample(batch, deterministic=self.deterministic)[0])


class RandomPlayer:
    """Player that selects a uniformly random valid action from numpy's global RNG."""

    def __init__(self, name: str) -> None:
        self.name = name

    def get_action(self, obs: managym.Observation) -> int:
        valid_actions = np.arange(len(obs.action_space.actions))
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available")
        return int(np.random.choice(valid_actions))


class DefaultPlayer:
    """Player that always plays action 0."""

    def __init__(self, name: str) -> None:
        self.name = name

    def get_action(self, obs: managym.Observation) -> int:
        return 0
