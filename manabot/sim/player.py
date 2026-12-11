"""Scalar simulation players; model players receive an admitted backend policy.

`Player` is the interface `manabot.sim.sim` plays: a name and one action per
viewer observation. `load_player` in that module picks the implementation.
"""

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from threading import Lock
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from manabot.env.observation import ObservationSpace
from manabot.policy.game_input import v11_decision_rows
from manabot.policy.protocol import BackendPolicy
from manabot.scene.rows import SceneRows, SceneSpace
import managym


class Player(Protocol):
    name: str

    def get_action(self, obs: managym.Observation) -> int:
        """Choose an index from the viewer's legal actions."""
        ...


class SceneDecisionInference(Protocol):
    def evaluate_rows(self, rows: SceneRows) -> tuple[np.ndarray, np.ndarray]:
        """Offer logits (-inf past each row's offers) and signed values, float32."""
        ...

    def sample_scene(self, rows: SceneRows, *, deterministic: bool) -> int: ...
    def close(self) -> None: ...


@runtime_checkable
class SceneDecisionPolicy(Protocol):
    observation_space: SceneSpace
    value_semantic: str | None
    world_binding: dict | None

    @property
    def device_type(self) -> str: ...

    @property
    def parameter_count(self) -> int: ...

    def normalize_logits(
        self, logits: np.ndarray, *, double: bool = False
    ) -> np.ndarray: ...

    def eval(self) -> object: ...

    def to(self, device: str) -> object: ...

    def scene_inference(self) -> SceneDecisionInference: ...


def encode_decisions(space: SceneSpace, engines: Sequence[managym.Env]) -> SceneRows:
    """Read each live actor's decision for search, refusing a partial offer set."""
    rows = []
    for engine in engines:
        if not 0 < engine.action_count() <= space.settings.max_actions:
            raise ValueError("policy cannot represent the complete legal offers")
        rows.append(space.encode(engine))
    return space.concatenate(rows)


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
        self.catalog_owner: BackendPolicy | SceneDecisionInference
        self._catalog_scope: Callable[[], AbstractContextManager[object]]
        if isinstance(agent, SceneDecisionPolicy):
            inference = agent.scene_inference()
            self.catalog_owner = inference
            self._choose = self._scene_choice(agent.observation_space, inference)
            self._catalog_scope = lambda: closing(inference)
        else:
            self.catalog_owner = agent
            self._choose = self._v11_choice(agent)
            self._catalog_scope = lambda: self._cached_catalog(agent)

    def get_action(
        self,
        obs: managym.Observation,
        *,
        space: ObservationSpace | None = None,
        engine: managym.Env | None = None,
        blank_decision_memory: bool = False,
    ) -> int:
        return self._choose(obs, space, engine, blank_decision_memory)

    def catalog_scope(self) -> AbstractContextManager[object]:
        return self._catalog_scope()

    @staticmethod
    @contextmanager
    def _cached_catalog(agent: BackendPolicy) -> Iterator[None]:
        with agent.inference_scope() as scope:
            scope.cache_programs()
            yield

    def _scene_choice(
        self, scene_space: SceneSpace, inference: SceneDecisionInference
    ) -> Callable[
        [managym.Observation, ObservationSpace | None, managym.Env | None, bool], int
    ]:
        lock = Lock()

        def choose(
            obs: managym.Observation,
            space: ObservationSpace | None,
            engine: managym.Env | None,
            blank: bool,
        ) -> int:
            rows = scene_space.decision_rows(engine, obs, blank_decision_memory=blank)
            with lock:
                return inference.sample_scene(rows, deterministic=self.deterministic)

        return choose

    def _v11_choice(
        self, agent: BackendPolicy
    ) -> Callable[
        [managym.Observation, ObservationSpace | None, managym.Env | None, bool], int
    ]:
        def choose(
            obs: managym.Observation,
            space: ObservationSpace | None,
            engine: managym.Env | None,
            blank: bool,
        ) -> int:
            rows = v11_decision_rows(
                space or agent.observation_space, obs, blank_decision_memory=blank
            )
            batch = agent.prepare(rows, inference=True)
            return int(agent.sample(batch, deterministic=self.deterministic)[0])

        return choose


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
