"""Retain Scene decisions at the rollout boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from manabot.env.decision_settings import DecisionSettings
from manabot.scene.rows import RecordedScenes, SceneRows, SceneSpace

if TYPE_CHECKING:
    from manabot.env.failures import RecordedVectorEnv
    from manabot.training.rollout.collection import Collector


@dataclass(frozen=True)
class SceneCollection:
    space: SceneSpace
    complete_trajectories = True
    v11 = None

    @property
    def settings(self) -> DecisionSettings:
        return self.space.settings

    def configure(self, env: RecordedVectorEnv, buffers: dict[str, np.ndarray]) -> None:
        self.space.configure(env, buffers)

    def retain(self, collector: Collector, rows: np.ndarray) -> SceneRows:
        with collector.profiler.track("Observation encoding"):
            return self.space.vector_rows(collector._env, rows)

    def record(self) -> RecordedScenes:
        return RecordedScenes(self.space)

    def empty(self) -> SceneRows:
        return SceneRows((), self.settings.max_actions)
