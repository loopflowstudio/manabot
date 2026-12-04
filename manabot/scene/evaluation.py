"""Prepare Scene decisions for checkpoint evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from manabot.scene.checkpoint import SceneCheckpoint, read_scene_checkpoint
from manabot.scene.config import SceneConfig
from manabot.scene.input import prepare_rows, program_vocabulary
from manabot.scene.rows import SceneRows, SceneSpace

if TYPE_CHECKING:
    from manabot.env.env import Env
    from manabot.env.failures import RecordedVectorEnv
    from manabot.policy.game_input import VectorDecisions
    from manabot.policy.prepare import Prepared
    import managym


@dataclass(frozen=True)
class SceneSpec:
    model: SceneConfig
    space: SceneSpace
    supports_memory_ablation = False

    @property
    def forward_spec(self) -> "SceneSpec":
        return self

    def scalar(
        self, env: Env, obs: managym.Observation, *, blank: bool
    ) -> Prepared[np.ndarray]:
        return self.prepare(
            self.space.decision_rows(env._engine, obs, blank_decision_memory=blank)
        )

    def vector(
        self,
        env: RecordedVectorEnv,
        slots: np.ndarray,
        decisions: VectorDecisions,
        blank: list[bool],
    ) -> tuple[Prepared[np.ndarray], SceneRows]:
        rows = self.space.vector_rows(env, slots)
        return self.prepare(rows), rows

    def prepare(self, rows: SceneRows) -> Prepared[np.ndarray]:
        return prepare_rows(
            rows,
            program_vocabulary(self.model.card_frames),
            encoder=self.model.encoder,
            prepare_cards=False,
        )


def read_scene_input(
    path: Path, record: Mapping[str, Any]
) -> tuple[SceneCheckpoint, SceneSpec]:
    checkpoint = read_scene_checkpoint(path, record)
    return checkpoint, SceneSpec(checkpoint.model, checkpoint.space)
