"""Prepare Scene decisions for checkpoint evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manabot.policy.prepare import Prepared
from manabot.scene.config import SceneConfig
from manabot.scene.input import prepare_rows, program_vocabulary
from manabot.scene.rows import SceneRows, SceneSpace


@dataclass(frozen=True)
class SceneSpec:
    model: SceneConfig
    space: SceneSpace

    def prepare(self, rows: SceneRows) -> Prepared[np.ndarray]:
        return prepare_rows(
            rows,
            program_vocabulary(),
            encoder=self.model.encoder,
            prepare_cards=False,
        )
