"""Retained Scene decisions keep their native offer slots through an update."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from manabot.env.observation import ACTION_TYPE_DIM

if TYPE_CHECKING:
    from manabot.infra.config import ObservationConfig
    from managym._managym import _Scene


@dataclass(frozen=True)
class SceneSpace:
    """Native match and offer settings for Scene collection."""

    config: "ObservationConfig"


@dataclass(frozen=True)
class SceneRows:
    scenes: tuple["_Scene", ...]
    action_capacity: int

    def __len__(self) -> int:
        return len(self.scenes)

    @cached_property
    def action_metadata(self) -> tuple[np.ndarray, ...]:
        # Retain these independently of model preparation. The learning reference
        # and combat statistics use the same native action kinds as v11.
        return tuple(
            np.asarray(
                [(offer.action_type, offer.declared) for offer in scene.offers],
                dtype=np.int32,
            ).reshape(-1, 2)
            for scene in self.scenes
        )

    @cached_property
    def action_counts(self) -> np.ndarray:
        return np.asarray([len(row) for row in self.action_metadata], dtype=np.int32)

    def select(self, indexes: np.ndarray | slice) -> "SceneRows":
        scenes = (
            self.scenes[indexes]
            if isinstance(indexes, slice)
            else tuple(self.scenes[int(index)] for index in indexes)
        )
        return SceneRows(scenes, self.action_capacity)

    @classmethod
    def concatenate(cls, selections: Sequence["SceneRows"]) -> "SceneRows":
        capacity = selections[0].action_capacity
        if any(rows.action_capacity != capacity for rows in selections):
            raise ValueError("incompatible Scene action capacities")
        return cls(
            tuple(scene for rows in selections for scene in rows.scenes), capacity
        )

    def action_columns(
        self, rows: np.ndarray, slots: np.ndarray, columns: Sequence[int]
    ) -> np.ndarray:
        if any(column < 0 or column > ACTION_TYPE_DIM for column in columns):
            raise ValueError(
                "Scene action columns support kinds and combat declarations"
            )
        kinds, declared = (
            np.asarray(
                [
                    self.action_metadata[row][slot]
                    for row, slot in zip(rows, slots, strict=True)
                ],
                dtype=np.int32,
            )
            .reshape(-1, 2)
            .T
        )
        columns = np.asarray(columns, dtype=np.int32)
        return np.where(
            columns == ACTION_TYPE_DIM, declared[:, None], kinds[:, None] == columns
        ).astype(np.float32)


class RecordedScenes:
    """Own the Scene rows retained from the current collection."""

    def __init__(self, space: SceneSpace) -> None:
        self.action_capacity = space.config.max_actions
        self.scenes: list["_Scene"] = []

    def append(self, rows: SceneRows) -> int:
        start = len(self.scenes)
        self.scenes.extend(rows.scenes)
        return start

    def arrays(self, indexes: np.ndarray) -> SceneRows:
        return SceneRows(
            tuple(self.scenes[int(index)] for index in indexes), self.action_capacity
        )
