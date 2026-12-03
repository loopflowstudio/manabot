"""Retained Scene decisions keep their native offer slots through an update."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from manabot.env.observation import ACTION_TYPE_DIM
import managym
from managym._managym import _Scene, _scene

if TYPE_CHECKING:
    from manabot.infra.config import ObservationConfig


@dataclass(frozen=True)
class SceneSpace:
    """Native match and offer settings for Scene collection."""

    config: "ObservationConfig"


def scene_table(data: bytes, fields: str, *, real: tuple[str, ...] = ()) -> np.ndarray:
    dtype = [(name, "=f4" if name in real else "=i4") for name in fields.split()]
    return np.frombuffer(data, dtype=np.dtype(dtype))


@dataclass(frozen=True)
class PackedScenes:
    """Immutable native tables, shared by the decisions that reference them."""

    scenes: np.ndarray
    nodes: np.ndarray
    values: np.ndarray
    node_programs: np.ndarray
    edges: np.ndarray
    actions: np.ndarray
    program_offsets: np.ndarray
    tokens: np.ndarray

    @classmethod
    def from_scenes(cls, scenes: Sequence[_Scene]) -> "PackedScenes":
        return cls.from_tables(_Scene.pack(scenes))

    @classmethod
    def from_tables(cls, tables: Mapping[str, bytes]) -> "PackedScenes":
        return cls(
            scene_table(
                tables["scenes"],
                "node_start node_end edge_start edge_end action_start action_end turn holder viewer",
            ),
            scene_table(
                tables["nodes"],
                "kind value definition program_start program_end value_start value_end count certainty",
                real=("count", "certainty"),
            ),
            np.frombuffer(tables["values"], dtype=np.int32),
            np.frombuffer(tables["node_programs"], dtype=np.int32),
            scene_table(
                tables["edges"],
                "source target kind value slot program start end literal offered",
            ),
            np.frombuffer(tables["actions"], dtype=np.int32).reshape(-1, 2),
            np.frombuffer(tables["program_offsets"], dtype=np.int32),
            np.frombuffer(tables["tokens"], dtype=np.int32).reshape(-1, 2),
        )

    def row(self, index: int) -> "SceneRow":
        return SceneRow(self, self.scenes[index])

    def program(self, index: int) -> tuple[tuple[int, int], ...]:
        start, end = self.program_offsets[index : index + 2]
        return tuple(map(tuple, self.tokens[start:end].tolist()))


@dataclass(frozen=True)
class SceneRow:
    batch: PackedScenes
    bounds: np.void

    @property
    def viewer(self) -> int:
        return int(self.bounds["viewer"])

    @property
    def turn(self) -> int:
        return int(self.bounds["turn"])

    @property
    def holder(self) -> int:
        return int(self.bounds["holder"])

    @property
    def nodes(self) -> np.ndarray:
        return self.batch.nodes[self.bounds["node_start"] : self.bounds["node_end"]]

    @property
    def edges(self) -> np.ndarray:
        return self.batch.edges[self.bounds["edge_start"] : self.bounds["edge_end"]]

    @property
    def action_metadata(self) -> np.ndarray:
        return self.batch.actions[
            self.bounds["action_start"] : self.bounds["action_end"]
        ]


@dataclass(frozen=True)
class SceneRows:
    scenes: tuple[SceneRow, ...]
    action_capacity: int

    def __len__(self) -> int:
        return len(self.scenes)

    @classmethod
    def from_scene(cls, scene: _Scene, capacity: int) -> "SceneRows":
        return cls((PackedScenes.from_scenes([scene]).row(0),), capacity)

    @classmethod
    def from_decision(
        cls, env: managym.Env, observation: managym.Observation, space: SceneSpace
    ) -> "SceneRows":
        config = space.config
        count = managym.policy_action_count(
            len(observation.action_space.actions),
            config.max_actions,
            config.action_overflow,
        )
        return cls.from_scene(_scene(env, count), config.max_actions)

    @cached_property
    def action_metadata(self) -> tuple[np.ndarray, ...]:
        # Retain these independently of model preparation. The learning reference
        # and combat statistics use the same native action kinds as v11.
        return tuple(scene.action_metadata for scene in self.scenes)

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
        self.scenes: list[SceneRow] = []

    def append(self, rows: SceneRows) -> int:
        start = len(self.scenes)
        self.scenes.extend(rows.scenes)
        return start

    def arrays(self, indexes: np.ndarray) -> SceneRows:
        return SceneRows(
            tuple(self.scenes[int(index)] for index in indexes), self.action_capacity
        )
