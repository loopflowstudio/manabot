"""Retained Scene decisions keep their native offer slots through an update."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ACTION_TYPE_DIM
import managym
from managym._managym import _Scene, _scene

if TYPE_CHECKING:
    from manabot.env.failures import RecordedVectorEnv
    from manabot.infra.config import ObservationConfig


@dataclass(frozen=True)
class SceneReadFailure:
    site: str
    message: str


@dataclass(frozen=True)
class SceneSpace:
    """Native match and offer settings for Scene collection."""

    settings: DecisionSettings = DecisionSettings()
    card_frames: bool = False

    @classmethod
    def from_config(
        cls, config: "ObservationConfig", *, card_frames: bool = False
    ) -> "SceneSpace":
        if (
            config.max_decision_records
            or config.decision_memory_include_own
            or config.policy_history_version
        ):
            raise ValueError("Scene does not support observation history")
        return cls(DecisionSettings.from_config(config), card_frames)

    def decision_rows(
        self,
        engine: managym.Env | None,
        observation: managym.Observation,
        *,
        blank_decision_memory: bool = False,
    ) -> "SceneRows":
        if engine is None:
            raise ValueError("Scene play requires the live decision")
        if blank_decision_memory:
            raise ValueError("Scene does not support decision-memory ablation")
        count = managym.policy_action_count(
            len(observation.action_space.actions),
            self.settings.max_actions,
            self.settings.action_overflow,
        )
        return SceneRows.from_scene(
            _scene(engine, count, card_frames=self.card_frames),
            self.settings.max_actions,
        )

    def live_rows(self, scene: _Scene, count: int) -> "SceneRows":
        """Academy supplies the complete live offer set."""
        return SceneRows.from_scene(scene, max(count, self.settings.max_actions))

    def configure(
        self, env: "RecordedVectorEnv", buffers: dict[str, np.ndarray]
    ) -> None:
        env.set_step_outcomes(buffers, self.settings)
        env.identities["policy_input"] = "scene"

    def vector_rows(self, env: "RecordedVectorEnv", slots: np.ndarray) -> "SceneRows":
        """Read chosen slots, with strict failure evidence for policy evaluation."""
        rows, failures = self.read_vector(env, slots)
        if failures:
            failed = np.fromiter(failures, dtype=np.intp)
            mask = [slot in failures for slot in range(len(env.games))]
            with env.guard_decision_rows(failed, mask):
                raise managym.AgentError(next(iter(failures.values())).message)
        return rows

    def read_vector(
        self, env: "RecordedVectorEnv", slots: np.ndarray
    ) -> tuple["SceneRows", dict[int, SceneReadFailure]]:
        """Return readable decisions in request order and failures by native slot."""
        active = np.zeros(len(env.games), dtype=bool)
        active[slots] = True
        mask = active.tolist()

        with env.guard_decision_rows(slots, mask):
            tables, errors = env.native._scene_rows(
                mask,
                self.settings.max_actions,
                self.settings.action_overflow,
                self.card_frames,
            )
        failures = {
            slot: SceneReadFailure(site, message) for slot, site, message in errors
        }
        if failures:
            active[list(failures)] = False
            slots = slots[active[slots]]
        batch = PackedScenes.from_tables(tables)
        rows = tuple(
            batch.row(i) for i in np.searchsorted(np.flatnonzero(active), slots)
        )
        return SceneRows(rows, self.settings.max_actions), failures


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
                "node_start node_end edge_start edge_end action_start action_end "
                "turn holder viewer flags",
            ),
            scene_table(
                tables["nodes"],
                "kind value definition program_start program_end value_start value_end count",
                real=("count",),
            ),
            np.frombuffer(tables["values"], dtype=np.int32),
            np.frombuffer(tables["node_programs"], dtype=np.int32),
            scene_table(
                tables["edges"],
                "source target kind value slot program start end label_kind label_value literal offered",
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
    def card_frames(self) -> bool:
        return bool(self.bounds["flags"] & 1)

    @property
    def writer_graph_changed(self) -> bool:
        """The graph has outside-game cards or joins through remembered library rows."""
        return bool(self.bounds["flags"] & 2)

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

    @property
    def seats(self) -> tuple[int, ...]:
        return tuple(scene.viewer for scene in self.scenes)

    @cached_property
    def action_metadata(self) -> tuple[np.ndarray, ...]:
        # Retain these independently of model preparation. The learning reference
        # and combat statistics use the same native action kinds as v11.
        return tuple(scene.action_metadata for scene in self.scenes)

    @cached_property
    def action_counts(self) -> np.ndarray:
        return np.asarray([len(row) for row in self.action_metadata], dtype=np.int32)

    def check_action_support(self) -> None:
        counts = self.action_counts
        if ((counts < 1) | (counts > self.action_capacity)).any():
            raise ValueError("Scene offers exceed the admitted action support")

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
        self.action_capacity = space.settings.max_actions
        self.scenes: list[SceneRow] = []

    def append(self, rows: SceneRows, needs: np.ndarray | None = None) -> int:
        start = len(self.scenes)
        self.scenes.extend(rows.scenes)
        return start

    def arrays(self, indexes: np.ndarray) -> SceneRows:
        return SceneRows(
            tuple(self.scenes[int(index)] for index in indexes), self.action_capacity
        )

    @property
    def memory_capacities(self) -> None:
        return None

    def selected_needs(self, indexes: np.ndarray) -> None:
        return None
