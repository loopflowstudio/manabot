"""Retained Scene decisions keep their native offer slots through an update."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ACTION_TYPE_DIM
import managym
from managym._managym import _PackedScenes, _Scene, _scene

if TYPE_CHECKING:
    from manabot.env.failures import RecordedVectorEnv


@dataclass(frozen=True)
class SceneReadFailure:
    site: str
    message: str


# A native read limit no live offer set reaches. It bounds nothing in memory.
_ALL_OFFERS = 2**31 - 1


@dataclass(frozen=True)
class SceneSpace:
    """Native match and offer settings, and the reader for Scene decisions.

    Implements `managym.search.DecisionFormat`. `complete_offers` keeps every
    live offer; otherwise reads stop at `settings.max_actions` under the
    caller's overflow rule.
    """

    settings: DecisionSettings = DecisionSettings()
    card_frames: bool = False
    complete_offers: bool = False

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
        return self.encode(engine)

    def encode(self, env: managym.Env) -> "SceneRows":
        count = env.action_count()
        if not self.complete_offers:
            count = managym.policy_action_count(
                count, self.settings.max_actions, self.settings.action_overflow
            )
        return SceneRows.from_scene(
            _scene(env, count, card_frames=self.card_frames),
            max(count, self.settings.max_actions),
        )

    def register(
        self, vector: managym.VectorEnv, outcomes: dict[str, np.ndarray]
    ) -> None:
        vector._set_step_outcomes(outcomes)

    def read(
        self,
        vector: managym.VectorEnv,
        live: Sequence[bool],
        action_overflow: str,
    ) -> "SceneRows":
        rows, failures = self.read_slots(vector, live, action_overflow)
        if failures:
            raise managym.AgentError(next(iter(failures.values())).message)
        return rows

    def read_slots(
        self,
        vector: managym.VectorEnv,
        live: Sequence[bool],
        action_overflow: str,
    ) -> tuple["SceneRows", dict[int, SceneReadFailure]]:
        """Return the readable live slots in slot order and the rest by slot."""
        packed, errors = vector._scene_rows(
            list(live),
            _ALL_OFFERS if self.complete_offers else self.settings.max_actions,
            action_overflow,
            self.card_frames,
        )
        batch = PackedScenes(packed)
        rows = tuple(batch.row(i) for i in range(len(batch.scenes)))
        capacity = self.settings.max_actions
        if self.complete_offers:
            capacity = max((capacity, *(row.action_count for row in rows)))
        return SceneRows(rows, capacity), {
            slot: SceneReadFailure(site, message) for slot, site, message in errors
        }

    def concatenate(self, selections: Sequence["SceneRows"]) -> "SceneRows":
        """Join reads; complete reads each carry their own widest offer set."""
        capacity = max(rows.action_capacity for rows in selections)
        return SceneRows(
            tuple(scene for rows in selections for scene in rows.scenes), capacity
        )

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
            rows, failures = self.read_slots(
                env.native, mask, self.settings.action_overflow
            )
        if failures:
            active[list(failures)] = False
            slots = slots[active[slots]]
        order = np.searchsorted(np.flatnonzero(active), slots)
        return rows.select(order), failures

    def read_vector_for_players(
        self, env: "RecordedVectorEnv", players: Sequence[int | None]
    ) -> tuple[list[managym.ObservationRead], "SceneRows", dict[int, SceneReadFailure]]:
        """Project requested seats without advancing games; return reads, rows, and failures."""
        reads, packed, errors = env.native._scene_rows_for_players(
            list(players),
            self.settings.max_actions,
            self.settings.action_overflow,
            self.card_frames,
        )
        failures = {
            slot: SceneReadFailure(site, message) for slot, site, message in errors
        }
        batch = PackedScenes(packed)
        surviving = sum(1 for read in reads if read.slot not in failures)
        rows = tuple(batch.row(i) for i in range(surviving))
        return reads, SceneRows(rows, self.settings.max_actions), failures


def _scene_dtype(fields: str, *, real: tuple[str, ...] = ()) -> np.dtype:
    return np.dtype(
        [(name, "=f4" if name in real else "=i4") for name in fields.split()]
    )


_SCENES = _scene_dtype(
    "node_start node_end edge_start edge_end action_start action_end turn holder viewer flags"
)
_NODES = _scene_dtype(
    "kind value definition program_start program_end value_start value_end count",
    real=("count",),
)
_EDGES = _scene_dtype(
    "source target kind value slot program start end label_kind label_value literal offered"
)


@dataclass(frozen=True)
class PackedScenes:
    """Immutable native tables, shared by the decisions that reference them."""

    handle: _PackedScenes

    @classmethod
    def from_scenes(cls, scenes: Sequence[_Scene]) -> "PackedScenes":
        return cls(_Scene.pack(scenes))

    @classmethod
    def from_tables(cls, tables: Mapping[str, bytes]) -> "PackedScenes":
        return cls(_PackedScenes.from_bytes(dict(tables)))

    @cached_property
    def scenes(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("scenes"), dtype=_SCENES)

    @cached_property
    def nodes(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("nodes"), dtype=_NODES)

    @cached_property
    def values(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("values"), dtype=np.int32)

    @cached_property
    def node_programs(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("node_programs"), dtype=np.int32)

    @cached_property
    def edges(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("edges"), dtype=_EDGES)

    @cached_property
    def actions(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("actions"), dtype=np.int32).reshape(
            -1, 2
        )

    @cached_property
    def program_offsets(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("program_offsets"), dtype=np.int32)

    @cached_property
    def tokens(self) -> np.ndarray:
        return np.frombuffer(self.handle.table_view("tokens"), dtype=np.int32).reshape(
            -1, 2
        )

    def row(self, index: int) -> "SceneRow":
        return SceneRow(self, range(len(self.scenes))[index])


@dataclass(frozen=True)
class SceneRow:
    batch: PackedScenes
    index: int

    @property
    def bounds(self) -> np.void:
        return self.batch.scenes[self.index]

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
        bounds = self.bounds
        return self.batch.nodes[bounds["node_start"] : bounds["node_end"]]

    @property
    def edges(self) -> np.ndarray:
        bounds = self.bounds
        return self.batch.edges[bounds["edge_start"] : bounds["edge_end"]]

    @property
    def action_metadata(self) -> np.ndarray:
        bounds = self.bounds
        return self.batch.actions[bounds["action_start"] : bounds["action_end"]]

    @property
    def action_count(self) -> int:
        bounds = self.bounds
        return int(bounds["action_end"] - bounds["action_start"])

    @property
    def node_count(self) -> int:
        bounds = self.bounds
        return int(bounds["node_end"] - bounds["node_start"])

    @property
    def edge_count(self) -> int:
        bounds = self.bounds
        return int(bounds["edge_end"] - bounds["edge_start"])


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
    def turns(self) -> np.ndarray:
        return np.fromiter((row.turn for row in self.scenes), np.int32, len(self))

    @cached_property
    def action_counts(self) -> np.ndarray:
        return np.fromiter(
            (row.action_count for row in self.scenes), np.int32, len(self)
        )

    @cached_property
    def node_counts(self) -> np.ndarray:
        return np.fromiter((row.node_count for row in self.scenes), np.int64, len(self))

    @cached_property
    def edge_counts(self) -> np.ndarray:
        return np.fromiter((row.edge_count for row in self.scenes), np.int64, len(self))

    def tables(self) -> dict[str, bytes]:
        (scene,) = self.scenes
        assert len(scene.batch.scenes) == 1, "comparison needs one encoded decision"
        return scene.batch.handle.tables()

    def check_action_support(self, *, allow_empty: bool = False) -> None:
        counts = self.action_counts
        minimum = 0 if allow_empty else 1
        if ((counts < minimum) | (counts > self.action_capacity)).any():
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

    @property
    def rows(self) -> int:
        return len(self.scenes)

    def arrays(self, indexes: np.ndarray | None = None) -> SceneRows:
        if indexes is None:
            return SceneRows(tuple(self.scenes), self.action_capacity)
        return SceneRows(
            tuple(self.scenes[int(index)] for index in indexes), self.action_capacity
        )

    @property
    def memory_capacities(self) -> None:
        return None

    def selected_needs(self, indexes: np.ndarray) -> None:
        return None
