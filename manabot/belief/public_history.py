"""Read viewer-relative groups and resolve their commit-board object joins."""

from dataclasses import dataclass
from functools import cached_property
from typing import TypedDict, cast

import numpy as np

from manabot.policy.prepare import OBJECT_KEYS
from manabot.policy.spans import RowSpans, batch_layout
import managym


class NativeGroups(TypedDict):
    cursor: int
    group_header: dict[str, list[int]]
    role_offsets: list[int]
    roles: dict[str, list[int]]
    pass_offsets: list[int]
    passes: dict[str, list[int]]
    boards: managym.ObservationBatch
    lands_played: list[int]


@dataclass(frozen=True)
class RoleObjects:
    definition: np.ndarray
    kind: np.ndarray
    seat: np.ndarray
    state: np.ndarray  # power, toughness, tapped


@dataclass(frozen=True)
class PublicGroups:
    """An immutable suffix captured before an own decision."""

    cursor: int
    header: dict[str, np.ndarray]
    role_offsets: np.ndarray
    roles: dict[str, np.ndarray]
    pass_offsets: np.ndarray
    passes: dict[str, np.ndarray]
    boards: managym.ObservationBatch
    lands_played: np.ndarray

    @cached_property
    def role_objects(self) -> RoleObjects:
        """Resolve one-based object references in their slice-local commit boards."""
        coords = self.roles["object"] - 1
        boards = np.repeat(self.header["board"], np.diff(self.role_offsets))
        definitions, kinds, seats = (np.zeros(len(coords), np.int64) for _ in range(3))
        state = np.zeros((len(coords), 3), np.float32)
        if not len(coords):
            return RoleObjects(definitions, kinds, seats, state)

        tables = self.boards.tables()
        layout = batch_layout(self.boards.layout)
        start = 0
        for key in OBJECT_KEYS:
            count = layout.shapes[key][0]
            found = np.flatnonzero((start <= coords) & (coords < start + count))
            local = coords[found] - start
            start += count
            if not len(found):
                continue
            if key.endswith("_player"):
                seats[found] = int(key.startswith("opponent_"))
                continue
            spans = board_spans(self.boards, key, tables=tables)
            rows = boards[found]
            if (local >= spans.counts[rows]).any():
                raise ValueError("public role references a missing commit-board object")
            records = spans.records[spans.offsets[rows] + local]
            if key.endswith("_cards"):
                seat = int(key.startswith("opponent_"))
                cards = board_spans(self.boards, "semantic_cards", tables=tables)
                definitions[found] = cards.records[
                    cards.offsets[2 * rows + seat] + local
                ]
                kinds[found] = 1
            else:
                definitions[found] = records["definition"]
                seat = 1 - records["is_mine"]
                kinds[found] = 2 if key.endswith("_permanents") else 3
            seats[found] = seat
            for column, name in enumerate(("power", "toughness", "tapped")):
                if name in (records.dtype.names or ()):
                    state[found, column] = records[name]
        if ((coords < 0) | (coords >= start)).any():
            raise ValueError("public role references an invalid object coordinate")
        return RoleObjects(definitions, kinds, seats, state)


def board_spans(
    boards: managym.ObservationBatch,
    key: str,
    *,
    tables: dict[str, tuple[bool, bytes, bytes]] | None = None,
) -> RowSpans:
    layout = batch_layout(boards.layout)
    source = boards.tables() if tables is None else tables
    return RowSpans.from_table(
        source[key], layout.records[key], layout.shapes[key], boards.batch_size
    )


def read_public_groups(
    env: managym.Env, layout: managym.ObservationLayout, viewer: int, since: int
) -> PublicGroups:
    raw = cast(
        NativeGroups, managym._managym._public_groups(env, layout, viewer, since=since)
    )

    def array(values: list[int]) -> np.ndarray:
        result = np.asarray(values, dtype=np.int64)
        result.flags.writeable = False
        return result

    return PublicGroups(
        raw["cursor"],
        {name: array(values) for name, values in raw["group_header"].items()},
        array(raw["role_offsets"]),
        {name: array(values) for name, values in raw["roles"].items()},
        array(raw["pass_offsets"]),
        {name: array(values) for name, values in raw["passes"].items()},
        raw["boards"],
        array(raw["lands_played"]),
    )
