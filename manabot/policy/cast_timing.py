"""Classify priority decisions with a spell cast and a pass available."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np

from manabot.policy.spans import ObservationSelection, RowSpans, batch_layout
from manabot.scene.input import scene_columns
from manabot.scene.rows import SceneRows
from managym import ObservationBatch
from managym.enums import ActionEnum, PhaseEnum as Phase

CastTimingBucket = Literal["main1", "main2", "opponent_turn"]
CAST_TIMING_BUCKETS: tuple[CastTimingBucket, ...] = ("main1", "main2", "opponent_turn")
_PHASE_FIELDS = tuple((phase, f"phase_{phase.name.lower()}") for phase in Phase)


@cache
def _scene_timing_layout(
    card_frames: bool,
) -> tuple[tuple[int, int], int, int, int]:
    """Resolve Player(is_viewer, active) and Turn(phase) columns from the native schema."""
    player_kind: tuple[int, int] | None = None
    viewer_col = active_col = phase_col = -1
    for kind, fields in scene_columns(card_frames):
        names = [name for name, *_ in fields]
        if "is_viewer" in names and "active" in names:
            player_kind = kind
            viewer_col = names.index("is_viewer")
            active_col = names.index("active")
        if "phase" in names:
            phase_col = names.index("phase")
    if player_kind is None or phase_col < 0:
        raise ValueError("Scene layout is missing player or turn timing columns")
    return player_kind, viewer_col, active_col, phase_col


def cast_timing(
    is_active: bool, phase: Phase | None, offers_cast: bool, offers_pass: bool
) -> CastTimingBucket | None:
    """Return the timing bucket for a choice between casting and passing."""
    if offers_cast and offers_pass:
        if not is_active:
            return "opponent_turn"
        if phase == Phase.PRECOMBAT_MAIN:
            return "main1"
        if phase == Phase.POSTCOMBAT_MAIN:
            return "main2"
    return None


@dataclass(frozen=True)
class CastOpportunity:
    row: int
    bucket: CastTimingBucket
    # Views over the native legal prefix, indexed by action slot.
    casts: np.ndarray
    passes: np.ndarray


def _scene_cast_opportunities(
    observations: SceneRows, indexes: Iterable[int]
) -> Iterator[CastOpportunity]:
    for index in indexes:
        scene = observations.scenes[index]
        kinds = scene.action_metadata[:, 0]
        casts = kinds == ActionEnum.PRIORITY_CAST_SPELL
        passes = kinds == ActionEnum.PRIORITY_PASS_PRIORITY
        if not (casts.any() and passes.any()):
            continue
        (player_code, player_value), viewer_col, active_col, phase_col = (
            _scene_timing_layout(scene.card_frames)
        )
        nodes = scene.nodes
        values = scene.batch.values
        turn_node = nodes[scene.turn]
        phase_code = int(values[int(turn_node["value_start"]) + phase_col])
        phase = Phase(phase_code - 1) if phase_code > 0 else None
        is_active: bool | None = None
        player_indices = np.flatnonzero(
            (nodes["kind"] == player_code) & (nodes["value"] == player_value)
        )
        for node_index in player_indices:
            start = int(nodes[node_index]["value_start"])
            if values[start + viewer_col] != 0:
                is_active = bool(values[start + active_col])
                break
        if is_active is None:
            raise ValueError("Scene decision is missing its viewer player node")
        bucket = cast_timing(is_active, phase, True, True)
        if bucket is not None:
            yield CastOpportunity(index, bucket, casts, passes)


def cast_opportunities(
    observations: ObservationSelection | SceneRows,
    indexes: Iterable[int] | None = None,
) -> Iterator[CastOpportunity]:
    """Yield choices between casting and passing in the requested row order."""
    if isinstance(observations, SceneRows):
        yield from _scene_cast_opportunities(
            observations,
            range(len(observations)) if indexes is None else indexes,
        )
        return
    sources: dict[ObservationBatch, dict[str, RowSpans]] = {}
    if indexes is None:
        indexes = range(len(observations.coordinates))
    for index in indexes:
        batch, row = observations.coordinates[index]
        if batch not in sources:
            tables, layout = batch.tables(), batch_layout(batch.layout)
            sources[batch] = {
                key: RowSpans.from_table(
                    tables[key],
                    layout.records[key],
                    layout.shapes[key],
                    batch.batch_size,
                )
                for key in ("actions", "agent_player")
            }
        actions = sources[batch]["actions"]
        start, stop = actions.offsets[row : row + 2]
        offers = actions.records[start:stop]
        players = sources[batch]["agent_player"]
        player = players.records[players.offsets[row]]
        phase = next((phase for phase, name in _PHASE_FIELDS if player[name]), None)
        casts, passes = offers["cast_spell"], offers["pass_priority"]
        bucket = cast_timing(
            bool(player["is_active"]), phase, casts.any(), passes.any()
        )
        if bucket is not None:
            yield CastOpportunity(index, bucket, casts, passes)


def sampled_pass_timing(
    observations: ObservationSelection | SceneRows, action_types: np.ndarray
) -> np.ndarray:
    """Timing bucket for each sampled pass with a cast available, in flat row order."""
    # Native priority puts every cast before pass, even with a truncated prefix.
    passes = np.flatnonzero(action_types == ActionEnum.PRIORITY_PASS_PRIORITY)
    buckets = np.full(action_types.size, None, dtype=object)
    for choice in cast_opportunities(observations, passes):
        buckets[choice.row] = choice.bucket
    return buckets
