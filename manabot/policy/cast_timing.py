"""Classify priority decisions with a spell cast and a pass available."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from manabot.policy.spans import ObservationSelection, RowSpans, batch_layout
from managym import ObservationBatch
from managym.enums import ActionEnum, PhaseEnum as Phase

CastTimingBucket = Literal["main1", "main2", "opponent_turn"]
CAST_TIMING_BUCKETS: tuple[CastTimingBucket, ...] = ("main1", "main2", "opponent_turn")
_PHASE_FIELDS = tuple((phase, f"phase_{phase.name.lower()}") for phase in Phase)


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


def cast_opportunities(
    observations: ObservationSelection, indexes: Iterable[int] | None = None
) -> Iterator[CastOpportunity]:
    """Yield choices between casting and passing in the requested row order."""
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
    observations: ObservationSelection, action_types: np.ndarray
) -> np.ndarray:
    """Timing bucket for each sampled pass with a cast available, in flat row order."""
    # Native priority puts every cast before pass, even with a truncated prefix.
    passes = np.flatnonzero(action_types == ActionEnum.PRIORITY_PASS_PRIORITY)
    buckets = np.full(action_types.size, None, dtype=object)
    for choice in cast_opportunities(observations, passes):
        buckets[choice.row] = choice.bucket
    return buckets
