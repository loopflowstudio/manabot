"""Classify priority decisions with a spell cast and a pass available."""

from typing import Literal

import numpy as np

from manabot.policy.spans import ObservationSelection, RowSpans, batch_layout
from managym import ObservationBatch
from managym.enums import PhaseEnum as Phase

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


def cast_timing_rows(
    observations: ObservationSelection, indexes: np.ndarray
) -> list[CastTimingBucket | None]:
    """Read timing in index order from the retained native action prefixes."""
    sources: dict[ObservationBatch, dict[str, RowSpans]] = {}
    buckets: list[CastTimingBucket | None] = []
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
        buckets.append(
            cast_timing(
                bool(player["is_active"]),
                phase,
                bool(offers["cast_spell"].any()),
                bool(offers["pass_priority"].any()),
            )
        )
    return buckets
