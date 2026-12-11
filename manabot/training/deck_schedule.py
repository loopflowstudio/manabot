"""Group weights for new self-play games, derived from the update clock.

The schedule owns no decks or runtime state. Groups name the contiguous
groups in a run's deck source, in roster order.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Annotated

import numpy as np
from pydantic import Field, model_validator

from manabot.infra.identity import StrictModel


class DeckStage(StrictModel):
    name: str = Field(min_length=1)
    weights: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...]
    updates: Annotated[int, Field(ge=1)] | None
    blend_updates: int = Field(default=10, ge=0)

    @model_validator(mode="after")
    def valid_stage(self) -> DeckStage:
        total = sum(self.weights)
        if not isfinite(total) or total <= 0:
            raise ValueError("stage weights must have a finite positive sum")
        if self.updates is not None and self.blend_updates > self.updates:
            raise ValueError("blend_updates cannot exceed the stage length")
        return self


class DeckSchedule(StrictModel):
    groups: tuple[str, ...] = Field(min_length=1)
    stages: tuple[DeckStage, ...] = Field(min_length=1)
    same_group_prob: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_schedule(self) -> DeckSchedule:
        if any(not group.strip() for group in self.groups) or len(
            set(self.groups)
        ) != len(self.groups):
            raise ValueError("deck schedule groups must be nonempty and unique")
        if any(len(stage.weights) != len(self.groups) for stage in self.stages):
            raise ValueError("stage weights must align with deck schedule groups")
        if any(stage.updates is None for stage in self.stages[:-1]) or (
            self.stages[-1].updates is not None
        ):
            raise ValueError("only the last deck stage must have updates=None")
        return self


def _stage_at(schedule: DeckSchedule, update: int) -> tuple[int, int]:
    """Return the zero-based stage and its one-based elapsed update."""
    if update < 1:
        raise ValueError("update must be positive")
    for index, stage in enumerate(schedule.stages):
        if stage.updates is None or update <= stage.updates:
            return index, update
        update -= stage.updates
    raise AssertionError("the last stage has no end")


def active_stage(schedule: DeckSchedule, update: int) -> int:
    """Zero-based stage index at the given one-based update."""
    return _stage_at(schedule, update)[0]


# Metric names use these strings; per-row cohort codes index them (-1 is none).
COHORTS = ("old", "new")


@dataclass(frozen=True)
class StageCohorts:
    """Groups an update's stage inherited (`old`) and introduced (`new`)."""

    stage: int
    stage_start_update: int
    old_groups: tuple[int, ...]
    new_groups: tuple[int, ...]


def stage_cohorts(schedule: DeckSchedule, update: int) -> StageCohorts:
    """Partition the groups at the one-based update by when a stage first used them.

    A replaced group stays `old`, so retention of it remains measurable.
    """
    stage = active_stage(schedule, update)
    earlier = schedule.stages[:stage]
    seen = {g for past in earlier for g, w in enumerate(past.weights) if w > 0}
    return StageCohorts(
        stage=stage,
        stage_start_update=1 + sum(past.updates or 0 for past in earlier),
        old_groups=tuple(sorted(seen)),
        new_groups=tuple(
            g
            for g, w in enumerate(schedule.stages[stage].weights)
            if w > 0 and g not in seen
        ),
    )


def classify_cohort_rows(
    schedule: DeckSchedule, update: int, deck_groups: np.ndarray
) -> np.ndarray:
    """Each row's `COHORTS` index from its acting seat's deck group."""
    old = stage_cohorts(schedule, update).old_groups
    codes = np.where(np.isin(deck_groups, old), 0, 1)
    return np.where(deck_groups < 0, -1, codes).astype(np.int8)


def _normalized(weights: tuple[float, ...]) -> tuple[float, ...]:
    total = sum(weights)
    return tuple(weight / total for weight in weights)


def active_group_weights(schedule: DeckSchedule, update: int) -> tuple[float, ...]:
    """Mix normalized stage targets for the one-based update about to run."""
    index, elapsed = _stage_at(schedule, update)
    stage = schedule.stages[index]
    target = _normalized(stage.weights)
    if index == 0 or elapsed >= stage.blend_updates:
        return target
    previous = _normalized(schedule.stages[index - 1].weights)
    alpha = elapsed / stage.blend_updates
    return tuple(
        (1.0 - alpha) * start + alpha * end
        for start, end in zip(previous, target, strict=True)
    )
