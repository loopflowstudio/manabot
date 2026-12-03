"""Map recorded same-viewer decisions to the counters used by lambda returns."""

from typing import Literal

import numpy as np

from managym.enums import ActionEnum

Clock = Literal["decision", "own-turn", "phase-segment", "game-turn", "non-pass"]
ENGINE_CLOCKS = ("own-turn", "phase-segment", "game-turn")


def trace_name(clock: Clock, lam: float) -> str:
    """Name a trace in probe output and fork scale declarations."""
    return f"{clock}-{lam:.2f}"


def clock_counter(
    clock: Clock,
    readings: np.ndarray | None,
    action_types: np.ndarray | None,
) -> np.ndarray | None:
    """Select a [T,E] counter from native readings or count earlier non-pass actions."""
    if clock == "decision":
        return None
    if readings is None:
        raise ValueError(f"{clock} lambda requires collected clock readings")
    if clock == "non-pass":
        if action_types is None or action_types.shape != readings.shape[:-1]:
            raise ValueError("non-pass lambda requires sampled action types [T,E]")
        counter = np.zeros(action_types.shape, dtype=np.int64)
        # The action on row t advances the counter read on row t+1.
        np.cumsum(
            action_types[:-1] != ActionEnum.PRIORITY_PASS_PRIORITY,
            axis=0,
            out=counter[1:],
        )
        return counter
    return readings[..., ENGINE_CLOCKS.index(clock)]
