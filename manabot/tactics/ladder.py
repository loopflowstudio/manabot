"""Measure solver difficulty on the proved deals: random trials and the heuristic."""

from collections.abc import Sequence
from typing import Literal, Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from manabot.infra.identity import StrictModel
from manabot.tactics.position import Position
from manabot.tactics.proof import NODE_LIMIT
from manabot.tactics.score import (
    RANDOM_TRIALS,
    Baseline,
    baseline_solver,
    score_deal,
)
import managym

Band = Literal["heuristic_solvable", "beyond_heuristic"]
RANDOM_CEILING = 0.20


class SolveCount(StrictModel):
    solved: NonNegativeInt
    trials: PositiveInt

    @model_validator(mode="after")
    def check_count(self) -> Self:
        if self.solved > self.trials:
            raise ValueError("solved count exceeds trials")
        return self

    @property
    def rate(self) -> float:
        return self.solved / self.trials


class Ladder(StrictModel):
    random: SolveCount
    heuristic: SolveCount

    @property
    def band(self) -> Band:
        return (
            "heuristic_solvable"
            if self.heuristic.solved == self.heuristic.trials
            else "beyond_heuristic"
        )


def baseline_trials(kind: Baseline, seeds: Sequence[int]) -> list[tuple[int, int]]:
    """(deal seed, solver seed) pairs: random trials spread across the proved deals."""
    if kind == "random":
        return [(seeds[trial % len(seeds)], trial) for trial in range(RANDOM_TRIALS)]
    return [(seed, seed) for seed in seeds]


def solve_count(
    position: Position,
    setup: managym.GameSetup,
    seeds: Sequence[int],
    kind: Baseline,
    *,
    node_limit: int = NODE_LIMIT,
) -> SolveCount:
    """Count the baseline's trials that reach the position's goal."""
    trials = baseline_trials(kind, seeds)
    solved = sum(
        score_deal(
            position,
            seed,
            setup,
            baseline_solver(kind, position, solver_seed),
            node_limit=node_limit,
        ).solved
        for seed, solver_seed in trials
    )
    return SolveCount(solved=solved, trials=len(trials))


def run_ladder(
    position: Position,
    setup: managym.GameSetup,
    seeds: Sequence[int],
    *,
    node_limit: int = NODE_LIMIT,
) -> Ladder:
    return Ladder(
        random=solve_count(position, setup, seeds, "random", node_limit=node_limit),
        heuristic=solve_count(
            position, setup, seeds, "heuristic", node_limit=node_limit
        ),
    )
