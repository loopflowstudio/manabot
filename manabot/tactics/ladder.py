"""Measure solver difficulty on the admitted deal: random trials and the heuristic."""

from typing import Literal, Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from manabot.infra.identity import StrictModel
from manabot.tactics.position import Position
from manabot.tactics.score import (
    baseline_seeds,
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
        return "heuristic_solvable" if self.heuristic.solved else "beyond_heuristic"


def run_ladder(
    position: Position, setup: managym.GameSetup, seed: int, *, node_limit: int
) -> Ladder:
    def count(kind: Literal["random", "heuristic"]) -> SolveCount:
        solver_seeds = baseline_seeds(kind, seed)
        solved = sum(
            score_deal(
                position,
                seed,
                setup,
                baseline_solver(kind, position, solver_seed),
                node_limit=node_limit,
            ).solved
            for solver_seed in solver_seeds
        )
        return SolveCount(solved=solved, trials=len(solver_seeds))

    return Ladder(random=count("random"), heuristic=count("heuristic"))
