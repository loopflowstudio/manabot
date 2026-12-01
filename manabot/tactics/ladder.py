"""Measure solver difficulty on the same closed deals as the controls."""

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from pydantic import NonNegativeInt, PositiveInt, model_validator

from manabot.belief.deck_belief import UniformDeckBelief
from manabot.belief.state import ViewerHistory
from manabot.infra.identity import StrictModel
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.tactics.choices import HERO
from manabot.tactics.play import Solver
from manabot.tactics.position import Position
from manabot.tactics.proof import NODE_LIMIT
from manabot.tactics.score import code_solver, score_deal
import managym
from managym.decision import Observation

Band = Literal["search_solvable", "beyond_flat_mc"]
RANDOM_TRIALS = 32
RANDOM_CEILING = 0.20
SEARCH_FLOOR = 0.80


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
    flat_mc: SolveCount

    @property
    def band(self) -> Band:
        return (
            "search_solvable" if self.flat_mc.rate >= SEARCH_FLOOR else "beyond_flat_mc"
        )


def flat_mc_solver(seed: int, belief: UniformDeckBelief) -> Solver:
    rng = np.random.default_rng(seed)

    def act(env: managym.Env, _obs: managym.Observation) -> int:
        if env.action_count() == 1:
            return 0
        viewer = Observation.from_json(env.semantic_observation_json(HERO))
        result = closed_flat_mc_scores(
            env,
            belief,
            ViewerHistory.from_observation(viewer),
            decks=8,
            rollouts=32,
            seed=int(rng.integers(0, 2**63)),
        )
        return max(range(len(result.scores)), key=result.scores.__getitem__)

    return act


def solve_count(
    position: Position,
    setup: managym.GameSetup,
    trials: Sequence[tuple[int, Solver]],
    node_limit: int,
) -> SolveCount:
    """Count the (deal seed, solver) trials that reach the position's goal."""
    solved = sum(
        score_deal(position, seed, setup, solver, node_limit=node_limit).solved
        for seed, solver in trials
    )
    return SolveCount(solved=solved, trials=len(trials))


def score_random(
    position: Position,
    setup: managym.GameSetup,
    seeds: Sequence[int],
    *,
    node_limit: int = NODE_LIMIT,
) -> SolveCount:
    """Spread the random trials across the proved deals."""
    trials = [
        (seeds[trial % len(seeds)], code_solver("random", trial))
        for trial in range(RANDOM_TRIALS)
    ]
    return solve_count(position, setup, trials, node_limit)


def score_heuristic(
    position: Position,
    setup: managym.GameSetup,
    seeds: Sequence[int],
    *,
    node_limit: int = NODE_LIMIT,
) -> SolveCount:
    trials = [(seed, code_solver("heuristic", seed)) for seed in seeds]
    return solve_count(position, setup, trials, node_limit)


def run_ladder(
    position: Position,
    setup: managym.GameSetup,
    seeds: Sequence[int],
    deck_format: managym.format.Limited,
    *,
    node_limit: int,
) -> Ladder:
    belief = UniformDeckBelief(deck_format)
    return Ladder(
        random=score_random(position, setup, seeds, node_limit=node_limit),
        heuristic=score_heuristic(position, setup, seeds, node_limit=node_limit),
        flat_mc=solve_count(
            position,
            setup,
            [(seed, flat_mc_solver(seed, belief)) for seed in seeds],
            node_limit,
        ),
    )
