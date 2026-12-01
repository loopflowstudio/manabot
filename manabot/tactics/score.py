"""Greedy checkpoint evaluation over injected deals.

The command selects and opens the backend. A policy is bound to the position's
decks once, then it sees only the ordinary acting viewer's policy input.
"""

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np

from manabot.belief.deck_belief import UniformDeckBelief
from manabot.belief.state import ViewerHistory
from manabot.env.observation import encode_policy_batch
from manabot.model.world import validate_agent_setup
from manabot.policy.protocol import BackendPolicy, InferenceScope
from manabot.sim.anchors import RandomMatchupPlayer
from manabot.sim.heuristic import HEURISTIC_VERSION, HeuristicPlayer
from manabot.sim.players import build_code_player
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import (
    Solver,
    build_position,
    commit,
    deck_issues,
    finished,
    matchup,
    solved,
    suite_format,
)
from manabot.tactics.position import Position
from manabot.tactics.proof import NODE_LIMIT, Search, villain_reply
import managym
from managym.decision import Observation

Baseline = Literal["random", "heuristic", "flat_mc"]
RANDOM_TRIALS = 32


@dataclass(frozen=True)
class DealResult:
    seed: int
    solved: bool
    line: tuple[PlayedAction, ...]


def flat_mc_solver(seed: int, belief: UniformDeckBelief) -> Solver:
    """Closed-decklist flat Monte Carlo: 8 sampled villain decks × 32 rollouts."""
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


def baseline_solver(kind: Baseline, position: Position, seed: int) -> Solver:
    if kind == "flat_mc":
        tla = not deck_issues(position, tla=True)
        return flat_mc_solver(seed, UniformDeckBelief(suite_format(tla=tla)))
    player = build_code_player({"kind": kind, "version": HEURISTIC_VERSION}, seed=seed)
    assert isinstance(player, (HeuristicPlayer, RandomMatchupPlayer))

    # Both scalar anchors read only the observation and ignore the Env wrapper.
    return cast(Solver, player.act)


def baseline_seeds(kind: Baseline, deal_seed: int) -> tuple[int, ...]:
    """Solver seeds for one position: random averages 32 trials, others play once."""
    return tuple(range(RANDOM_TRIALS)) if kind == "random" else (deal_seed,)


def score_deal(
    position: Position,
    seed: int,
    setup: managym.GameSetup,
    solver: Solver,
    *,
    node_limit: int = NODE_LIMIT,
) -> DealResult:
    play = build_position(position, seed, setup)
    search = Search(node_limit)
    while not finished(play, position):
        if len(play.line) >= 2_000:
            raise PositionError(f"{position.key}: exceeded 2,000 decisions")
        index = (
            solver(play.env, play.obs)
            if play.obs.agent.player_index == HERO
            else villain_reply(play, position, search)
        )
        play = commit(play, index)
    return DealResult(seed, solved(play, position), play.line)


def legal_argmax(logits: np.ndarray, legal: int) -> int:
    """The highest of the first `legal` logits; a non-finite one is a ValueError."""
    offered = logits[:legal]
    if not offered.size or not np.isfinite(offered).all():
        raise ValueError("forward returned non-finite legal logits")
    return int(offered.argmax())


def score_checkpoint(
    position: Position, seed: int, policy: BackendPolicy, inference: InferenceScope
) -> DealResult:
    """Play the checkpoint greedily as hero inside the caller's inference scope.

    Entering a scope caches the card programs, so a caller scoring many
    positions holds one scope for all of them. Non-finite legal logits raise.
    """
    space = policy.observation_space
    if (
        policy.belief_count_buckets
        or policy.config.decision_memory != "none"
        or space.config.max_decision_records
        or space.config.decision_memory_include_own
    ):
        raise ValueError(
            "tactics requires a checkpoint without belief or decision memory"
        )
    setup = matchup(position)
    validate_agent_setup(policy, setup)

    def greedy(_env: managym.Env, obs: managym.Observation) -> int:
        batch = encode_policy_batch(space, [obs])
        return legal_argmax(inference.infer(batch).logits[0], batch.action_counts[0])

    return score_deal(position, seed, setup, greedy)
