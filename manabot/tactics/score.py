"""Greedy checkpoint evaluation over injected deals.

The command selects and opens the backend. A policy is bound to the position's
decks once, then it sees only the ordinary acting viewer's policy input.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from manabot.env.env import Env
from manabot.env.observation import encode_policy_batch
from manabot.model.world import validate_agent_setup
from manabot.policy.protocol import BackendPolicy
from manabot.sim.anchors import RandomMatchupPlayer
from manabot.sim.heuristic import HEURISTIC_VERSION, HeuristicPlayer
from manabot.sim.players import build_code_player_spec
from manabot.tactics.choices import PlayedAction
from manabot.tactics.play import Solver, build_position, finish, matchup, solved
from manabot.tactics.position import Position
import managym

Baseline = Literal["random", "heuristic"]


@dataclass(frozen=True)
class DealResult:
    seed: int
    solved: bool
    line: tuple[PlayedAction, ...]


def code_solver(kind: Baseline, seed: int) -> Solver:
    player = build_code_player_spec(
        {"kind": kind, "version": HEURISTIC_VERSION}, seed=seed
    )
    assert isinstance(player, (HeuristicPlayer, RandomMatchupPlayer))

    def act(env: managym.Env, obs: managym.Observation) -> int:
        # These two scalar anchors ignore their compatibility Env argument.
        return player.act(cast(Env, env), obs)

    return act


def score_deal(
    position: Position, seed: int, setup: managym.GameSetup, solver: Solver
) -> DealResult:
    play = finish(build_position(position, seed, setup), position, solver)
    return DealResult(seed, solved(play, position), play.line)


def score_checkpoint(
    position: Position, seeds: Sequence[int], policy: BackendPolicy
) -> list[DealResult]:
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

    with policy.inference_scope() as inference:

        def greedy(_env: managym.Env, obs: managym.Observation) -> int:
            batch = encode_policy_batch(space, [obs])
            return int(inference.infer(batch).logits[0].argmax())

        return [score_deal(position, seed, setup, greedy) for seed in seeds]
