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
from manabot.tactics.adversary import NODE_LIMIT, Search, adversary, refute
from manabot.tactics.choices import HERO, PlayedAction, PositionError
from manabot.tactics.play import (
    Play,
    Solver,
    build_worlds,
    commit,
    deck_issues,
    finished,
    hero_view_key,
    matchup,
    solved,
    suite_format,
)
from manabot.tactics.position import Hand, Position
import managym
from managym import ActionEnum as ActionType
from managym.decision import Observation

Baseline = Literal["random", "heuristic", "flat_mc"]
RANDOM_TRIALS = 32


@dataclass(frozen=True)
class DealResult:
    """One trial; on `playing_around`, solved only if every world is won.

    `line` is the first lost world's play (else the first world's), and
    `lost_hands` names the villain hand of each lost world.
    """

    seed: int
    solved: bool
    line: tuple[PlayedAction, ...]
    lost_hands: tuple[Hand, ...] = ()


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
    worlds = build_worlds(position, seed, setup)
    ended = score_worlds(worlds, position, solver, Search(node_limit))
    lost = [play for play in ended if not solved(play, position)]
    return DealResult(
        seed,
        not lost,
        (lost[0] if lost else ended[0]).line,
        tuple(play.root_hand for play in lost if play.root_hand),
    )


def check_length(play: Play, position: Position) -> None:
    if len(play.line) >= 2_000:
        raise PositionError(f"{position.key}: exceeded 2,000 decisions")


def passive_hero(obs: managym.Observation) -> int:
    """Attack with every creature and pass; never cast, activate or play a land."""
    actions = obs.action_space.actions
    for wanted in (
        lambda a: a.action_type == ActionType.DECLARE_ATTACKER and a.declared is True,
        lambda a: a.action_type == ActionType.PRIORITY_PASS_PRIORITY,
        lambda a: a.action_type == ActionType.DECLINE_CHOICE or a.declared is False,
    ):
        for index, action in enumerate(actions):
            if wanted(action):
                return index
    return 0


def passive_rollout(play: Play, position: Position, search: Search) -> Play:
    """Play a passive hero against the native heuristic villain to the deadline."""
    heuristic = managym.Heuristic()
    while not finished(play, position):
        search.visit()
        choose = (
            passive_hero
            if play.obs.agent.player_index == HERO
            else heuristic.select_action
        )
        play = commit(play, choose(play.obs))
    return play


def villain_reply(play: Play, position: Position, search: Search) -> int:
    """Choose the scoring villain's reply from the current state alone.

    A hero without a forced win meets the proved refutation; the shared table
    makes the repeat search after each hero move a lookup. A hero who still
    wins meets the first reply under which a hero that only attacks and passes
    misses the deadline, so a solve has to answer the threat; failing that,
    the native heuristic replies. The authored reference line never chooses a
    villain move: `prove` does not require its villain moves to threaten.
    """
    outcome = adversary(play, position, search)
    if not outcome.won:
        return outcome.line[len(play.line)].index
    for index in range(len(play.obs.action_space.actions)):
        rollout = passive_rollout(commit(play.fork(), index), position, search)
        if not solved(rollout, position):
            return index
    return managym.Heuristic().select_action(play.obs)


def play_out(play: Play, position: Position, solver: Solver, search: Search) -> Play:
    """Play one world to its end: the solver as hero, the scoring villain against it."""
    while not finished(play, position):
        check_length(play, position)
        index = (
            solver(play.env, play.obs)
            if play.obs.agent.player_index == HERO
            else villain_reply(play, position, search)
        )
        play = commit(play, index)
    return play


def score_worlds(
    worlds: tuple[Play, ...], position: Position, solver: Solver, search: Search
) -> tuple[Play, ...]:
    """Play every world at once against a villain that conceals when that refutes.

    Worlds the hero cannot tell apart form a belief: the solver chooses once
    from the shared view and the index applies in each. When that action
    loses the belief, villain follows the proof's refutation in the worlds
    it needs, which may mean passing with the card it holds; otherwise each
    world's villain replies alone. Worlds that the hero can tell apart then
    continue separately.
    """
    ended: dict[Hand, Play] = {}
    pending = [list(worlds)]
    while pending:
        belief = pending.pop()
        if len(belief) == 1:
            (play,) = belief
            ended[play.root_hand] = play_out(play, position, solver, search)
            continue
        lead = belief[0]
        check_length(lead, position)
        index = solver(lead.env, lead.obs)
        after = [commit(play, index) for play in belief]
        refutation = refute(after, position, search, events=True)
        replies = refutation.replies if refutation is not None else {}
        groups: dict[str, list[Play]] = {}
        for play in after:
            if play.root_hand in replies:
                for reply in replies[play.root_hand]:
                    play = commit(play, reply)
            else:
                while (
                    not finished(play, position) and play.obs.agent.player_index != HERO
                ):
                    check_length(play, position)
                    play = commit(play, villain_reply(play, position, search))
            if finished(play, position):
                ended[play.root_hand] = play
            else:
                key = hero_view_key(play.obs, events=True)
                groups.setdefault(key, []).append(play)
        pending.extend(reversed(groups.values()))
    return tuple(ended[play.root_hand] for play in worlds)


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
