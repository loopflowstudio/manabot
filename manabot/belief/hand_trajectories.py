"""Viewer-safe native rows and supervised hand targets from closed-game journals."""

from dataclasses import dataclass

import numpy as np

from manabot.belief.deck_belief import FormatCards
from manabot.belief.deck_gameplay import InvalidClosedGame, replay_closed_game
from manabot.belief.hand_prediction import (
    HandConditions,
    hand_conditions,
    validate_target,
)
from manabot.env.memory_store import (
    MEMORY_FIELDS,
    MemoryStore,
    PrefixIdentity,
    RetainedMemory,
)
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.policy.spans import ObservationSelection
import managym
from managym.enums import ZoneEnum
from managym.recording import GameInputs


@dataclass(frozen=True, slots=True)
class HandTrajectoryRoot:
    decision_index: int
    turn: int
    observation: ObservationSelection
    conditions: HandConditions
    target: np.ndarray  # Unknown copies only, on the format axis


@dataclass(frozen=True, slots=True)
class HandTrajectory:
    game_key: str
    roots: tuple[HandTrajectoryRoot, ...]
    capacity_overflows: int


def extract_hand_trajectory(
    game: GameInputs,
    cards: FormatCards,
    space: ObservationSpace,
    *,
    game_key: str,
    rng: np.random.Generator,
    roots_per_seat: int = 8,
    skip_trivial: bool = True,
) -> HandTrajectory | None:
    """Sample roots across a complete game and retain viewer rows before labels."""
    if roots_per_seat < 1:
        raise ValueError("roots_per_seat must be positive")
    names = set(cards.names)
    if any(
        (player.decklist.keys() | player.sideboard.keys()) - names
        for player in game.players
    ):
        return None
    candidates: tuple[list[HandTrajectoryRoot], list[HandTrajectoryRoot]] = ([], [])
    stride = max(1, len(game.actions) // (4 * roots_per_seat))
    offsets = rng.integers(stride, size=2)
    seen = [0, 0]
    capacity_overflows = 0
    store = (
        MemoryStore(tuple(space.shapes[key][0] for key in MEMORY_FIELDS))
        if space.config.max_decision_records
        else None
    )
    try:
        for index, env, obs, _ in replay_closed_game(
            game,
            skip_trivial=skip_trivial,
            decision_memory=bool(
                space.config.max_decision_records
                or space.config.decision_memory_include_own
            ),
            decision_memory_include_own=space.config.decision_memory_include_own,
        ):
            opponent = obs.opponent
            if opponent.zone_counts[int(ZoneEnum.HAND)] <= sum(
                opponent.known_hand.values()
            ):
                continue
            viewer = 0 if obs.agent.player_index == 0 else 1
            pick = seen[viewer] % stride == offsets[viewer]
            seen[viewer] += 1
            if not pick:
                continue
            try:
                batch = encode_policy_batch(space, [obs])
            except managym.ObservationCapacity:
                # The journal used a playing policy that could visit this
                # position. Exclude the inadmissible row without truncating it.
                capacity_overflows += 1
                continue
            observation = ObservationSelection(space, ((batch, 0),))
            if store is not None:
                prefix = store.capture(
                    observation, 0, PrefixIdentity(game_key, viewer, "journal")
                )
                observation = ObservationSelection(
                    space,
                    ((batch.blank_decision_memory(), 0),),
                    RetainedMemory((prefix,), store.capacities),
                )
            label = game.players[1 - viewer]
            try:
                branch = env.hypothesize_decklist(
                    env.known_decklist(viewer),
                    managym.Deck(label.decklist, label.sideboard),
                    int(rng.integers(2**63)),
                )
            except (managym.InfeasibleHypothesis, managym.SamplingExhausted):
                continue
            conditioned = hand_conditions(
                cards, label.decklist, branch.hidden_hand_constraints_json(viewer)
            )
            if conditioned is None:
                continue
            conditions, hidden_size = conditioned
            if hidden_size == 0:
                continue
            snapshot = env.hand_snapshot(1 - viewer)
            target = cards.counts(dict(snapshot.cards)) - conditions.known_hand
            validate_target(conditions.available, target)
            if target.sum() != hidden_size:
                raise ValueError("recorded hand has a different number of hidden cards")
            candidates[viewer].append(
                HandTrajectoryRoot(
                    index, int(obs.turn.turn_number), observation, conditions, target
                )
            )
    except InvalidClosedGame:
        return None

    roots = []
    for seat in candidates:
        keep = rng.permutation(len(seat))[:roots_per_seat]
        roots.extend(seat[index] for index in sorted(keep))
    return HandTrajectory(game_key, tuple(roots), capacity_overflows)
