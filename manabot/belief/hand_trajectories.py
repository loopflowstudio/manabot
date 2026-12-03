"""Viewer-safe native rows and supervised hand targets from closed-game journals."""

from dataclasses import dataclass

import numpy as np

from manabot.belief.deck_gameplay import InvalidClosedGame, replay_closed_game
from manabot.belief.hand_prediction import (
    HandConditions,
    hand_conditions,
)
from manabot.belief.public_history import PublicGroups, read_public_groups
from manabot.env.memory_store import (
    MEMORY_FIELDS,
    MemoryStore,
    PrefixIdentity,
    RetainedMemory,
)
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.policy.spans import ObservationSelection, RowSpans, batch_layout
import managym
from managym.enums import ZoneEnum
from managym.recording import GameInputs


@dataclass(frozen=True, slots=True)
class HandTrajectoryRoot:
    decision_index: int
    turn: int
    observation: ObservationSelection
    conditions: HandConditions
    target: np.ndarray  # Unknown copies only, on the root card axis
    viewer: int = -1
    step: int = -1


@dataclass(frozen=True, slots=True)
class RecordedChoice:
    features: np.ndarray
    definitions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class HistoryStep:
    observation: ObservationSelection
    delta: PublicGroups
    turn: int
    decision_index: int
    action: RecordedChoice | None = None


@dataclass(frozen=True, slots=True)
class HandTrajectory:
    game_key: str
    roots: tuple[HandTrajectoryRoot, ...]
    capacity_overflows: int
    history: tuple[tuple[HistoryStep, ...], tuple[HistoryStep, ...]] = ((), ())


def extract_hand_trajectory(
    game: GameInputs,
    space: ObservationSpace,
    *,
    game_key: str,
    rng: np.random.Generator,
    roots_per_seat: int = 8,
    skip_trivial: bool = True,
    capture_history: bool = False,
    capture_choices: bool = False,
) -> HandTrajectory | None:
    """Sample roots across a complete game and retain viewer rows before labels."""
    if roots_per_seat < 1:
        raise ValueError("roots_per_seat must be positive")
    candidates: tuple[list[HandTrajectoryRoot], list[HandTrajectoryRoot]] = ([], [])
    stride = max(1, len(game.actions) // (4 * roots_per_seat))
    offsets = rng.integers(stride, size=2)
    seen = [0, 0]
    history: tuple[list[HistoryStep], list[HistoryStep]] = ([], [])
    cursors = [0, 0]
    capacity_overflows = 0
    store = (
        MemoryStore(tuple(space.shapes[key][0] for key in MEMORY_FIELDS))
        if space.config.max_decision_records
        else None
    )
    try:
        for index, env, obs, action in replay_closed_game(
            game,
            skip_trivial=skip_trivial,
            decision_memory=bool(
                space.config.max_decision_records
                or space.config.decision_memory_include_own
            ),
            decision_memory_include_own=space.config.decision_memory_include_own,
            public_facts=capture_history,
        ):
            viewer = int(obs.agent.player_index)
            opponent = obs.opponent
            eligible = opponent.zone_counts[int(ZoneEnum.HAND)] > sum(
                opponent.known_hand.values()
            )
            pick = eligible and seen[viewer] % stride == offsets[viewer]
            seen[viewer] += int(eligible)
            if not pick and not capture_history:
                continue
            try:
                batch = encode_policy_batch(space, [obs])
            except managym.ObservationCapacity:
                # The journal used a playing policy that could visit this
                # position. Exclude the inadmissible row without truncating it.
                capacity_overflows += 1
                if capture_history:
                    return HandTrajectory(game_key, (), capacity_overflows)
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
            if capture_history:
                try:
                    delta = read_public_groups(
                        env, space.layout, viewer, cursors[viewer]
                    )
                except managym.ObservationCapacity:
                    return HandTrajectory(game_key, (), capacity_overflows + 1)
                choice = None
                if capture_choices:
                    selected = obs.action_space.actions[action]
                    focus = selected.focus
                    objects = {
                        obj.id: obj.registry_key
                        for obj in (
                            *obs.agent_cards,
                            *obs.opponent_cards,
                            *obs.agent_permanents,
                            *obs.opponent_permanents,
                        )
                        if obj.id in focus
                    }
                    objects.update(
                        (card.candidate_id, card.registry_key)
                        for card in obs.agent_sideboard
                        if card.candidate_id in focus
                    )
                    objects.update(
                        (stack.stack_object_id, stack.source_card_registry_key or 0)
                        for stack in obs.stack_objects
                        if stack.stack_object_id in focus
                    )
                    actions = RowSpans.from_table(
                        batch.tables()["actions"],
                        batch_layout(space.layout).records["actions"],
                        space.shapes["actions"],
                        1,
                    )
                    choice = RecordedChoice(
                        actions.features()[action].copy(),
                        (
                            *[objects.get(key, 0) for key in focus],
                            selected.name_definition or 0,
                        ),
                    )
                history[viewer].append(
                    HistoryStep(
                        observation,
                        delta,
                        int(obs.turn.turn_number),
                        index,
                        choice,
                    )
                )
                cursors[viewer] = delta.cursor
            if not pick:
                continue
            label = game.players[1 - viewer]
            try:
                branch = env.hypothesize_decklist(
                    env.known_decklist(viewer),
                    managym.Deck(label.decklist, label.sideboard),
                    int(rng.integers(2**63)),
                )
            except (managym.InfeasibleHypothesis, managym.SamplingExhausted):
                continue
            conditions = hand_conditions(
                label.decklist, branch.hidden_hand_constraints_json(viewer)
            )
            if conditions is None or conditions.hidden_size == 0:
                continue
            snapshot = env.hand_snapshot(1 - viewer)
            target = conditions.target(dict(snapshot.cards))
            candidates[viewer].append(
                HandTrajectoryRoot(
                    index,
                    int(obs.turn.turn_number),
                    observation,
                    conditions,
                    target,
                    viewer if capture_history else -1,
                    len(history[viewer]) - 1,
                )
            )
    except InvalidClosedGame:
        return None

    roots = []
    for seat in candidates:
        keep = rng.permutation(len(seat))[:roots_per_seat]
        roots.extend(seat[index] for index in sorted(keep))
    return HandTrajectory(
        game_key,
        tuple(roots),
        capacity_overflows,
        (tuple(history[0]), tuple(history[1])),
    )
