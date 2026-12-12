"""Play fixed native starts under one frozen policy without recording replays.

Visitors read one wave of acting-viewer rows before the vector steps. Snapshot
branches can follow the same sampling path with a forced root action.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from manabot.env.observation import step_buffers
from manabot.eval.agents import checked_logits, sample_action
from manabot.policy.game_input import PolicyRows, PolicySpace
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneSpace
import managym

type Failure = Literal["capacity", "truncated", "step_limit", "game_error"]
type Prepare = Callable[[PolicyRows], Prepared[np.ndarray]]
type Sample = Callable[[np.ndarray, np.ndarray, int], int]
type Evaluate = Callable[[Prepared[np.ndarray]], tuple[np.ndarray, np.ndarray | None]]


@dataclass(frozen=True)
class GameOutcome:
    winner: int | None = None
    failure: Failure | None = None


@dataclass(frozen=True)
class DecisionWave:
    slots: np.ndarray
    actors: np.ndarray
    rows: PolicyRows
    legal: np.ndarray
    logits: np.ndarray
    actions: np.ndarray
    values: np.ndarray | None


type Visit = Callable[[managym.VectorEnv, DecisionWave], None]


@dataclass(frozen=True)
class PolicyGame:
    setup: managym.GameSetup
    seed: int


def play_policy_games(
    space: PolicySpace,
    games: Sequence[PolicyGame],
    seeds: Sequence[int],
    prepare: Prepare,
    forward: Evaluate,
    visit: Visit,
    *,
    max_steps: int,
    sample: Sample = sample_action,
    branches: Sequence[managym.SlotLoad] = (),
    censor_game_errors: bool = False,
) -> list[GameOutcome]:
    """Return outcomes in slot order after visiting every playable decision wave."""
    n = len(games)
    is_scene = isinstance(space, SceneSpace)
    if is_scene:
        vector = managym.VectorEnv(n)
    else:
        vector = managym.VectorEnv(
            n,
            decision_memory=space.config.max_decision_records > 0,
            decision_memory_include_own=space.config.decision_memory_include_own,
            decision_events=space.config.policy_history_version == 1,
        )
    buffers = step_buffers(n)
    if is_scene:
        space.register(vector, buffers)
    else:
        vector.set_observation_layout(
            buffers, space.layout, action_overflow=space.config.action_overflow
        )
    outcomes: dict[int, GameOutcome] = {}

    def load(requests: Sequence[managym.SlotLoad]) -> None:
        results = vector.load_slots_into_buffers(requests)
        infos = vector.get_last_info()
        for result in results:
            if result.terminal:
                winner = infos[result.slot].get("winner_index")
                outcomes[result.slot] = GameOutcome(winner=winner)

    try:
        vector.reset_each_into_buffers(
            [game.setup for game in games], seeds=[game.seed for game in games]
        )
    except managym.ObservationCapacity:
        # Install a readable opening before loading lanes individually. Packed
        # reads require coordinates even for the inactive, failed lanes.
        for game in games:
            try:
                vector.reset_each_into_buffers([game.setup] * n, seeds=[game.seed] * n)
                break
            except managym.ObservationCapacity:
                continue
        else:
            return [GameOutcome(failure="capacity")] * n
        if not branches:
            for slot, game in enumerate(games):
                try:
                    load([managym.SlotLoad.fresh(slot, game.setup, seed=game.seed)])
                except managym.ObservationCapacity:
                    outcomes[slot] = GameOutcome(failure="capacity")
    if branches:
        try:
            load(branches)
        except managym.ObservationCapacity:
            # Bulk loads are transactional. Keep the other paired lanes playable.
            for branch in branches:
                try:
                    load([branch])
                except managym.ObservationCapacity:
                    outcomes[branch.slot] = GameOutcome(failure="capacity")
    else:
        infos = vector.get_last_info()
        for slot in np.flatnonzero(buffers["terminated"]):
            if slot not in outcomes:
                outcomes[slot] = GameOutcome(winner=infos[slot].get("winner_index"))

    rngs = [np.random.default_rng(seed) for seed in seeds]
    for _ in range(max_steps):
        slots = np.array([slot for slot in range(n) if slot not in outcomes], np.intp)
        if not len(slots):
            break
        actors = np.asarray(vector.current_agent_indices())[slots]
        rows: PolicyRows
        if is_scene:
            live = np.zeros(n, dtype=bool)
            live[slots] = True
            rows, read_failures = space.read_slots(
                vector, live.tolist(), space.settings.action_overflow
            )
            if read_failures:
                if not censor_game_errors:
                    first_slot, first = next(iter(read_failures.items()))
                    raise RuntimeError(
                        f"Scene read failed in slot {first_slot} ({first.site}): "
                        f"{first.message}"
                    )
                for failed_slot in read_failures:
                    outcomes[failed_slot] = GameOutcome(failure="game_error")
                keep = np.array([slot not in read_failures for slot in slots], bool)
                slots = slots[keep]
                actors = actors[keep]
                if not len(slots):
                    break
        else:
            coordinates = vector.observation_rows()
            rows = ObservationSelection(
                space, tuple(coordinates[slot] for slot in slots)
            )
        prepared = prepare(rows)
        legal = prepared.legal
        raw, values = forward(prepared)
        logits = checked_logits(raw, prepared)
        if values is not None and (
            values.shape != (len(slots),) or not np.isfinite(values).all()
        ):
            raise ValueError("critic must return one finite signed value per row")
        del prepared
        actions = np.asarray(
            [
                sample(
                    logits[row], legal[row], int(rngs[slot].bit_generator.random_raw())
                )
                for row, slot in enumerate(slots)
            ],
            dtype=np.intp,
        )
        visit(vector, DecisionWave(slots, actors, rows, legal, logits, actions, values))

        active = np.zeros(n, bool)
        active[slots] = True
        commands = np.zeros(n, np.intp)
        commands[slots] = actions
        vector.step_isolated_into_buffers(
            commands.tolist(), active.tolist(), recover_capacity=True
        )
        infos = vector.get_last_info()
        for slot in slots:
            info = infos[slot]
            if info.get("game_error_class") == "ObservationCapacity":
                outcomes[slot] = GameOutcome(failure="capacity")
            elif info.get("game_error"):
                if censor_game_errors:
                    outcomes[slot] = GameOutcome(failure="game_error")
                else:
                    raise RuntimeError(
                        f"native game failed in slot {slot}: {info['game_error']}"
                    )
            elif buffers["truncated"][slot]:
                outcomes[slot] = GameOutcome(failure="truncated")
            elif buffers["terminated"][slot]:
                outcomes[slot] = GameOutcome(winner=info.get("winner_index"))

    return [outcomes.get(slot, GameOutcome(failure="step_limit")) for slot in range(n)]
