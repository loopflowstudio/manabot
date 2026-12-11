"""Observe-only common-random-numbers (CRN) progress probe for self-play.

`probe_legs` expands fixed paired deals into four crossed games per deal,
`play_probe_legs` plays them under two policies (or one policy and the native
heuristic) and `run_progress_probe` reduces them to scalars and table rows.
Deals depend only on the stage and cohort, so successive probes of a stage
replay the same games. Nothing here draws from training's generators.

Both decks of a deal come from one group, which is narrower than the training
mix of a schedule with `same_group_prob < 1`.

Torch-free: the caller supplies the policies and a collection session.
"""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import TYPE_CHECKING, Literal

import numpy as np

from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, step_buffers
from manabot.infra.config import MatchConfig
from manabot.infra.identity import canonical_sha256
from manabot.infra.profiler import Profiler
from manabot.policy.game_input import decision_settings
from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.deck_schedule import DeckSchedule, stage_cohorts
from manabot.training.decks import UniformDecks
from manabot.training.state.policy_sources import policy_path
import managym

if TYPE_CHECKING:
    from manabot.backends.torch.collection import CollectionSession
    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.scene_policy import ScenePolicy

PROBE_MAX_STEPS = 4_000

# Log probabilities [rows, actions] of one wave of decisions; padding is -inf.
type Forward = Callable[[ObservationSelection | SceneRows], np.ndarray]


@dataclass(frozen=True)
class ProbeLeg:
    """One game of a deal; seat 0 is on the play."""

    setup: MatchConfig
    seed: int
    candidate_seat: int
    seat_seeds: tuple[int, int]


@dataclass(frozen=True)
class ProbeCohort:
    """A cell's deck groups as indexes into the deck source.

    An empty group means the run's authored match.
    """

    name: str
    groups: tuple[tuple[int, ...], ...]


def probe_stage(schedule: DeckSchedule | None, update: int) -> tuple[int, int]:
    """The update's zero-based stage and that stage's first update."""
    if schedule is None:
        return 0, 1
    cohorts = stage_cohorts(schedule, update)
    return cohorts.stage, cohorts.stage_start_update


def probe_cohorts(
    schedule: DeckSchedule | None, source: UniformDecks | None, update: int
) -> tuple[ProbeCohort, ...]:
    """The nonempty `old` and `new` cohorts, or `all` without a schedule."""
    if schedule is None:
        entries = tuple(range(len(source.decks))) if source is not None else ()
        return (ProbeCohort("all", (entries,)),)
    assert source is not None
    ends = np.cumsum(source.group_sizes).tolist()
    stage = stage_cohorts(schedule, update)
    return tuple(
        ProbeCohort(
            name,
            tuple(
                tuple(range(ends[g] - source.group_sizes[g], ends[g])) for g in groups
            ),
        )
        for name, groups in (("old", stage.old_groups), ("new", stage.new_groups))
        if groups
    )


def baseline_update(
    out: Path, weights: Literal["raw", "ema"], stage_start_update: int, updates: int
) -> int | None:
    """The earliest saved policy of the stage, counting the weights it started from."""
    return next(
        (
            update
            for update in range(stage_start_update - 1, updates + 1)
            if (out / policy_path(update, weights)).exists()
        ),
        None,
    )


def _seed(*key: object) -> int:
    digest = canonical_sha256({"probe": "crn-progress-v1", "key": list(key)})
    return int(digest[:15], 16)


def _setup(
    source: UniformDecks | None,
    match: MatchConfig | None,
    seats: tuple[int, int] | None,
    deal: int,
) -> MatchConfig:
    if source is None or seats is None:
        assert match is not None
        return match
    players = source.players()
    # A mixed source alternates disclosure so each cell stays balanced.
    closed = source.decklists == "closed" or (source.decklists == "mixed" and deal % 2)
    return MatchConfig.from_players(
        players[seats[0]],
        players[seats[1]],
        decklists="closed" if closed else "open",
    )


def probe_legs(
    source: UniformDecks | None,
    match: MatchConfig | None,
    cohort: ProbeCohort,
    *,
    stage: int,
    deals: int,
) -> list[ProbeLeg]:
    """Four legs per deal, in `manabot.eval.pairing.pairing_legs` order.

    The candidate is on the play in even legs and the decks swap after two.
    Legs share the deal's game seed; sampling streams belong to the physical
    seat, so a policy playing itself splits every deal exactly.
    """
    rng = np.random.default_rng(_seed(stage, cohort.name))
    legs: list[ProbeLeg] = []
    for deal in range(deals):
        group = cohort.groups[deal % len(cohort.groups)]
        decks: tuple[int, int] | None = None
        if group:
            distinct = (
                source is not None
                and source.sampling == "uniform-distinct-v1"
                and len(group) > 1
            )
            first, second = rng.choice(group, 2, replace=not distinct).tolist()
            decks = (first, second)
        game_seed = _seed(stage, cohort.name, deal)
        setups = [
            _setup(source, match, seats, deal)
            for seats in (decks, decks[::-1] if decks else None)
        ]
        for leg in range(4):
            seeds = [_seed(stage, cohort.name, deal, leg // 2, seat) for seat in (0, 1)]
            legs.append(
                ProbeLeg(setups[leg // 2], game_seed, leg % 2, (seeds[0], seeds[1]))
            )
    return legs


def _sample(logs: np.ndarray, rng: np.random.Generator) -> int:
    cumulative = np.cumsum(np.exp(logs.astype(np.float64)))
    chosen = np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right")
    return int(chosen)


@dataclass
class _Game:
    index: int
    leg: ProbeLeg
    rngs: tuple[np.random.Generator, np.random.Generator]
    steps: int = 0


def play_probe_legs(
    space: ObservationSpace | SceneSpace,
    legs: Sequence[ProbeLeg],
    candidate: Forward,
    opponent: Forward | None,
    *,
    slots: int,
    workers: int = 1,
) -> list[float | None]:
    """The candidate's score per leg: 1, 0.5 or 0, and None for an invalid game.

    Without an `opponent` the native heuristic plays the other seat. Results do
    not depend on `slots`, up to the forwards' batch-size rounding.
    """
    heuristic = f"heuristic:{decision_settings(space).max_actions}"

    def policies(leg: ProbeLeg) -> tuple[str, str]:
        if opponent is not None:
            return "agent", "agent"
        if leg.candidate_seat == 0:
            return "agent", heuristic
        return heuristic, "agent"

    def game(index: int) -> _Game:
        leg = legs[index]
        first, second = (np.random.default_rng(seed) for seed in leg.seat_seeds)
        return _Game(index, leg, (first, second))

    count = min(slots, len(legs))
    scene = space if isinstance(space, SceneSpace) else None
    v11 = space if isinstance(space, ObservationSpace) else None
    vector = managym.VectorEnv(
        count,
        skip_trivial=True,
        threads=min(workers, count),
        decision_memory=v11 is not None and v11.config.max_decision_records > 0,
        decision_memory_include_own=v11 is not None
        and v11.config.decision_memory_include_own,
        decision_events=v11 is not None and v11.config.policy_history_version == 1,
    )
    buffers = step_buffers(count)
    if v11 is None:
        vector._set_step_outcomes(buffers)
    else:
        vector.set_observation_layout(
            buffers, v11.layout, action_overflow=v11.config.action_overflow
        )

    scores: list[float | None] = [None] * len(legs)
    seated: list[_Game | None] = [game(index) for index in range(count)]
    setups = [Match(leg.setup).to_rust() for leg in legs]
    upcoming = count

    def settle(slot: int, info: dict) -> None:
        """Score a finished game; a game error leaves it invalid."""
        current = seated[slot]
        assert current is not None
        if not info.get("game_error") and not buffers["truncated"][slot]:
            winner = info.get("winner_index")
            scores[current.index] = (
                0.5 if winner is None else float(winner == current.leg.candidate_seat)
            )
        seated[slot] = None

    def settle_openings(opened: Sequence[int]) -> None:
        actors = vector.current_agent_indices()
        infos = vector.get_last_info()
        for slot in opened:
            if actors[slot] < 0 or buffers["terminated"][slot]:
                settle(slot, infos[slot])

    vector.reset_each_into_buffers(
        [setups[i] for i in range(count)],
        seeds=[legs[i].seed for i in range(count)],
        player_policies=[policies(legs[i]) for i in range(count)],
        isolated=True,
    )
    settle_openings(range(count))

    while True:
        for slot, current in enumerate(seated):
            if current is not None and current.steps >= PROBE_MAX_STEPS:
                seated[slot] = None
        free = [slot for slot, current in enumerate(seated) if current is None]
        if free and upcoming < len(legs):
            opened = free[: len(legs) - upcoming]
            requests = []
            for slot in opened:
                seated[slot] = game(upcoming)
                leg = legs[upcoming]
                requests.append(
                    managym.SlotLoad.fresh(
                        slot,
                        setups[upcoming],
                        seed=leg.seed,
                        player_policies=policies(leg),
                    )
                )
                upcoming += 1
            vector.load_slots_into_buffers(requests, isolated=True)
            settle_openings(opened)
            continue
        live = [slot for slot, current in enumerate(seated) if current is not None]
        if not live:
            return scores

        actors = vector.current_agent_indices()
        commands = [0] * count
        waves: tuple[list[int], list[int]] = ([], [])
        for slot in live:
            current = seated[slot]
            assert current is not None
            waves[actors[slot] != current.leg.candidate_seat].append(slot)
        for wave, forward in zip(waves, (candidate, opponent), strict=True):
            if not wave:
                continue
            assert forward is not None
            if scene is not None:
                mask = np.zeros(count, dtype=bool)
                mask[wave] = True
                rows, failures = scene.read_slots(
                    vector, mask.tolist(), scene.settings.action_overflow
                )
                for slot in failures:
                    seated[slot] = None
                wave = [slot for slot in wave if slot not in failures]
                if not wave:
                    continue
            else:
                assert v11 is not None
                coordinates = vector.observation_rows()
                rows = ObservationSelection(
                    v11, tuple(coordinates[slot] for slot in wave)
                )
            for slot, logs in zip(wave, forward(rows), strict=True):
                current = seated[slot]
                assert current is not None
                commands[slot] = _sample(logs, current.rngs[actors[slot]])

        active = [current is not None for current in seated]
        vector.step_isolated_into_buffers(commands, active, recover_capacity=True)
        infos = vector.get_last_info()
        for slot, current in enumerate(seated):
            if current is None:
                continue
            current.steps += 1
            info = infos[slot]
            if (
                info.get("game_error")
                or buffers["terminated"][slot]
                or buffers["truncated"][slot]
            ):
                settle(slot, info)


def deal_statistics(scores: Sequence[float | None]) -> dict[str, int | float]:
    """Deal-level mean and sample SE over deals whose four legs are all valid."""
    deals: list[float] = []
    for start in range(0, len(scores), 4):
        legs = [score for score in scores[start : start + 4] if score is not None]
        if len(legs) == 4:
            deals.append(fmean(legs))
    games = sum(score is not None for score in scores)
    result: dict[str, int | float] = {
        "deals": len(deals),
        "games": games,
        "invalid_games": len(scores) - games,
    }
    if deals:
        result["score"] = fmean(deals)
    if len(deals) > 1:
        result["se"] = stdev(deals) / sqrt(len(deals))
    return result


def run_progress_probe(
    candidate: "ActorCritic | ScenePolicy",
    baseline: "ActorCritic | ScenePolicy",
    numerics: "CollectionSession",
    *,
    schedule: DeckSchedule | None,
    source: UniformDecks | None,
    match: MatchConfig | None,
    update: int,
    deals: int,
    slots: int,
    workers: int,
    execution_rows: int | None,
) -> list[dict[str, str | int | float]]:
    """One row per (cohort, opponent) for the weights after `update`."""
    stage, _ = probe_stage(schedule, update)
    space = candidate.observation_space
    assert isinstance(space, (ObservationSpace, SceneSpace))
    rows: list[dict[str, str | int | float]] = []
    with ExitStack() as scopes:
        forwards: list[Forward] = []
        for agent in (candidate, baseline):
            scope = scopes.enter_context(numerics.scope(agent))
            forwards.append(
                lambda observation, scope=scope: (
                    scope.sample(
                        observation, Profiler(), execution_rows=execution_rows
                    ).log_probabilities
                )
            )
        for cohort in probe_cohorts(schedule, source, update):
            legs = probe_legs(source, match, cohort, stage=stage, deals=deals)
            for name, opponent in (("stage_start", forwards[1]), ("heuristic", None)):
                scores = play_probe_legs(
                    space,
                    legs,
                    forwards[0],
                    opponent,
                    slots=slots,
                    workers=workers,
                )
                rows.append(
                    {
                        "cohort": cohort.name,
                        "opponent": name,
                        **deal_statistics(scores),
                    }
                )
    return rows
