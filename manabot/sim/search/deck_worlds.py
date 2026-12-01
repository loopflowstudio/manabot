"""Branch on sampled opponent decks and pool viewer-scoped flat-MC scores."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import time

import numpy as np

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckBelief,
    DeckSample,
    Format,
    deck_evidence,
    format_identity,
    pooling_weights,
    validate_deck,
)
from manabot.belief.hand_prediction import (
    HandBelief,
    HandConditions,
    HandDraw,
    hand_conditions,
)
from manabot.belief.sampling_types import sampling_digest
from manabot.belief.state import ViewerHistory
from manabot.sim.search.sampling_receipt import validate_hand_counts
import managym


@dataclass(frozen=True, slots=True)
class DeckWorld:
    sample: DeckSample
    engine: managym.Env
    deal_seed: int
    hand: HandDraw | None = None


@dataclass(frozen=True, slots=True)
class DeckWorlds:
    worlds: tuple[DeckWorld, ...]
    infeasible: int
    exhausted: int

    @property
    def native_worlds(self) -> int:
        return sum(world.hand is None for world in self.worlds)


class EmptyDeckSupport(ValueError):
    """Every proposal failed to materialize or exhaustively missed a deal."""

    def __init__(self, infeasible: int, exhausted: int) -> None:
        self.infeasible = infeasible
        self.exhausted = exhausted
        super().__init__(
            f"no feasible deck world ({infeasible} infeasible, {exhausted} exhausted)"
        )


@dataclass(frozen=True, slots=True)
class ClosedFlatMCScores:
    scores: tuple[float, ...]
    ess: float
    batch: DeckBatch
    infeasible: int
    exhausted: int
    simulations: int
    cap_hits: int
    seconds: float
    native_worlds: int
    hand_belief_identity: str | None


@dataclass(frozen=True, slots=True)
class HandDeal:
    constraints_json: str
    conditions: HandConditions


def install_predicted_hands(
    engine: managym.Env,
    known: managym.KnownDecklist,
    worlds: list[DeckWorld],
    hands: HandBelief,
    *,
    seed: int,
    check: Callable[[], None] | None,
) -> tuple[list[DeckWorld], int]:
    """Batch eligible branches around the live root's viewer observation."""
    viewer = known.viewer
    deals: dict[int, HandDeal] = {}
    for index, world in enumerate(worlds):
        if check is not None:
            check()
        source = world.engine.hidden_hand_constraints_json(viewer)
        conditions = hand_conditions(world.sample.deck.main, source)
        if conditions is not None and conditions.hidden_size > 0:
            deals[index] = HandDeal(source, conditions)
    if not deals:
        return worlds, 0

    chooser = engine.decision_observation()
    if chooser.agent.player_index != viewer or engine.known_decklist(viewer) != known:
        raise ValueError("deck evidence does not match the viewer's current decision")
    try:
        draws = hands.sample(
            chooser,
            [deal.conditions for deal in deals.values()],
            seed=int(sampling_digest(["deck-hands/v1", seed])[:16], 16),
            check=check,
        )
    except managym.ObservationCapacity:
        return worlds, 0
    if len(draws) != len(deals):
        raise ValueError("hand belief must return one draw per eligible deck world")

    infeasible: set[int] = set()
    for (index, deal), draw in zip(deals.items(), draws, strict=True):
        if check is not None:
            check()
        world = worlds[index]
        try:
            counts = validate_hand_counts(draw.counts, deal.constraints_json)
            deal_seed = int(
                sampling_digest(["deck-hand-world/v1", world.deal_seed])[:16], 16
            )
            branch = world.engine.materialize_sampled_hand(
                viewer, deal.constraints_json, counts, deal_seed
            )
        except (ValueError, managym.AgentError):
            infeasible.add(index)
            continue
        worlds[index] = replace(world, engine=branch, hand=draw)
    return [world for i, world in enumerate(worlds) if i not in infeasible], len(
        infeasible
    )


def hypothesized_worlds(
    engine: managym.Env,
    batch: DeckBatch,
    fmt: Format,
    *,
    seed: int,
    attempts: int = 4,
    hands: HandBelief | None = None,
    check: Callable[[], None] | None = None,
) -> DeckWorlds:
    """Admit a viewer-bound batch, then deal each deck with seeded retries."""
    evidence = batch.evidence
    known = evidence.known
    if known is None:
        raise ValueError("opening deck worlds requires viewer-bound evidence")
    if not batch.samples or attempts < 1:
        raise ValueError("deck worlds require a nonempty batch and positive attempts")
    if (
        known.complete
        or known.main_size != evidence.main_size
        or known.sideboard_size != evidence.sideboard_size
        or known.known_main != evidence.known_main
        or known.known_sideboard != evidence.known_sideboard
    ):
        raise ValueError("deck evidence does not match its bound closed decklist")
    if evidence.format_identity != format_identity(fmt):
        raise ValueError("deck evidence belongs to another format")
    if hands is not None:
        if engine.is_game_over() or engine.current_agent_index() != known.viewer:
            raise ValueError("hand belief requires the viewer's active decision")
        include_own = hands.decision_memory_include_own
        if include_own is not None:
            if not engine.decision_memory_enabled():
                raise ValueError(
                    "hand belief requires an Env with decision memory enabled"
                )
            if engine.decision_memory_include_own() != include_own:
                raise ValueError(
                    f"hand belief requires an Env with decision_memory_include_own={include_own}"
                )
    for sample in batch.samples:
        validate_deck(sample, evidence, fmt)

    worlds: list[DeckWorld] = []
    infeasible = exhausted = 0
    for index, sample in enumerate(batch.samples):
        for attempt in range(attempts):
            if check is not None:
                check()
            deal_seed = int(
                sampling_digest(["deck-world/v1", seed, index, attempt])[:16], 16
            )
            try:
                branch = engine.hypothesize_decklist(known, sample.deck, deal_seed)
            except managym.InfeasibleHypothesis:
                infeasible += 1
                break
            except managym.SamplingExhausted:
                continue
            worlds.append(DeckWorld(sample, branch, deal_seed))
            break
        else:
            exhausted += 1
    if worlds and hands is not None:
        worlds, hand_failures = install_predicted_hands(
            engine, known, worlds, hands, seed=seed, check=check
        )
        infeasible += hand_failures
    if check is not None:
        check()
    if not worlds:
        raise EmptyDeckSupport(infeasible, exhausted)
    return DeckWorlds(tuple(worlds), infeasible, exhausted)


def closed_flat_mc_scores(
    engine: managym.Env,
    belief: DeckBelief,
    history: ViewerHistory,
    *,
    decks: int,
    rollouts: int,
    seed: int,
    max_steps: int = 2000,
    hands: HandBelief | None = None,
    check: Callable[[], None] | None = None,
) -> ClosedFlatMCScores:
    """Pool one native flat-MC estimate per deck that admits a deal."""
    if engine.is_game_over() or engine.current_agent_index() != history.viewer:
        raise ValueError("closed flat MC requires the viewer's active decision")
    if decks < 1 or rollouts < 1 or max_steps < 0:
        raise ValueError(
            "closed flat MC requires positive decks and rollouts and nonnegative max_steps"
        )
    started = time.perf_counter()
    if check is not None:
        check()
    actions = engine.action_count()
    evidence = deck_evidence(engine, history, belief.format)
    batch = belief.sample(evidence, count=decks, seed=seed, check=check)
    if (
        batch.distribution_identity != belief.identity
        or batch.evidence != evidence
        or batch.seed != seed
        or len(batch.samples) != decks
    ):
        raise ValueError("deck belief returned a batch for a different request")
    proposals = hypothesized_worlds(
        engine, batch, belief.format, seed=seed, hands=hands, check=check
    )
    rows: list[list[float]] = []
    weights: list[float] = []
    simulations = cap_hits = 0
    for world in proposals.worlds:
        if check is not None:
            check()
        rollout_seed = int(
            sampling_digest(["deck-rollout/v1", world.deal_seed])[:16], 16
        )
        scores, sims, caps = world.engine.flat_mc_scores_fixed_world(
            rollouts, rollout_seed, max_steps
        )
        assert len(scores) == actions, "deck world changed the viewer's action count"
        rows.append(scores)
        weights.append(world.sample.weight)
        simulations += sims
        cap_hits += caps
    if check is not None:
        check()
    normalized = pooling_weights(weights)
    scores = np.clip(normalized @ np.asarray(rows), 0.0, 1.0)
    return ClosedFlatMCScores(
        tuple(float(score) for score in scores),
        float(1.0 / (normalized @ normalized)),
        batch,
        proposals.infeasible,
        proposals.exhausted,
        simulations,
        cap_hits,
        time.perf_counter() - started,
        proposals.native_worlds,
        hands.identity if hands is not None else None,
    )
