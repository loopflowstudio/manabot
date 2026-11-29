"""Branch on sampled opponent decks and pool viewer-scoped flat-MC scores."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import time

import numpy as np

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckBelief,
    DeckFormat,
    DeckSample,
    deck_axis,
    deck_evidence,
    validate_deck,
)
from manabot.belief.sampling_types import sampling_digest
from manabot.belief.state import ViewerHistory
import managym


@dataclass(frozen=True, slots=True)
class DeckWorld:
    sample: DeckSample
    engine: managym.Env
    deal_seed: int


@dataclass(frozen=True, slots=True)
class DeckWorlds:
    worlds: tuple[DeckWorld, ...]
    infeasible: int
    exhausted: int


class EmptyDeckSupport(ValueError):
    """Every proposal failed to materialize or exhaustively missed a deal."""

    def __init__(self, infeasible: int, exhausted: int) -> None:
        self.infeasible = infeasible
        self.exhausted = exhausted
        super().__init__(
            f"no feasible deck world ({infeasible} infeasible, {exhausted} exhausted)"
        )


@dataclass(frozen=True, slots=True)
class ClosedScores:
    scores: tuple[float, ...]
    ess: float
    batch: DeckBatch
    infeasible: int
    exhausted: int
    simulations: int
    cap_hits: int
    seconds: float


def hypothesized_worlds(
    engine: managym.Env,
    batch: DeckBatch,
    fmt: DeckFormat,
    *,
    seed: int,
    attempts: int = 4,
    check: Callable[[], None] | None = None,
) -> DeckWorlds:
    """Admit a viewer-bound batch, then deal each deck with seeded retries."""
    evidence = batch.evidence
    binding = evidence.binding
    if binding is None:
        raise ValueError("opening deck worlds requires viewer-bound evidence")
    if not batch.samples or attempts < 1:
        raise ValueError("deck worlds require a nonempty batch and positive attempts")
    known = managym.KnownDecklist.from_dict(json.loads(binding.known_json))
    if (
        known.complete
        or known.viewer != binding.viewer
        or known.main_size != evidence.main_size
        or known.sideboard_size != evidence.sideboard_size
        or known.known_main != evidence.known_main
        or known.known_sideboard != evidence.known_sideboard
    ):
        raise ValueError("deck evidence does not match its bound closed decklist")
    if evidence.format_identity != deck_axis(fmt).format_identity:
        raise ValueError("deck evidence belongs to another format")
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
    check: Callable[[], None] | None = None,
) -> ClosedScores:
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
        engine, batch, belief.format, seed=seed, check=check
    )
    rows: list[list[float]] = []
    weights: list[float] = []
    simulations = cap_hits = 0
    exhausted = proposals.exhausted
    for world in proposals.worlds:
        if check is not None:
            check()
        rollout_seed = int(
            sampling_digest(["deck-rollout/v1", world.deal_seed])[:16], 16
        )
        try:
            scores, sims, caps = world.engine.flat_mc_scores(
                1, rollouts, rollout_seed, max_steps
            )
        except managym.SamplingExhausted:
            exhausted += 1
            continue
        assert len(scores) == actions, "deck world changed the viewer's action count"
        rows.append(scores)
        weights.append(world.sample.weight)
        simulations += sims
        cap_hits += caps
    if check is not None:
        check()
    if not rows:
        raise EmptyDeckSupport(proposals.infeasible, exhausted)
    # Normalize first so large but finite importance weights cannot overflow.
    weights_array = np.asarray(weights) / max(weights)
    weights_array /= weights_array.sum()
    scores = np.clip(weights_array @ np.asarray(rows), 0.0, 1.0)
    return ClosedScores(
        tuple(float(score) for score in scores),
        float(1.0 / (weights_array @ weights_array)),
        batch,
        proposals.infeasible,
        exhausted,
        simulations,
        cap_hits,
        time.perf_counter() - started,
    )
