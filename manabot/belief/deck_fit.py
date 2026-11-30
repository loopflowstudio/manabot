"""Held-out main-deck likelihood and inclusion calibration from uniform reveals."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from manabot.belief.calibration import (
    CalibrationBin,
    InclusionCalibration,
    calibration_error,
)
from manabot.belief.deck_belief import (
    DeckBelief,
    DeckEvidence,
    deck_axis,
    log_residual_orders,
    pooling_weights,
)
from manabot.belief.deck_data import DeckReveal


class ScorableDeckBelief(DeckBelief, Protocol):
    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Return log P(residual | evidence) − log(R! / ∏ r_c!).

        R is the number of remaining main-deck cards and r_c is each card's
        residual count. This is the log of the mean density over distinct orders.
        """
        ...

    def log_probabilities(
        self, rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]]
    ) -> np.ndarray:
        """Score ordered residual densities in input row order."""
        ...


@dataclass(frozen=True, slots=True)
class DeckArmMetrics:
    """Pooled loss per unknown card and total multiset NLL over the examples."""

    examples: int
    residual_cards: int
    nats_per_draw: float | None
    multiset_nll: float
    inclusion_brier: float | None
    inclusion_ece: float | None
    calibration_bins: tuple[CalibrationBin, ...] | None


def score_deck_arm(
    belief: ScorableDeckBelief,
    reveals: Sequence[DeckReveal],
    *,
    samples: int = 0,
    seed: int = 0,
    check: Callable[[], None] | None = None,
) -> DeckArmMetrics:
    """Score revealed decks, drawing proposals only for inclusion calibration.

    Multiplying the belief's ordered density by the number of distinct
    orderings gives the multiset mass.
    """
    if not reveals or samples < 0:
        raise ValueError("deck scoring requires reveals and a nonnegative sample count")
    axis = deck_axis(belief.format)
    calibration = InclusionCalibration() if samples else None
    nll = multiset_nll = 0.0
    residual_cards = 0
    rng = np.random.default_rng(seed)
    for row in reveals:
        if check is not None:
            check()
        unknown = sum(row.residual.values())
        evidence = DeckEvidence(
            axis.format_identity,
            sum(row.known_main.values()) + unknown,
            0,
            row.known_main,
            {},
        )
        ordered_loss = -belief.log_probability(evidence, row.residual)
        log_orders = log_residual_orders(tuple(row.residual.values()))
        nll += ordered_loss
        multiset_nll += ordered_loss - log_orders
        residual_cards += unknown

        if calibration is None:
            continue
        batch = belief.sample(
            evidence, count=samples, seed=int(rng.integers(2**63)), check=check
        )
        predictions = np.array(
            [
                [main.get(name, 0) > row.known_main.get(name, 0) for name in axis.names]
                for main in (sample.deck.main for sample in batch.samples)
            ]
        )
        weights = pooling_weights([sample.weight for sample in batch.samples])
        probabilities = weights @ predictions
        truth = np.array([row.residual.get(name, 0) > 0 for name in axis.names])
        calibration.add(probabilities, truth)

    bins = calibration.bins if calibration is not None else None
    return DeckArmMetrics(
        examples=len(reveals),
        residual_cards=residual_cards,
        nats_per_draw=nll / residual_cards if residual_cards else None,
        multiset_nll=multiset_nll,
        inclusion_brier=calibration.brier if calibration is not None else None,
        inclusion_ece=calibration_error(bins) if bins is not None else None,
        calibration_bins=bins,
    )
