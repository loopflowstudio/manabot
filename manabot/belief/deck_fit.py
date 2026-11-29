"""Held-out main-deck likelihood and inclusion calibration from uniform reveals."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from manabot.belief.deck_belief import DeckBelief, DeckEvidence, deck_axis
from manabot.belief.deck_data import DeckReveal
from manabot.belief.sampling_fit import CalibrationBin, calibration_error


class ScorableDeckBelief(DeckBelief, Protocol):
    def log_probability(
        self, evidence: DeckEvidence, residual: Mapping[str, int]
    ) -> float:
        """Return log P(residual | evidence) − log(R! / ∏ r_c!).

        R is the number of remaining main-deck cards and r_c is each card's
        residual count. This is the log of the mean density over distinct orders.
        """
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
    bin_counts = np.zeros(10, dtype=np.int64)
    bin_probabilities = np.zeros(10)
    bin_truths = np.zeros(10)
    nll = multiset_nll = inclusion_error = 0.0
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
        log_orders = math.lgamma(unknown + 1) - math.fsum(
            math.lgamma(count + 1) for count in row.residual.values()
        )
        nll += ordered_loss
        multiset_nll += ordered_loss - log_orders
        residual_cards += unknown

        if not samples:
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
        weights = np.array([sample.weight for sample in batch.samples])
        probabilities = np.average(predictions, axis=0, weights=weights)
        truth = np.array([name in row.residual for name in axis.names])
        inclusion_error += float(np.square(probabilities - truth).sum())
        # Equal-width bins, with probability one belonging to the last bin.
        bins = np.minimum(
            (probabilities * len(bin_counts)).astype(np.intp), len(bin_counts) - 1
        )
        bin_counts += np.bincount(bins, minlength=len(bin_counts))
        bin_probabilities += np.bincount(
            bins, weights=probabilities, minlength=len(bin_counts)
        )
        bin_truths += np.bincount(bins, weights=truth, minlength=len(bin_counts))

    calibration = (
        tuple(
            CalibrationBin(int(count), float(probability), float(truth))
            for count, probability, truth in zip(
                bin_counts, bin_probabilities, bin_truths, strict=True
            )
        )
        if samples
        else None
    )
    return DeckArmMetrics(
        examples=len(reveals),
        residual_cards=residual_cards,
        nats_per_draw=nll / residual_cards if residual_cards else None,
        multiset_nll=multiset_nll,
        inclusion_brier=inclusion_error / int(bin_counts.sum()) if samples else None,
        inclusion_ece=calibration_error(calibration)
        if calibration is not None
        else None,
        calibration_bins=calibration,
    )
