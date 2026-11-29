"""Held-out main-deck likelihood and inclusion calibration from uniform reveals."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from manabot.belief.deck_belief import DeckAxis, DeckBelief, DeckEvidence, deck_axis
from manabot.belief.deck_data import DeckReveal
from manabot.belief.sampling_fit import CalibrationBin, calibration_error


class ExchangeableDeckBelief(DeckBelief, Protocol):
    """A prior whose residual draws are independent given the component."""

    @property
    def axis(self) -> DeckAxis: ...

    @property
    def probabilities(self) -> np.ndarray: ...

    def log_posterior(self, evidence: DeckEvidence) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class DeckArmMetrics:
    """Pooled loss per unknown card and total multiset NLL over the examples."""

    examples: int
    residual_cards: int
    nats_per_draw: float | None
    multiset_nll: float
    inclusion_brier: float
    inclusion_ece: float
    calibration_bins: tuple[CalibrationBin, ...]


def exchangeable_deck_log_probability(
    belief: ExchangeableDeckBelief,
    evidence: DeckEvidence,
    residual: Mapping[str, int],
) -> float:
    """Marginal ordered density when all cards stay available between draws."""
    if not belief.axis.unlimited.all() or evidence.class_sightings:
        raise ValueError(
            "exchangeable deck likelihood requires uncapped draws without sightings"
        )
    counts = np.array([residual.get(name, 0) for name in belief.axis.names])
    if counts.sum() != sum(residual.values()):
        return -math.inf
    log_joint = belief.log_posterior(evidence) + np.log(belief.probabilities) @ counts
    return float(np.logaddexp.reduce(log_joint))


def score_deck_arm(
    belief: DeckBelief,
    reveals: Sequence[DeckReveal],
    *,
    log_probability: Callable[[DeckEvidence, Mapping[str, int]], float],
    samples: int,
    seed: int = 0,
    check: Callable[[], None] | None = None,
) -> DeckArmMetrics:
    """Score revealed decks, using proposal samples to estimate residual inclusion.

    The likelihood callback supplies the exact density averaged over the
    residual's distinct orderings. Exchangeable arms give every order the same
    density. Multiplying by the number of orderings gives the multiset mass.
    """
    if not reveals or samples < 1:
        raise ValueError("deck scoring requires reveals and positive sample count")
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
        ordered_loss = -log_probability(evidence, row.residual)
        log_orders = math.lgamma(unknown + 1) - math.fsum(
            math.lgamma(count + 1) for count in row.residual.values()
        )
        nll += ordered_loss
        multiset_nll += ordered_loss - log_orders
        residual_cards += unknown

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

    calibration = tuple(
        CalibrationBin(int(count), float(probability), float(truth))
        for count, probability, truth in zip(
            bin_counts, bin_probabilities, bin_truths, strict=True
        )
    )
    return DeckArmMetrics(
        examples=len(reveals),
        residual_cards=residual_cards,
        nats_per_draw=nll / residual_cards if residual_cards else None,
        multiset_nll=multiset_nll,
        inclusion_brier=inclusion_error / int(bin_counts.sum()),
        inclusion_ece=calibration_error(calibration),
        calibration_bins=calibration,
    )
