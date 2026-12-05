"""Held-out main-deck likelihood and inclusion calibration from uniform reveals."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from manabot.belief.calibration import (
    CalibrationBin,
    InclusionCalibration,
    calibration_error,
)
from manabot.belief.deck_belief import (
    DeckEvidence,
    ExactDeckDensity,
    format_identity,
    format_names,
    log_multinomial_orders,
    pooling_weights,
)
from manabot.belief.deck_data import DeckReveal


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


@dataclass(frozen=True, slots=True)
class PairedDelta:
    nats_per_draw: float
    ci95: tuple[float, float]


def paired_bootstrap_delta(
    arm_losses: np.ndarray,
    baseline_losses: np.ndarray,
    residual_cards: np.ndarray,
    pool_ids: Sequence[str],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> PairedDelta:
    """Resample paired draft pools, keeping their reveal rows together.

    Inputs are per-row ordered NLL (averaged across seeds if applicable) and
    unknown copy counts, so the estimate weights every unknown card equally.
    """
    _, indexes = np.unique(pool_ids, return_inverse=True)
    differences = arm_losses - baseline_losses
    pool_delta = np.bincount(indexes, weights=differences)
    pool_cards = np.bincount(indexes, weights=residual_cards)
    total = pool_cards.sum()
    if not total > 0 or draws < 1 or not np.isfinite(pool_delta).all():
        raise ValueError("paired delta requires finite losses, unknown cards and draws")
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 128):
        selected = rng.integers(
            len(pool_cards), size=(min(128, draws - start), len(pool_cards))
        )
        cards = pool_cards[selected].sum(axis=1)
        supported = cards > 0
        samples.append(pool_delta[selected[supported]].sum(axis=1) / cards[supported])
    samples = np.concatenate(samples)
    if not len(samples):
        raise ValueError("no bootstrap draw included unknown cards")
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return PairedDelta(float(pool_delta.sum() / total), (float(lo), float(hi)))


def score_deck_arm(
    belief: ExactDeckDensity,
    reveals: Sequence[DeckReveal],
    *,
    samples: int = 0,
    seed: int = 0,
    check: Callable[[], None] | None = None,
) -> DeckArmMetrics:
    """Score revealed decks, drawing proposals only for inclusion calibration.

    ``belief.log_probability`` returns multiset ``log P(residual | evidence)``;
    adding ``log(R! / prod_c r_c!)`` converts multiset NLL to ordered-draw
    nats per unknown card.
    """
    if not reveals or samples < 0:
        raise ValueError("deck scoring requires reveals and a nonnegative sample count")
    fmt_identity = format_identity(belief.format)
    names = format_names(belief.format)
    calibration = InclusionCalibration() if samples else None
    nll = multiset_nll = 0.0
    residual_cards = 0
    rng = np.random.default_rng(seed)
    for row in reveals:
        if check is not None:
            check()
        unknown = sum(row.residual.values())
        evidence = DeckEvidence(
            fmt_identity,
            sum(row.known_main.values()) + unknown,
            0,
            row.known_main,
            {},
        )
        multiset_loss = -belief.log_probability(evidence, row.residual)
        log_orders = log_multinomial_orders(tuple(row.residual.values()))
        multiset_nll += multiset_loss
        nll += multiset_loss + log_orders
        residual_cards += unknown

        if calibration is None:
            continue
        batch = belief.sample(
            evidence, count=samples, seed=int(rng.integers(2**63)), check=check
        )
        predictions = np.array(
            [
                [main.get(name, 0) > row.known_main.get(name, 0) for name in names]
                for main in (sample.deck.main for sample in batch.samples)
            ]
        )
        weights = pooling_weights([sample.weight for sample in batch.samples])
        probabilities = weights @ predictions
        truth = np.array([row.residual.get(name, 0) > 0 for name in names])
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
