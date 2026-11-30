"""The learned proposal owns the same viewer evidence rules as fixed priors."""

from dataclasses import replace
import math

import numpy as np
import pytest

from manabot.belief.deck_belief import (
    ClassSighting,
    DeckEvidence,
    FormatDeckBelief,
    deck_axis,
    deck_counts,
)
from manabot.belief.deck_completion import LearnedDeckBelief
from manabot.belief.deck_fit import ScorableDeckBelief
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
import managym


class FixedCompletion:
    identity = "fixed"

    def __init__(self, fmt: managym.format.Constructed) -> None:
        axis = deck_axis(fmt)
        self.keys = axis.keys
        self.basics = axis.basics
        self.names = axis.names

    def next_card(self, known: np.ndarray, capacities: np.ndarray) -> np.ndarray:
        return capacities > 0

    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        forest = self.names.index("Forest")
        comet = self.names.index("Sozin's Comet")
        assert (capacities[:, comet] == 0).all()
        picks = np.zeros_like(known)
        picks[:, forest] = remaining
        return picks, np.zeros(len(known))

    def log_probability(
        self, known: np.ndarray, residual: np.ndarray, capacities: np.ndarray
    ) -> np.ndarray:
        return np.zeros(len(known))


def test_sighting_reserves_copies_and_only_residual_orders_enter_density() -> None:
    fmt = managym.format.Constructed(["Sozin's Comet"], min_cards=4, max_copies=1)
    model = FixedCompletion(fmt)
    belief = LearnedDeckBelief(model, fmt)
    evidence = DeckEvidence(
        belief.axis.format_identity,
        4,
        2,
        {"Plains": 1},
        {"Island": 1},
        (ClassSighting("foretold", ("Sozin's Comet",), 1),),
    )
    samples = belief.sample(evidence, count=4, seed=149)
    assert samples == belief.sample(evidence, count=4, seed=149)
    for sample in samples.samples:
        assert sample.deck.main == {"Plains": 1, "Sozin's Comet": 1, "Forest": 2}
        assert sample.deck.sideboard == {"Island": 1, "Forest": 1}
        assert sample.log_probability == 0
    with pytest.raises(ValueError, match="without sightings"):
        belief.log_probability(evidence, {"Forest": 2, "Sozin's Comet": 1})


def test_all_scorable_beliefs_batch_residuals_and_score_completed_sightings() -> None:
    comet = "Sozin's Comet"
    fmt = managym.format.Constructed([comet], min_cards=4, unlimited=[comet])
    counts, keys = deck_counts([{"Forest": 3, comet: 1}], fmt)
    beliefs: tuple[ScorableDeckBelief, ...] = (
        FormatDeckBelief(fmt),
        MixtureDeckBelief(fit_archetype_mixture(counts, keys, components=1), fmt),
        LearnedDeckBelief(FixedCompletion(fmt), fmt),
    )
    partial = DeckEvidence(deck_axis(fmt).format_identity, 4, 0, {comet: 1}, {})
    complete = replace(
        partial,
        known_main={comet: 1, "Forest": 3},
        class_sightings=(ClassSighting("foretold", (comet,), 1),),
    )
    for belief in beliefs:
        residual = {"Forest": 3}
        partial_score = belief.log_probability(partial, residual)
        assert math.isfinite(partial_score)
        np.testing.assert_allclose(
            belief.log_probabilities([(partial, residual), (complete, {})]),
            [partial_score, 0.0],
        )
        assert belief.log_probability(complete, {}) == 0.0
        assert belief.log_probabilities([]).shape == (0,)


def test_capped_scoring_preserves_off_format_known_and_excuses_public_main_size() -> (
    None
):
    fmt = managym.format.Constructed(["Sozin's Comet"], min_cards=4, max_copies=1)
    belief = LearnedDeckBelief(FixedCompletion(fmt), fmt)
    evidence = DeckEvidence(
        belief.axis.format_identity,
        3,
        1,
        {"Elemental Teachings": 1},
        {"Sozin's Comet": 1},
    )
    proposal = belief.sample(evidence, count=1, seed=11).samples[0]
    assert proposal.deck.main == {"Elemental Teachings": 1, "Forest": 2}
    assert (
        proposal.log_probability == belief.log_probability(evidence, {"Forest": 2}) == 0
    )
    assert (
        belief.log_probability(evidence, {"Sozin's Comet": 1, "Forest": 1}) == -math.inf
    )
    batched = belief.log_probabilities(
        [
            (evidence, {"Forest": 2}),
            (evidence, {"Sozin's Comet": 1, "Forest": 1}),
            (evidence, {"Forest": 1, "Island": 1}),
        ]
    )
    np.testing.assert_allclose(batched, [0.0, -math.inf, -math.log(2)])
    with pytest.raises(ValueError, match="another format"):
        belief.sample(replace(evidence, format_identity="foreign"), count=1, seed=11)
    complete = replace(evidence, main_size=1)
    assert belief.sample(complete, count=1, seed=11).samples[0].log_probability == 0
