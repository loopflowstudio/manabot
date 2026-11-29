"""Exercise the posterior, sampled density, artifact binding, and held-out loss."""

from collections import Counter
from functools import partial
import math
from pathlib import Path

import numpy as np
import pytest

from manabot.belief.deck_belief import ClassSighting, DeckEvidence, FormatDeckBelief
from manabot.belief.deck_data import reveal, reveal_at
from manabot.belief.deck_fit import exchangeable_deck_log_probability, score_deck_arm
from manabot.belief.deck_mixture import (
    ArchetypeMixture,
    MixtureDeckBelief,
    fit_archetype_mixture,
    load_archetype_mixture,
    save_archetype_mixture,
)
import managym

COMET = "Sozin's Comet"
ASCENSION = "Airbender Ascension"
TEACHINGS = "Elemental Teachings"


def test_em_recovers_planted_archetypes_and_unigram_frequencies() -> None:
    keys = ("a", "b", "c")
    planted = np.array([[0.92, 0.04, 0.04], [0.04, 0.92, 0.04], [0.04, 0.04, 0.92]])
    rng = np.random.default_rng(36)
    decks = np.concatenate([rng.multinomial(40, p, size=80) for p in planted])
    mixture = fit_archetype_mixture(decks, keys, components=3, seed=0)
    columns = mixture.probabilities.argmax(axis=1)
    np.testing.assert_array_equal(sorted(columns), [0, 1, 2])
    np.testing.assert_allclose(mixture.probabilities, planted[columns], atol=0.02)
    np.testing.assert_allclose(mixture.weights, [1 / 3] * 3, atol=0.01)
    repeated = fit_archetype_mixture(decks, keys, components=3, seed=0)
    assert repeated.identity == mixture.identity

    unigram = fit_archetype_mixture(decks, keys, components=1, alpha=0.5)
    expected = decks.sum(axis=0) + 0.5
    np.testing.assert_allclose(unigram.probabilities[0], expected / expected.sum())
    assert unigram.corpus_digest == mixture.corpus_digest


def test_artifact_round_trip_rebinds_reordered_and_unseen_keys(tmp_path: Path) -> None:
    mixture = fit_archetype_mixture(
        np.array([[22, 3, 15], [9, 1, 30]]), ("a", "b", "c"), components=2
    )
    path = tmp_path / "mixture.safetensors"
    save_archetype_mixture(mixture, path)
    restored = load_archetype_mixture(path)
    assert restored.identity == mixture.identity
    np.testing.assert_array_equal(restored.probabilities, mixture.probabilities)
    np.testing.assert_array_equal(restored.weights, mixture.weights)

    expected = np.column_stack(
        (
            mixture.probabilities[:, 2],
            mixture.unseen_probability,
            mixture.probabilities[:, 0],
        )
    )
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(restored.reindex(("c", "new", "a")), expected)
    with pytest.raises(ValueError):
        restored.probabilities.setflags(write=True)


def _three_card_mixture() -> MixtureDeckBelief:
    fmt = managym.format.Constructed(
        [COMET, ASCENSION, TEACHINGS], include_basics=False, min_cards=2, max_copies=1
    )
    axis = FormatDeckBelief(fmt).axis
    card_probabilities = {
        COMET: (0.7, 0.1),
        ASCENSION: (0.2, 0.1),
        TEACHINGS: (0.1, 0.8),
    }
    mixture = ArchetypeMixture(
        axis.keys,
        np.array([0.35, 0.65]),
        np.array([card_probabilities[name] for name in axis.names]).T,
        np.array([0.01, 0.01]),
        0.05,
        80,
        0,
        "0" * 64,
    )
    return MixtureDeckBelief(mixture, fmt)


def test_posterior_marginalizes_all_explanations_of_main_evidence() -> None:
    belief = _three_card_mixture()
    evidence = DeckEvidence(
        belief.axis.format_identity, 2, 1, {TEACHINGS: 1, "Forest": 1}, {ASCENSION: 1}
    )
    expected = np.array([0.35 * 0.1, 0.65 * 0.8])
    np.testing.assert_allclose(
        np.exp(belief.log_posterior(evidence)), expected / expected.sum()
    )
    settled = belief.sample(evidence, count=2, seed=20)
    assert all(sample.deck.main == evidence.known_main for sample in settled.samples)
    assert all(sample.log_probability == 0 for sample in settled.samples)


def test_sighting_updates_archetypes_and_density_marginalizes_masked_draws() -> None:
    belief = _three_card_mixture()
    evidence = DeckEvidence(
        belief.axis.format_identity,
        2,
        0,
        {},
        {},
        (ClassSighting("foretold", (COMET,), 1),),
    )
    batch = belief.sample(evidence, count=320, seed=7)
    assert batch == belief.sample(evidence, count=320, seed=7)

    # Forcing Comet updates component odds by its likelihood. With Comet at
    # the copy cap, each component renormalises on the two different cards.
    after_comet = np.array([0.35 * 0.7, 0.65 * 0.1])
    after_comet /= after_comet.sum()
    expected_ascension = after_comet @ np.array([0.2 / 0.3, 0.1 / 0.9])
    num_ascension = 0
    for sample in batch.samples:
        assert sample.deck.main[COMET] == 1
        ascension = ASCENSION in sample.deck.main
        num_ascension += ascension
        expected = expected_ascension if ascension else 1 - expected_ascension
        assert math.exp(sample.log_probability) == pytest.approx(expected)
    assert num_ascension / len(batch.samples) == pytest.approx(
        expected_ascension, abs=0.08
    )


def test_uniform_reveal_and_held_out_metric_units() -> None:
    fmt = managym.format.Limited(cards=["Forest", "Island"])
    belief = FormatDeckBelief(fmt)
    original = {"Forest": 20, "Island": 20}
    cards = reveal(original, np.random.default_rng(6))
    assert cards == reveal(
        dict(reversed(list(original.items()))), np.random.default_rng(6)
    )
    assert Counter(cards) == original
    row = reveal_at(cards, 38)
    assert sum(row.known_main.values()) == 38
    assert sum(row.residual.values()) == 2
    assert Counter(row.known_main) + Counter(row.residual) == original
    with pytest.raises(ValueError, match="fit the deck"):
        reveal_at(cards, 41)

    metrics = score_deck_arm(
        belief,
        [row],
        log_probability=partial(exchangeable_deck_log_probability, belief),
        samples=32,
        seed=12,
    )
    width = len(belief.axis.names)
    assert metrics.nats_per_draw == pytest.approx(math.log(width))
    log_orders = math.log(2) if len(row.residual) == 2 else 0
    assert metrics.multiset_nll == pytest.approx(2 * math.log(width) - log_orders)
    assert sum(bin.count for bin in metrics.calibration_bins) == width
    assert 0 <= metrics.inclusion_brier <= 1
    assert 0 <= metrics.inclusion_ece <= 1
