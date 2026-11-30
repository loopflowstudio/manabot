"""Exercise the posterior, sampled density, artifact binding, and held-out loss."""

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from manabot.belief.deck_belief import (
    DeckEvidence,
    HiddenSlot,
    UniformDeckBelief,
    deck_counts,
    format_identity,
)
from manabot.belief.deck_data import DeckReveal, reveal, reveal_at
from manabot.belief.deck_eval import score_deck_arm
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
    assert restored == mixture
    assert hash(restored) == hash(mixture)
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


def _three_card_mixture(*, uncapped: bool = False) -> MixtureDeckBelief:
    names = [COMET, ASCENSION, TEACHINGS]
    fmt = managym.format.Constructed(
        names,
        include_basics=False,
        min_cards=2,
        max_copies=1,
        unlimited=names if uncapped else (),
    )
    basis, keys = deck_counts([{name: 1} for name in names], fmt)
    column_to_name = {
        int(np.flatnonzero(row)[0]): name
        for row, name in zip(basis, names, strict=True)
    }
    ordered_names = [column_to_name[i] for i in range(len(keys))]
    card_probabilities = {
        COMET: (0.7, 0.1),
        ASCENSION: (0.2, 0.1),
        TEACHINGS: (0.1, 0.8),
    }
    mixture = ArchetypeMixture(
        keys,
        np.array([0.35, 0.65]),
        np.array([card_probabilities[name] for name in ordered_names]).T,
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
        format_identity(belief.format),
        3,
        1,
        {TEACHINGS: 2, "Forest": 1},
        {ASCENSION: 1},
    )
    # Both proven copies inform the posterior even though the format caps at one.
    expected = np.array([0.35 * 0.1**2, 0.65 * 0.8**2])
    np.testing.assert_allclose(
        np.exp(belief.log_posterior(evidence)), expected / expected.sum()
    )
    settled = belief.sample(evidence, count=2, seed=20)
    assert all(sample.deck.main == evidence.known_main for sample in settled.samples)
    assert all(sample.log_probability == 0 for sample in settled.samples)


def test_mixture_multiset_likelihood_marginalizes_residual_and_sums_to_one() -> None:
    belief = _three_card_mixture(uncapped=True)
    evidence = DeckEvidence(format_identity(belief.format), 3, 0, {TEACHINGS: 1}, {})
    posterior = np.array([0.35 * 0.1, 0.65 * 0.8])
    posterior /= posterior.sum()
    expected = 2 * (posterior @ np.array([0.7 * 0.2, 0.1 * 0.1]))
    assert belief.log_probability(evidence, {COMET: 1, ASCENSION: 1}) == pytest.approx(
        math.log(expected)
    )
    names = [COMET, ASCENSION, TEACHINGS]
    all_multisets = [
        {names[i]: 2} if i == j else {names[i]: 1, names[j]: 1}
        for i in range(len(names))
        for j in range(i, len(names))
    ]
    assert sum(
        math.exp(belief.log_probability(evidence, residual))
        for residual in all_multisets
    ) == pytest.approx(1.0)
    for sample in belief.sample(evidence, count=8, seed=3).samples:
        residual = Counter(sample.deck.main) - Counter(evidence.known_main)
        assert sample.log_probability == pytest.approx(
            belief.log_probability(evidence, residual)
        )


def test_beliefs_validate_the_same_residual_counts() -> None:
    mixture = _three_card_mixture(uncapped=True)
    for belief in (UniformDeckBelief(mixture.format), mixture):
        evidence = DeckEvidence(format_identity(belief.format), 40, 0, {}, {})
        with pytest.raises(ValueError, match="remaining main-deck slots"):
            belief.log_probability(evidence, {COMET: 1})

        evidence = replace(evidence, main_size=1)
        for malformed in (
            {COMET: -2},
            {COMET: 1, "OffA": 1, "OffB": -1},
            {COMET: cast(int, True)},
            {COMET: cast(int, 1.0)},
        ):
            with pytest.raises(ValueError, match="nonnegative integers"):
                belief.log_probability(evidence, malformed)
        with pytest.raises(ValueError, match="another format"):
            belief.log_probability(
                replace(evidence, format_identity="other"), {COMET: 1}
            )
        with pytest.raises(ValueError, match="without hidden slots"):
            belief.log_probability(
                replace(evidence, hidden_slots=(HiddenSlot("foretold", (COMET,), 1),)),
                {COMET: 1},
            )
        assert belief.log_probability(evidence, {"OffFormat": 1}) == -math.inf
        assert belief.log_probability(evidence, {COMET: 1, "OffFormat": 0}) == (
            belief.log_probability(evidence, {COMET: 1})
        )


def test_beliefs_score_a_fully_known_constructed_main_with_zero_draws() -> None:
    mixture = _three_card_mixture()
    for belief in (UniformDeckBelief(mixture.format), mixture):
        evidence = DeckEvidence(
            format_identity(belief.format), 2, 0, {COMET: 1, ASCENSION: 1}, {}
        )
        (sample,) = belief.sample(evidence, count=1, seed=1).samples
        assert belief.log_probability(evidence, {}) == sample.log_probability == 0.0
        assert belief.log_probability(evidence, {"OffFormat": 0}) == 0.0


def test_hidden_slot_updates_archetypes_and_density_marginalizes_masked_draws() -> None:
    belief = _three_card_mixture()
    evidence = DeckEvidence(
        format_identity(belief.format),
        2,
        0,
        {},
        {},
        (HiddenSlot("foretold", (COMET,), 1),),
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


def test_uniform_reveal_and_held_out_metric_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fmt = managym.format.Limited(cards=["Forest", "Island"])
    belief = UniformDeckBelief(fmt)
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

    metrics = score_deck_arm(belief, [row], samples=32, seed=12)
    width = int(fmt.cards.sum())
    assert metrics.nats_per_draw == pytest.approx(math.log(width))
    log_orders = math.log(2) if len(row.residual) == 2 else 0
    assert metrics.multiset_nll == pytest.approx(2 * math.log(width) - log_orders)
    assert metrics.calibration_bins is not None
    assert metrics.inclusion_brier is not None
    assert metrics.inclusion_ece is not None
    assert sum(bin.count for bin in metrics.calibration_bins) == width
    assert 0 <= metrics.inclusion_brier <= 1
    assert 0 <= metrics.inclusion_ece <= 1

    with monkeypatch.context() as patch:
        patch.delattr(UniformDeckBelief, "sample")
        likelihood = score_deck_arm(belief, [row])
    assert likelihood.nats_per_draw == metrics.nats_per_draw
    assert likelihood.multiset_nll == metrics.multiset_nll
    assert likelihood.calibration_bins is None
    assert likelihood.inclusion_brier is None
    assert likelihood.inclusion_ece is None


def test_calibration_pools_large_weights_and_counts_only_present_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fmt = managym.format.Limited(cards=["Forest"])
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(format_identity(fmt), 1, 0, {}, {})
    batch = belief.sample(evidence, count=2, seed=0)
    sample = replace(batch.samples[0], weight=1e308)
    weighted = replace(batch, samples=(sample, sample))
    monkeypatch.setattr(belief, "sample", lambda *args, **kwargs: weighted)
    row = DeckReveal({}, dict(sample.deck.main))
    metrics = score_deck_arm(belief, [row], samples=2)
    assert metrics.inclusion_brier == metrics.inclusion_ece == 0
