"""Format proposals preserve proven counts and report multiset probabilities."""

from dataclasses import replace
import math
from typing import Literal, cast

import pytest

from manabot.belief.deck_belief import (
    DeckEvidence,
    DeckSample,
    HiddenSlot,
    UniformDeckBelief,
    format_identity,
    log_multinomial_orders,
    validate_deck,
)
import managym


def test_uniform_deck_proposals_have_seeded_sequential_density_under_copy_caps() -> (
    None
):
    fmt = managym.format.Constructed(
        ["Airbender Ascension", "Sozin's Comet", "Elemental Teachings"],
        include_basics=False,
        min_cards=2,
        max_copies=1,
    )
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(format_identity(fmt), 2, 0, {}, {})
    batch = belief.sample(evidence, count=20, seed=71)
    assert batch == belief.sample(evidence, count=20, seed=71)
    assert len({sample.deck.identity for sample in batch.samples}) == 3
    for sample in batch.samples:
        assert sorted(sample.deck.main.values()) == [1, 1]
        assert sample.log_probability == pytest.approx(-math.log(3 * 2))
    with pytest.raises(ValueError, match="uncapped draws"):
        belief.log_probability(evidence, batch.samples[0].deck.main)


def test_uniform_uncapped_multiset_likelihood_matches_sampled_density_and_sums_to_one() -> (
    None
):
    names = ["Airbender Ascension", "Sozin's Comet", "Elemental Teachings"]
    fmt = managym.format.Constructed(
        names, include_basics=False, min_cards=2, unlimited=names
    )
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(format_identity(fmt), 2, 0, {}, {})
    for sample in belief.sample(evidence, count=8, seed=7).samples:
        likelihood = belief.log_probability(evidence, sample.deck.main)
        expected = log_multinomial_orders(
            tuple(sample.deck.main.values())
        ) - 2 * math.log(3)
        assert likelihood == pytest.approx(expected)
        assert likelihood == pytest.approx(sample.log_probability)
    all_multisets = [
        {names[i]: 2} if i == j else {names[i]: 1, names[j]: 1}
        for i in range(len(names))
        for j in range(i, len(names))
    ]
    assert sum(
        math.exp(belief.log_probability(evidence, residual))
        for residual in all_multisets
    ) == pytest.approx(1.0)
    assert belief.log_probability(evidence, {"Forest": 2}) == -math.inf


def test_deck_evidence_digest_is_canonical_and_copies_input_counts() -> None:
    counts = {"Forest": 21, "Plains": 19}
    evidence = DeckEvidence("format", 40, 0, counts, {})
    assert (
        replace(evidence, known_main={"Plains": 19, "Forest": 21}).digest
        == evidence.digest
    )
    changed = replace(evidence, known_main={"Forest": 19})
    assert changed.digest != evidence.digest

    counts.clear()
    assert evidence.known_main == {"Forest": 21, "Plains": 19}


@pytest.mark.parametrize("size", [True, 20.0, "20"])
def test_deck_evidence_requires_integer_section_sizes(size: object) -> None:
    with pytest.raises(ValueError, match="known_main must fit"):
        DeckEvidence("format", cast(int, size), 0, {}, {})
    with pytest.raises(ValueError, match="known_sideboard must fit"):
        DeckEvidence("format", 40, cast(int, size), {}, {})


def test_hidden_slot_candidate_order_has_one_evidence_digest() -> None:
    forward = HiddenSlot("foretold", ("Forest", "Island"), 1)
    reverse = HiddenSlot("foretold", ("Island", "Forest"), 1)
    evidence = DeckEvidence("format", 40, 0, {}, {}, (forward,))
    assert reverse.candidates == forward.candidates == ("Forest", "Island")
    assert replace(evidence, hidden_slots=(reverse,)).digest == evidence.digest
    assert HiddenSlot("foretold", (), 1).candidates == ()


@pytest.mark.parametrize("count", [0, -3, True, 1.0])
def test_hidden_slot_requires_a_positive_integer_count(count: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        HiddenSlot("foretold", ("Forest",), cast(int, count))


def test_hidden_slot_requires_supported_kind_and_unique_names() -> None:
    with pytest.raises(ValueError, match="hidden slot kind"):
        HiddenSlot(cast(Literal["foretold"], "manifested"), ("Forest",), 1)
    with pytest.raises(ValueError, match="candidates must be names"):
        HiddenSlot("foretold", (cast(str, 1),), 1)
    with pytest.raises(ValueError, match="unique names"):
        HiddenSlot("foretold", ("Forest", "Forest"), 1)


def test_uniform_completes_the_public_main_size_below_the_format_minimum() -> None:
    fmt = managym.format.Limited(cards=["Forest", "Island"])
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(format_identity(fmt), 20, 0, {"Forest": 1}, {})
    for sample in belief.sample(evidence, count=4, seed=1).samples:
        assert sum(sample.deck.main.values()) == 20
        assert sample.deck.main["Forest"] >= 1
        residual = {
            name: count - (1 if name == "Forest" else 0)
            for name, count in sample.deck.main.items()
        }
        assert sample.log_probability == pytest.approx(
            belief.log_probability(evidence, residual)
        )


def test_uniform_preserves_off_format_and_over_limit_evidence_at_minimum_size() -> None:
    # Limited cannot add the off-format printing, even at the minimum roster size.
    limited_fmt = managym.format.Limited(cards=["Forest"])
    limited = UniformDeckBelief(limited_fmt)
    evidence = DeckEvidence(
        format_identity(limited_fmt),
        40,
        0,
        {"Sozin's Comet": 1},
        {},
    )
    for sample in limited.sample(evidence, count=4, seed=1).samples:
        assert sample.deck.main["Sozin's Comet"] == 1
        assert sum(sample.deck.main.values()) == 40

    fmt = managym.format.Constructed(["Sozin's Comet"], min_cards=40)
    constructed = UniformDeckBelief(fmt)
    evidence = replace(
        evidence,
        format_identity=format_identity(fmt),
        known_main={"Sozin's Comet": 5},
    )
    for sample in constructed.sample(evidence, count=4, seed=1).samples:
        assert sample.deck.main["Sozin's Comet"] == 5

    with pytest.raises(ValueError, match="violates format"):
        validate_deck(
            DeckSample(managym.Deck({"Sozin's Comet": 6, "Forest": 34}), 0),
            evidence,
            fmt,
        )


def test_constructed_mask_applies_shared_copy_limit_and_keeps_engine_sideboard_size() -> (
    None
):
    fmt = managym.format.Constructed(["Sozin's Comet"], max_sideboard=1)
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(
        format_identity(fmt),
        60,
        2,
        {"Sozin's Comet": 3},
        {"Sozin's Comet": 1},
    )
    for sample in belief.sample(evidence, count=8, seed=41).samples:
        assert sample.deck.main["Sozin's Comet"] == 3
        assert sum(sample.deck.main.values()) == 60
        assert sample.deck.sideboard == {"Forest": 1, "Sozin's Comet": 1}


def test_fully_known_main_needs_no_draws() -> None:
    fmt = managym.format.Limited(cards=["Forest"])
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence(format_identity(fmt), 40, 0, {"Forest": 40}, {})
    batch = belief.sample(evidence, count=3, seed=1)
    assert batch.samples == (DeckSample(managym.Deck({"Forest": 40}), 0),) * 3


def test_wrong_or_unscoped_format_and_missing_sideboard_fill_raise() -> None:
    with pytest.raises(ValueError, match="without cards requires pools"):
        UniformDeckBelief(managym.format.Limited())

    fmt = managym.format.Constructed(
        ["Sozin's Comet"], include_basics=False, min_cards=1, max_copies=1
    )
    belief = UniformDeckBelief(fmt)
    evidence = DeckEvidence("other-format", 1, 1, {}, {})
    with pytest.raises(ValueError, match="another format"):
        belief.sample(evidence, count=1, seed=1)
    with pytest.raises(ValueError, match="unlimited basic"):
        belief.sample(
            replace(evidence, format_identity=format_identity(fmt)),
            count=1,
            seed=1,
        )


@pytest.mark.parametrize(
    ("main", "sideboard", "log_probability", "weight"),
    [
        ({"Forest": 40}, {}, 0.0, 1.0),
        ({"Mountain": 1, "Forest": 38}, {}, 0.0, 1.0),
        ({"Mountain": 1, "Forest": 39}, {"Forest": 1}, 0.0, 1.0),
        ({"Mountain": 1, "Forest": 39, "Plains": 0}, {}, 0.0, 1.0),
        ({"Mountain": 1, "Forest": 39}, {}, math.nan, 1.0),
        ({"Mountain": 1, "Forest": 39}, {}, 0.1, 1.0),
        ({"Mountain": 1, "Forest": 39}, {}, 0.0, math.inf),
    ],
)
def test_validate_deck_rejects_invalid_sections_and_density(
    main: dict[str, int],
    sideboard: dict[str, int],
    log_probability: float,
    weight: float,
) -> None:
    fmt = managym.format.Limited(cards=["Forest"])
    evidence = DeckEvidence(format_identity(fmt), 40, 0, {"Mountain": 1}, {})
    with pytest.raises(ValueError, match="violates public constraints"):
        validate_deck(
            DeckSample(managym.Deck(main, sideboard), log_probability, weight),
            evidence,
            fmt,
        )
