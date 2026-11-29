"""Format proposals preserve proven counts and report their ordered density."""

from dataclasses import replace
import math
from typing import Literal, cast

import pytest

from manabot.belief.deck_belief import (
    ClassSighting,
    DeckEvidence,
    DeckSample,
    FormatDeckBelief,
    validate_deck,
)
import managym


def test_uniform_deck_proposals_have_seeded_ordered_density() -> None:
    fmt = managym.format.Constructed(
        ["Airbender Ascension", "Sozin's Comet", "Elemental Teachings"],
        include_basics=False,
        min_cards=2,
        max_copies=1,
    )
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence(belief.axis.format_identity, 2, 0, {}, {})
    batch = belief.sample(evidence, count=20, seed=71)
    assert batch == belief.sample(evidence, count=20, seed=71)
    assert len({sample.deck.identity for sample in batch.samples}) == 3
    for sample in batch.samples:
        assert sorted(sample.deck.main.values()) == [1, 1]
        assert sample.log_probability == pytest.approx(-math.log(3 * 2))
    with pytest.raises(ValueError, match="uncapped draws"):
        belief.log_probability(evidence, batch.samples[0].deck.main)


def test_uniform_uncapped_likelihood_matches_sampled_density() -> None:
    names = ["Airbender Ascension", "Sozin's Comet", "Elemental Teachings"]
    fmt = managym.format.Constructed(
        names, include_basics=False, min_cards=2, unlimited=names
    )
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence(belief.axis.format_identity, 2, 0, {}, {})
    assert belief.axis != replace(belief.axis)
    for sample in belief.sample(evidence, count=4, seed=7).samples:
        likelihood = belief.log_probability(evidence, sample.deck.main)
        assert likelihood == pytest.approx(-2 * math.log(3))
        assert likelihood == pytest.approx(sample.log_probability)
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


def test_sighting_bearer_order_has_one_evidence_digest() -> None:
    forward = ClassSighting("foretold", ("Forest", "Island"), 1)
    reverse = ClassSighting("foretold", ("Island", "Forest"), 1)
    evidence = DeckEvidence("format", 40, 0, {}, {}, (forward,))
    assert reverse.cards == forward.cards == ("Forest", "Island")
    assert replace(evidence, class_sightings=(reverse,)).digest == evidence.digest
    assert ClassSighting("foretold", (), 1).cards == ()


@pytest.mark.parametrize("count", [0, -3, True, 1.0])
def test_sighting_requires_a_positive_integer_count(count: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ClassSighting("foretold", ("Forest",), cast(int, count))


def test_sighting_requires_supported_kind_and_unique_names() -> None:
    with pytest.raises(ValueError, match="sighting kind"):
        ClassSighting(cast(Literal["foretold"], "manifested"), ("Forest",), 1)
    with pytest.raises(ValueError, match="cards must be names"):
        ClassSighting("foretold", (cast(str, 1),), 1)
    with pytest.raises(ValueError, match="unique names"):
        ClassSighting("foretold", ("Forest", "Forest"), 1)


def test_uniform_completes_the_public_main_size_below_the_format_minimum() -> None:
    fmt = managym.format.Limited(cards=["Forest", "Island"])
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence(belief.axis.format_identity, 20, 0, {"Forest": 1}, {})
    for sample in belief.sample(evidence, count=4, seed=1).samples:
        assert sum(sample.deck.main.values()) == 20
        assert sample.deck.main["Forest"] >= 1
        assert sample.log_probability == pytest.approx(
            -19 * math.log(len(belief.axis.names))
        )


def test_uniform_preserves_off_format_and_over_limit_evidence_at_minimum_size() -> None:
    # Limited cannot add the off-format printing, even at the minimum roster size.
    limited = FormatDeckBelief(managym.format.Limited(cards=["Forest"]))
    evidence = DeckEvidence(
        limited.axis.format_identity,
        40,
        0,
        {"Sozin's Comet": 1},
        {},
    )
    for sample in limited.sample(evidence, count=4, seed=1).samples:
        assert sample.deck.main["Sozin's Comet"] == 1
        assert sum(sample.deck.main.values()) == 40

    fmt = managym.format.Constructed(["Sozin's Comet"], min_cards=40)
    constructed = FormatDeckBelief(fmt)
    evidence = replace(
        evidence,
        format_identity=constructed.axis.format_identity,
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
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence(
        belief.axis.format_identity,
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
    belief = FormatDeckBelief(managym.format.Limited(cards=["Forest"]))
    evidence = DeckEvidence(belief.axis.format_identity, 40, 0, {"Forest": 40}, {})
    batch = belief.sample(evidence, count=3, seed=1)
    assert batch.samples == (DeckSample(managym.Deck({"Forest": 40}), 0),) * 3


def test_wrong_or_unscoped_format_and_missing_sideboard_fill_raise() -> None:
    with pytest.raises(ValueError, match="without cards requires pools"):
        FormatDeckBelief(managym.format.Limited())

    fmt = managym.format.Constructed(
        ["Sozin's Comet"], include_basics=False, min_cards=1, max_copies=1
    )
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence("other-format", 1, 1, {}, {})
    with pytest.raises(ValueError, match="another format"):
        belief.sample(evidence, count=1, seed=1)
    with pytest.raises(ValueError, match="pad_sideboard requires"):
        belief.sample(
            replace(evidence, format_identity=belief.axis.format_identity),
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
    belief = FormatDeckBelief(fmt)
    evidence = DeckEvidence(belief.axis.format_identity, 40, 0, {"Mountain": 1}, {})
    with pytest.raises(ValueError, match="violates public constraints"):
        validate_deck(
            DeckSample(managym.Deck(main, sideboard), log_probability, weight),
            evidence,
            fmt,
        )
