from pathlib import Path

import numpy as np
import pytest

from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_eval import paired_bootstrap_delta
from manabot.belief.deck_gameplay import GameTrajectory
from manabot.belief.deck_hypothesis import (
    DeckHypothesisBuffer,
    load_buffer_npz,
    save_buffer_npz,
)
from manabot.belief.deck_stats import STATS_NAMES, deck_stats, summarize
import managym


def test_land_creature_counts_for_both_types_but_has_no_curve_or_pips() -> None:
    cards = format_cards(managym.format.Constructed(["Dryad Arbor"], min_cards=8))
    row = deck_stats(cards).table[cards.names.index("Dryad Arbor")]
    np.testing.assert_array_equal(row, [0] * 5 + [1, 1] + [0] * 6)


def test_deck_profile_uses_pips_copies_and_nonland_curve() -> None:
    cards = format_cards(
        managym.format.Constructed(
            ["Abandon Attachments", "Karn, Gilded Guardian", "Lightning Strike"],
            min_cards=8,
        )
    )
    stats = deck_stats(cards)
    assert stats.names == STATS_NAMES
    np.testing.assert_array_equal(
        stats.table[cards.names.index("Karn, Gilded Guardian"), :5],
        np.full(5, 0.5),
    )
    decks = np.stack(
        [
            cards.counts(
                {
                    "Island": 5,
                    "Mountain": 1,
                    "Abandon Attachments": 2,
                    "Lightning Strike": 1,
                    "Karn, Gilded Guardian": 1,
                }
            ),
            cards.counts({"Island": 8}),
        ],
    )
    result = summarize(stats, decks)
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result[0],
        [
            0.5 / 5.5,
            1.5 / 5.5,
            0.5 / 5.5,
            2.5 / 5.5,
            0.5 / 5.5,
            0.6,
            0.1,
            0.3,
            0,
            0.75,
            0,
            0,
            0.25,
        ],
    )
    np.testing.assert_allclose(result[1], [0.2] * 5 + [1] + [0] * 7)
    with pytest.raises(ValueError, match="card axis"):
        summarize(stats, decks[:, :-1])


def test_paired_bootstrap_resamples_whole_pools_and_weights_unknown_cards() -> None:
    delta = paired_bootstrap_delta(
        np.array([6.0, 6.0, 2.0]),
        np.array([2.0, 2.0, 6.0]),
        np.array([1, 1, 6]),
        ("a", "a", "b"),
        seed=7,
    )
    assert delta.nats_per_draw == 0.5
    assert delta.ci95 == pytest.approx((-2 / 3, 4))


def test_member_balancing_and_capacities_ignore_empty_groups() -> None:
    cards = format_cards(
        managym.format.Constructed(["Lightning Strike", "Badgermole Cub"], min_cards=8)
    )
    buffer = DeckHypothesisBuffer(32, member_names=("red", "green", "empty"))
    red = cards.counts({"Mountain": 7, "Lightning Strike": 1})
    green = cards.counts({"Forest": 7, "Badgermole Cub": 1})
    masks = np.stack([red > 0, green > 0, np.zeros_like(red, dtype=bool)])
    for i in range(15):
        buffer.append(GameTrajectory(str(i), (red, red), ()))
    buffer.append(GameTrajectory("green", (green, green), (), member=1))
    batch = buffer.sample_batch(
        cards,
        np.random.default_rng(0),
        batch_size=128,
        trajectory_fraction=0.0,
        member_masks=masks,
        balance_members=True,
    )
    # A 15:1 allocation would draw about eight green rows without balancing.
    assert 45 <= (batch.members == 1).sum() <= 83
    assert not (batch.members == 2).any()
    np.testing.assert_array_equal(
        batch.known + batch.residual, np.stack([red, green])[batch.members]
    )
    assert np.all(batch.residual <= batch.capacities)
    assert not batch.capacities[~masks[batch.members]].any()


@pytest.mark.parametrize(
    "member_names,member", [((), 0), (("a", "b"), 0), (("a", "b"), 1)]
)
def test_buffer_round_trip_binds_member_indexes(
    tmp_path: Path, member_names: tuple[str, ...], member: int
) -> None:
    buffer = DeckHypothesisBuffer(16, member_names=member_names)
    deck = np.array([7, 1])
    buffer.append(GameTrajectory("pool", (deck, deck), (), member))
    path = tmp_path / "buffer.npz"
    save_buffer_npz(buffer, len(deck), path)
    with np.load(path) as saved:
        assert ("game_members" in saved) == bool(member)
        assert ("member_names" in saved) == bool(member_names)
    restored = load_buffer_npz(path, max_games=16, member_names=member_names)
    assert restored.games[0].member == member
    np.testing.assert_array_equal(restored.games[0].seat_decks[0], deck)
    if member_names:
        with pytest.raises(ValueError, match="member names"):
            load_buffer_npz(path, max_games=16, member_names=member_names[::-1])
