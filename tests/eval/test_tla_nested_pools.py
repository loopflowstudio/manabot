"""The E2 rosters change exposure without changing held-out human builds."""

from collections import Counter

import pytest

from experiments import tla_nested_curriculum as e2
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import deck
from manabot.training.deck_schedule import active_group_weights
import managym


def _train_pool(
    id_: str, main: dict[str, int], side: dict[str, int] | None = None
) -> Pool:
    cards = Counter({name: n for name, n in main.items() if name != "Mountain"})
    cards.update(side or {})
    return Pool(id=id_, split="train", cards=dict(cards), human_build=main)


def test_tla_nested_projection_keeps_size_and_audits_synthetic_copies() -> None:
    pools = (
        _train_pool(
            "red-first",
            {
                "Mountain": 31,
                "Gray Ogre": 4,
                "Lightning Strike": 2,
                "Shivan Dragon": 1,
                "Yuyan Archers": 1,
                "Airship Engine Room": 1,
            },
            {"Evolving Wilds": 1},
        ),
        _train_pool(
            "red-second",
            {
                "Mountain": 30,
                "Gray Ogre": 4,
                "Lightning Strike": 3,
                "Yuyan Archers": 2,
                "Evolving Wilds": 1,
            },
            {"Airship Engine Room": 1},
        ),
    )
    cards = e2.draft_cards(pools)
    small, large, full = e2.nested_card_pools(pools, cards, sizes=(4, 5))
    assert small.nonbasics == {
        "Gray Ogre",
        "Lightning Strike",
        "Airship Engine Room",
        "Yuyan Archers",
    }
    assert small.nonbasics < large.nonbasics < full.nonbasics
    assert len(large.nonbasics) == 5
    assert [d.identity for d in full.decks] == [deck(pool).identity for pool in pools]

    # Gray Ogre is the closer red creature by mana value, but all four copies
    # are already used. Project the dragon to the archers before doubling up.
    assert small.decks[0].main == {
        "Mountain": 31,
        "Gray Ogre": 4,
        "Lightning Strike": 2,
        "Yuyan Archers": 2,
        "Airship Engine Room": 1,
    }
    assert small.decks[1].main["Airship Engine Room"] == 1
    assert "Airship Engine Room" not in small.decks[1].sideboard
    for group in (small, large, full):
        assert all(sum(each.main.values()) == 40 for each in group.decks)
        assert managym.check_decks(list(group.decks)) == [[], []]
        assert all(
            (each.main.keys() | each.sideboard.keys()) - {"Mountain"} <= group.nonbasics
            for each in group.decks
        )
    audit = e2.projection_audit(pools, (small, large, full), cards)
    assert audit["cards-4"].main_replaced_share == 2 / 80
    assert audit["cards-4"].main_unavailable_share == 1 / 80
    assert audit["cards-4"].sideboard_copy_loss_share == 1
    assert audit["cards-4"].spell_curve_delta_per_deck[2] == 0.5
    assert audit["cards-4"].spell_curve_delta_per_deck[6] == -0.5
    assert audit["cards-4"].land_source_delta_per_deck["W"] == -0.5
    assert audit["cards-4"].land_source_delta_per_deck["R"] == 0
    assert (
        audit["cards-4"].duplicate_nonbasic_copy_share
        > audit["full"].duplicate_nonbasic_copy_share
    )
    assert (
        audit["full"].main_replaced_share == audit["full"].main_unavailable_share == 0
    )
    assert audit["full"].sideboard_copy_loss_share == 0

    schedule = e2.nested_schedule((small, large, full))
    assert schedule.same_group_prob == 1
    assert active_group_weights(schedule, 100) == (1, 0, 0)
    assert active_group_weights(schedule, 101) == pytest.approx((0.9, 0.1, 0))
    assert active_group_weights(schedule, 200) == (0, 1, 0)
    assert active_group_weights(schedule, 201) == pytest.approx((0, 0.9, 0.1))
    assert active_group_weights(schedule, 210) == (0, 0, 1)


def test_tla_guild_ramp_finishes_with_the_flat_per_entry_draw() -> None:
    spells = {
        "W": "Savannah Lions",
        "U": "Aegis Turtle",
        "B": "Vampire Nighthawk",
        "R": "Gray Ogre",
        "G": "Llanowar Elves",
    }
    guilds = ("UW", "BU", "BR", "GR", "GW", "WB", "UR", "BG", "RW", "GU")
    # Unequal natural populations. The small splash must not beat either
    # main color, and mono-white should join its largest natural guild, RW.
    pools = tuple(
        _train_pool(
            f"{guild}-{i}",
            {
                "Mountain": 31,
                spells[guild[0]]: 4,
                spells[guild[1]]: 4,
                spells[next(c for c in spells if c not in guild)]: 1,
            },
        )
        for size, guild in enumerate(guilds, start=1)
        for i in range(size)
    )
    mono = _train_pool("mono-white", {"Mountain": 36, spells["W"]: 4})
    pools = (*pools, mono)
    cells = e2.color_pair_cells(pools, e2.draft_cards(pools))
    assert set(cells) == set(guilds)
    assert Counter(pool.id for cell in cells.values() for pool in cell) == Counter(
        pool.id for pool in pools
    )
    for guild, cell in cells.items():
        assert all(
            pool.id.startswith(guild) or (guild == "RW" and pool is mono)
            for pool in cell
        )
    assert cells["RW"][-1] is mono

    schedule = e2.guild_schedule(cells)
    assert schedule.same_group_prob == 0  # independent seats, mirrors allowed
    early = dict(zip(schedule.groups, active_group_weights(schedule, 100), strict=True))
    assert {guild for guild, w in early.items() if w} == {"GW", "BU", "BR"}
    assert all(not w or w == pytest.approx(1 / 3) for w in early.values())
    middle = dict(
        zip(schedule.groups, active_group_weights(schedule, 200), strict=True)
    )
    assert {guild for guild, w in middle.items() if w} == {"UW", "BU", "BR", "GR", "GW"}
    assert all(not w or w == pytest.approx(1 / 5) for w in middle.values())
    final = dict(zip(schedule.groups, active_group_weights(schedule, 210), strict=True))
    assert [final[guild] / len(cells[guild]) for guild in cells] == pytest.approx(
        [1 / len(pools)] * 10
    )


def test_tla_declaration_uses_the_packed_compute_shape() -> None:
    jobs = e2.training_jobs()
    assert len(jobs) == 3
    for job in jobs:
        config = job.config
        assert (
            config.updates,
            config.checkpoint_every,
            config.workers,
            config.threads,
        ) == (
            600,
            100,
            1,
            1,
        )
        assert job.seeds == (40901, 40902)
        assert [inp.name for inp in job.inputs] == ["pools.json"]
