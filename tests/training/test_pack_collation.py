"""Seeded Play Booster packs: determinism, Limited fit and error handling."""

import pytest

import managym
from managym.format import BoosterCollation, Limited


def _cards(packs: list[managym.CardPool]) -> list[dict[str, int]]:
    return [pack.cards for pack in packs]


COMPLETE = ["fdn", "tla", "fra", "vow", "hob"]


def test_sets_list_every_collation_but_only_complete_sets_open() -> None:
    assert BoosterCollation.sets() == ["fdn", "fin", "fra", "hob", "tla", "vow"]
    with pytest.raises(ValueError, match="without a definition"):
        BoosterCollation.of_set("fin")
    with pytest.raises(ValueError, match="unknown collation set"):
        BoosterCollation.of_set("zzz")


@pytest.mark.parametrize("set_code", COMPLETE)
def test_a_draft_and_sealed_pool_are_seeded_prefixes_that_limited_accepts(
    set_code: str,
) -> None:
    collation = BoosterCollation.of_set(set_code, arena=True)
    packs = collation.open_packs(seed=7, count=24)
    assert all(sum(pack.cards.values()) == 14 for pack in packs)
    assert _cards(collation.open_packs(seed=7, count=6)) == _cards(packs[:6])
    assert _cards(collation.open_packs(seed=8, count=6)) != _cards(packs[:6])
    sealed = collation.open_sealed(seed=7)
    assert sum(sealed.cards.values()) == 6 * 14
    merged: dict[str, int] = {}
    for pack in packs[:6]:
        for name, count in pack.cards.items():
            merged[name] = merged.get(name, 0) + count
    assert sealed.cards == merged
    assert collation.cards[sealed.counts > 0].all()
    for limited in (Limited(), Limited.of_boosters([set_code])):
        limited.build(sealed)


def test_vow_paper_packs_have_fifteen_cards_and_arena_fourteen() -> None:
    assert BoosterCollation.of_set("vow").pack_size == 15
    assert BoosterCollation.of_set("vow", arena=True).pack_size == 14
    pack = BoosterCollation.of_set("vow").open_packs(seed=3, count=1)[0]
    assert sum(pack.cards.values()) == 15


def test_fra_arena_packs_are_paper_packs_with_paired_characters() -> None:
    paper = BoosterCollation.of_set("fra").open_packs(seed=5, count=50)
    arena = BoosterCollation.of_set("fra", arena=True).open_packs(seed=5, count=50)
    assert _cards(paper) == _cards(arena)


def test_bad_counts_raise_value_error() -> None:
    collation = BoosterCollation.of_set("fdn", arena=True)
    for packs in (0, 1_000):
        with pytest.raises(ValueError, match="packs must be"):
            collation.open_sealed(seed=1, packs=packs)
    with pytest.raises(ValueError, match="count must be"):
        collation.open_packs(seed=1, count=100_001)


def test_hob_booster_pool_comes_from_its_collation() -> None:
    hob = Limited.of_boosters(["hob"])
    assert hob.cards.sum() >= 193
    assert hob.cards[BoosterCollation.of_set("hob").cards].all()
    assert managym.CARD_DEFINITION_COUNT == len(hob.cards)
