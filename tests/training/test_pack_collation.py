"""Seeded Play Booster packs: determinism, Limited fit and error handling."""

from functools import cache
import json

import pytest

import managym
from managym.format import BoosterCollation, Limited
from scripts.cards import coverage, validate_collation


def _cards(packs: list[managym.CardPool]) -> list[dict[str, int]]:
    return [pack.cards for pack in packs]


COMPLETE = sorted(coverage.CLOSED_LIMITED_SETS)
# Cards in an Arena Play Booster. Literal, so a wrong collation can't vouch for itself.
ARENA_PACK_SIZE = {code: 14 for code in COMPLETE} | {"ecl": 13, "eoe": 13}


def test_sets_lists_only_the_sets_that_open() -> None:
    assert BoosterCollation.sets() == COMPLETE
    with pytest.raises(ValueError, match="without a definition"):
        BoosterCollation.of_set("msh")
    with pytest.raises(ValueError, match="unknown collation set"):
        BoosterCollation.of_set("zzz")


@pytest.mark.parametrize("set_code", COMPLETE)
def test_a_draft_and_sealed_pool_are_seeded_prefixes_that_limited_accepts(
    set_code: str,
) -> None:
    collation = BoosterCollation.of_set(set_code, arena=True)
    size = ARENA_PACK_SIZE[set_code]
    packs = collation.open_packs(seed=7, count=24)
    assert all(sum(pack.cards.values()) == size for pack in packs)
    assert _cards(collation.open_packs(seed=7, count=6)) == _cards(packs[:6])
    assert _cards(collation.open_packs(seed=8, count=6)) != _cards(packs[:6])
    sealed = collation.open_sealed(seed=7)
    assert sum(sealed.cards.values()) == 6 * size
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


@pytest.fixture(scope="module")
def sample() -> dict:
    return json.loads(validate_collation.FIXTURE.read_text(encoding="utf-8"))["sets"]


@cache
def _opened(set_code: str) -> dict:
    collation = validate_collation.load_collation(set_code)
    packs = validate_collation.opened_packs(set_code, validate_collation.OPENED_PACKS)
    return validate_collation.summarize(
        packs, validate_collation.cards_by_name(collation)
    )


# Metrics a collation is known to miss. They must keep missing, so a fix
# removes its row.
# SOS: real packs with seven or more commons always show all five colors and
# packs with six show them 36% of the time (78% overall; a balanced sheet gives
# 99.5%), and the bonus slots yield 1.058 cards a pack against 1.050.
# SPM: 219 of 59,587 unopened OM1 packs miss a common color, nearly all with a
# bonus card and six non-land commons. The sheet model always balances.
# ECL: 17Lands' unopened packs hold 7.787 commons and 3.847 uncommons against
# the collation's 7.765 and 3.867 (z -3.4, +2.9): 0.3% of a pack.
# DFT: 17Lands' unopened packs hold slightly more commons and fewer rares or
# mythics than the Arena collation (z +6.6, -3.6): about 0.04 cards a pack.
KNOWN_DEPARTURES = {
    "dft": {"common", "rare_or_mythic"},
    "ecl": {"common"},
    "sos": {"five_color_commons", "bonus"},
    "spm": {"five_color_commons"},
}


@pytest.mark.parametrize("set_code", validate_collation.SETS)
def test_opened_packs_match_17lands_unopened_packs(set_code: str, sample: dict) -> None:
    real = sample[set_code]
    assert real["packs"] == validate_collation.PACKS
    collation = validate_collation.load_collation(set_code)
    bonus_names = set(validate_collation.bonus_cards(collation).values())
    scores = validate_collation.z_scores(_opened(set_code), real, bonus_names)
    departures = {metric for metric, z in scores.items() if abs(z) > 3.0}
    assert departures == KNOWN_DEPARTURES.get(set_code, set()), scores
    if set_code == "spm":
        opened_rate, real_rate = (
            data["five_color_commons"] / data["packs"]
            for data in (_opened(set_code), real)
        )
        assert opened_rate == pytest.approx(real_rate, abs=0.006)


@pytest.mark.parametrize("set_code", validate_collation.SETS)
def test_individual_card_rates_match_17lands(set_code: str, sample: dict) -> None:
    opened, real = _opened(set_code), sample[set_code]
    cards = opened["cards"].keys() | real["cards"].keys()
    outliers = {}
    for card in sorted(cards):
        z = validate_collation.proportion_z(
            opened["cards"].get(card, 0),
            opened["packs"],
            real["cards"].get(card, 0),
            real["packs"],
        )
        if abs(z) > 5.0:
            outliers[card] = z
    assert not outliers


@pytest.mark.parametrize("set_code", validate_collation.SETS)
def test_balanced_common_sheet_rates_match_17lands_by_color_count(
    set_code: str, sample: dict
) -> None:
    collation = validate_collation.load_collation(set_code)
    arena = collation["boosters"]["arena"]
    if isinstance(arena, str):
        arena = collation["boosters"][arena]
    opened, real = _opened(set_code), sample[set_code]
    for sheet_name, sheet in arena["sheets"].items():
        if not sheet.get("balance_colors"):
            continue
        by_arity: dict[int, list[str]] = {}
        for index, _ in sheet["cards"]:
            card = collation["cards"][index]
            assert card["rarity"] == "common"
            arity = min(2, len(card["colors"]))
            by_arity.setdefault(arity, []).append(card["name"])
        for arity, names in by_arity.items():
            opened_rate, arena_rate = (
                sum(data["cards"].get(name, 0) for name in names)
                / (data["packs"] * len(names))
                for data in (opened, real)
            )
            assert opened_rate == pytest.approx(arena_rate, rel=0.06), (
                sheet_name,
                arity,
            )


@pytest.mark.parametrize("set_code", COMPLETE)
def test_the_validators_packs_are_the_opened_packs(set_code: str) -> None:
    pools = BoosterCollation.of_set(set_code, arena=True).open_packs(1, 20)
    assert validate_collation.opened_packs(set_code, 20) == _cards(pools)
