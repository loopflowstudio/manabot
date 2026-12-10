"""Seeded Play Booster packs: determinism, Limited fit and error handling."""

from functools import cache
import json

import pytest

import managym
from managym.format import BoosterCollation, Limited
from scripts.cards import coverage, coverage_records, validate_collation


def _cards(packs: list[managym.CardPool]) -> list[dict[str, int]]:
    return [pack.cards for pack in packs]


COMPLETE = sorted(coverage.CLOSED_LIMITED_SETS)


def test_sets_lists_only_the_sets_that_open() -> None:
    assert BoosterCollation.sets() == COMPLETE
    with pytest.raises(ValueError, match="without a definition"):
        BoosterCollation.of_set("fin")
    with pytest.raises(ValueError, match="unknown collation set"):
        BoosterCollation.of_set("zzz")


def test_coverage_report_gates_only_closed_sets_in_repo(
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = coverage_records.read_records(coverage.RECORDS)
    codes = {
        target.slug
        for target in records.targets
        if target.kind in coverage_records.SET_KINDS
    }
    catalog = coverage.Catalog.load(None, codes)
    failures = coverage.report(
        records,
        catalog,
        None,
        (),
        "summary",
        None,
        coverage.ROOT / "managym/cards",
    )
    capsys.readouterr()
    assert failures == set()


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


@pytest.mark.parametrize("set_code", validate_collation.SETS)
def test_opened_packs_match_17lands_unopened_packs(set_code: str, sample: dict) -> None:
    real = sample[set_code]
    assert real["packs"] == validate_collation.PACKS
    collation = validate_collation.load_collation(set_code)
    bonus_names = set(validate_collation.bonus_cards(collation).values())
    scores = validate_collation.z_scores(_opened(set_code), real, bonus_names)
    if set_code == "spm":
        # 219 of 59,587 unopened OM1 packs miss a common color, nearly all with
        # a bonus card and only 7 commons. The sheet model always balances.
        del scores["five_color_commons"]
        opened_rate, real_rate = (
            data["five_color_commons"] / data["packs"]
            for data in (_opened(set_code), real)
        )
        assert opened_rate == pytest.approx(real_rate, abs=0.006)
    for metric, z in scores.items():
        assert abs(z) <= 3.0, (metric, z)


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


def test_spm_bonus_sheet_cards_take_their_paper_rarity() -> None:
    collation = validate_collation.load_collation("spm")
    rarity = {card["name"]: card["rarity"] for card in collation["cards"]}
    bonus = set(validate_collation.bonus_cards(collation).values()) - {"Shock"}
    assert len(bonus) == 39
    assert {rarity[name] for name in bonus} == {"mythic"}
