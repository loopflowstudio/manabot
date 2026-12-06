"""The native format rules agree across count rows, masks and named decks."""

from collections.abc import Callable
from functools import cache
import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest

import managym
from managym.format import Constructed, Limited


@cache
def _card_ids() -> dict[str, int]:
    return {
        row["registry_name"]: row["card_def_id"]
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["eligibility"] == "eligible"
    }


def _rows(*decks: dict[str, int]) -> np.ndarray:
    ids = _card_ids()
    counts = np.zeros((len(decks), managym.CARD_DEFINITION_COUNT), dtype=np.int32)
    for row, deck in zip(counts, decks, strict=True):
        for name, count in deck.items():
            row[ids[name]] = count
    return counts


@pytest.mark.parametrize("format_type", [Constructed, Limited])
def test_available_matches_mask_and_legal_matches_named_decks(
    format_type: type[Constructed] | type[Limited],
) -> None:
    fmt = format_type(["Llanowar Elves", "Lightning Bolt"])
    named = (
        {"Llanowar Elves": 3},
        {"Llanowar Elves": 4, "Forest": 56},
        {"Forest": 59},
        {"Forest": 40},
    )
    decks = _rows(*named)
    copies, can_stop = fmt.available(decks)
    legal = fmt.legal(decks)
    assert copies.shape == decks.shape and copies.dtype == np.int32
    assert can_stop.shape == legal.shape == (len(named),)
    assert can_stop.dtype == legal.dtype == np.bool_

    for mask in (fmt.cards, fmt.unlimited, fmt.basics):
        assert mask.shape == (managym.CARD_DEFINITION_COUNT,)
        assert mask.dtype == np.bool_
    ids = _card_ids()
    assert fmt.basics[ids["Forest"]] and not fmt.basics[ids["Llanowar Elves"]]
    assert fmt.cards[ids["Llanowar Elves"]] and not fmt.cards[ids["Giant Growth"]]
    assert set(fmt.basic_cards()) == set(Limited.basic_cards())

    slots = 60 - decks.sum(axis=1, keepdims=True)
    limit = 0 if fmt.max_copies is None else fmt.max_copies
    mask_offers = np.where(
        fmt.unlimited, slots, np.where(fmt.cards, np.minimum(limit - decks, slots), 0)
    )
    np.testing.assert_array_equal(copies, mask_offers)
    assert list(copies[:, ids["Forest"]]) == [57, 0, 1, 20]
    if format_type is Constructed:
        assert list(copies[:, ids["Llanowar Elves"]]) == [1, 0, 1, 4]
        assert list(legal) == [False, True, False, False]
    else:
        assert list(copies[:, ids["Llanowar Elves"]]) == [57, 0, 1, 20]
        assert list(legal) == [False, True, True, True]
    assert (
        list(can_stop)
        == list(legal)
        == [fmt.issues(managym.Deck(main)) == [] for main in named]
    )


def test_constructed_limits_and_unreachable_rows() -> None:
    fmt = Constructed(
        ["Llanowar Elves", "Lightning Bolt"],
        min_cards=100,
        max_copies=1,
        max_sideboard=0,
        unlimited=("Lightning Bolt",),
        include_basics=False,
    )
    assert (fmt.min_cards, fmt.max_copies, fmt.max_sideboard) == (100, 1, 0)
    ids = _card_ids()
    copies, can_stop = fmt.available(_rows({}))
    assert not can_stop[0]
    assert copies[0, ids["Forest"]] == 0
    assert fmt.basics[ids["Forest"]]
    assert not fmt.cards[ids["Forest"]] and not fmt.unlimited[ids["Forest"]]
    assert copies[0, ids["Lightning Bolt"]] == 100
    assert fmt.legal(_rows({"Lightning Bolt": 100}))[0]
    assert fmt.issues({"Lightning Bolt": 100}) == []

    unreachable = [
        ({"Giant Growth": 1, "Lightning Bolt": 99}, "Giant Growth: not legal"),
        (
            {"Llanowar Elves": 2, "Lightning Bolt": 98},
            "Llanowar Elves: deck exceeds the copy limit of 1",
        ),
    ]
    for deck, message in unreachable:
        rows = _rows({"Lightning Bolt": 100}, deck)
        assert list(fmt.legal(rows)) == [True, False]
        with pytest.raises(ValueError, match=f"row 1: {message}"):
            fmt.available(rows)
    with pytest.raises(ValueError, match="row 0: deck of 101 cards exceeds"):
        fmt.available(_rows({"Lightning Bolt": 101}))
    assert fmt.legal(_rows({"Lightning Bolt": 101}))[0]

    row = _rows({"Lightning Bolt": 100})
    fixture = next(
        row
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["registry_name"] == "Crossroads of Destiny"
    )
    row[0, fixture["card_def_id"]] = 1
    assert not fmt.legal(row)[0]
    with pytest.raises(ValueError, match="row 0: Crossroads of Destiny: not supported"):
        fmt.available(row)


@pytest.mark.parametrize("name", ["Ally Token", "Crossroads of Destiny", "Not a Card"])
def test_fixed_lists_reject_ineligible_names(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Limited([name])
    with pytest.raises(ValueError, match=name):
        Constructed([], unlimited=[name])
    with pytest.raises(ValueError, match=name):
        Constructed([name])


def test_fixed_list_configuration_and_empty_batches() -> None:
    for min_cards in (-1, 0, 1001):
        with pytest.raises(ValueError, match="min_cards"):
            Constructed([], min_cards=min_cards)
    for max_copies in (-1, 0, 2**31):
        with pytest.raises(ValueError, match="max_copies"):
            Constructed([], max_copies=max_copies)
    with pytest.raises(ValueError, match="max_sideboard"):
        Constructed([], max_sideboard=-1)
    with pytest.raises(ValueError, match="Llanowar Elves"):
        Constructed([], unlimited=["Llanowar Elves"])
    assert Constructed([], unlimited=["Forest"]).unlimited[_card_ids()["Forest"]]
    with pytest.raises(ValueError, match="Forest"):
        Constructed([], unlimited=["Forest"], include_basics=False)
    with pytest.raises(ValueError, match="Forest: basic lands are forbidden"):
        Constructed(["Forest"], include_basics=False)

    empty = _rows()
    for fmt in (Constructed([], include_basics=False), Limited([])):
        copies, can_stop = fmt.available(empty)
        assert copies.shape == empty.shape
        assert can_stop.shape == fmt.legal(empty).shape == (0,)
        with pytest.raises(ValueError, match="^build size cap"):
            fmt.available(empty, 39)
        with pytest.raises(ValueError, match="integer array"):
            fmt.legal(empty.astype(float))
        with pytest.raises(ValueError, match="shape"):
            fmt.available(empty[:, :-1])
        with pytest.raises(ValueError, match="row 0: counts"):
            fmt.available(_rows({"Forest": -1}))


def test_limited_offers_clip_pool_remainder_to_slots_left() -> None:
    limited = Limited()
    pool = _rows({"Llanowar Elves": 6})
    decks = _rows({"Forest": 39})
    copies, can_stop = limited.available(decks, 40, pools=pool)
    slots_left = 40 - decks.sum(axis=1, keepdims=True)
    expected = np.where(
        limited.basics, slots_left, np.minimum(pool - decks, slots_left)
    )
    np.testing.assert_array_equal(copies, expected)
    assert copies[0, _card_ids()["Llanowar Elves"]] == 1
    assert copies[0, _card_ids()["Forest"]] == 1
    assert not can_stop[0]


def test_limited_rejects_pool_first_positional_calls() -> None:
    limited = Limited()
    named = {"Forest": 39, "Llanowar Elves": 1}
    decks = _rows(named)
    pool = managym.CardPool({"Llanowar Elves": 6})
    pools = pool.counts[None, :]
    expected, can_stop = limited.available(decks, 41, pools=pools)
    assert can_stop.tolist() == [True]
    np.testing.assert_array_equal(
        limited.available(decks=decks, pools=pools, max_cards=41)[0], expected
    )
    assert limited.legal(decks, pools=pools).tolist() == [True]
    assert limited.issues(named, pool=pool) == []
    with pytest.raises(TypeError):
        limited.available(pools, decks, 41)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        limited.legal(pools, decks)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        limited.issues(pool, named)  # type: ignore[call-arg]


@pytest.mark.parametrize("cap", [-1, 0, 39, 1001])
def test_limited_rejects_invalid_caps_before_building(cap: int) -> None:
    limited = Limited()
    empty = _rows()
    with pytest.raises(ValueError, match=r"build size cap must be in 40\.\.=1000"):
        limited.available(empty, cap, pools=empty)
    with pytest.raises(ValueError, match=r"build size cap must be in 40\.\.=1000"):
        limited.build(managym.CardPool({}), cap)


def test_limited_offers_fit_signed_int32_with_maximum_pool_count() -> None:
    decks = _rows({}, {"Llanowar Elves": 1})
    pools = np.zeros_like(decks, dtype=np.uint32)
    elves = _card_ids()["Llanowar Elves"]
    limited = Limited()
    pools[:, elves] = np.iinfo(np.uint32).max
    copies, _ = limited.available(decks, pools=pools)
    assert copies.dtype == np.int32
    np.testing.assert_array_equal(copies[:, elves], [60, 59])
    assert not limited.legal(decks, pools=pools).any()
    assert not limited.legal(pools, pools=pools).any()


def test_unscoped_limited_requires_pool_and_set_scoped_validates_pools() -> None:
    unscoped = Limited()
    empty = _rows()
    with pytest.raises(ValueError, match="requires pools"):
        unscoped.available(empty)
    with pytest.raises(ValueError, match="requires pools"):
        unscoped.legal(empty)
    with pytest.raises(ValueError, match="requires pool"):
        unscoped.issues({"Forest": 40})
    assert unscoped.cards.sum() == len(_card_ids())
    np.testing.assert_array_equal(unscoped.cards, unscoped.unlimited)

    scoped = Limited(["Llanowar Elves"])
    good_pool = managym.CardPool({"Llanowar Elves": 2})
    bad_pool = managym.CardPool({"Giant Growth": 1})
    assert scoped.build(good_pool).available["Llanowar Elves"] == 2
    with pytest.raises(ValueError, match="Giant Growth: not legal in this format"):
        scoped.build(bad_pool)
    with pytest.raises(ValueError, match="Giant Growth: not legal in this format"):
        scoped.legal(_rows({"Forest": 40}), pools=_rows({"Giant Growth": 1}))
    with pytest.raises(ValueError, match="Giant Growth: not legal in this format"):
        scoped.available(_rows({}), pools=_rows({"Giant Growth": 1}))
    with pytest.raises(ValueError, match="Giant Growth: not legal in this format"):
        scoped.issues({"Forest": 40}, pool=bad_pool)
    good_rows = _rows(good_pool.cards)
    copies, _ = scoped.available(_rows({}), pools=good_rows)
    assert copies[0, _card_ids()["Llanowar Elves"]] == 2
    named = {"Forest": 38, "Llanowar Elves": 2}
    assert scoped.legal(_rows(named), pools=good_rows)[0]
    assert scoped.issues(named, pool=good_pool) == []
    issues = scoped.issues({"Forest": 39, "Giant Growth": 1}, pool=good_pool)
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("format_card", "Giant Growth", "main")
    ]
    with_pool = scoped.issues({"Forest": 39}, pool=good_pool)
    assert with_pool == scoped.issues({"Forest": 39})
    assert with_pool[0].message == "Limited requires at least 40 main-deck cards"


@pytest.mark.parametrize(
    ("deck", "expected"),
    [
        (
            {"Crossroads of Destiny": 40},
            [("unsupported", "Crossroads of Destiny")],
        ),
        ({"Forest": 39}, [("format", None)]),
        ({"Forest": 40}, []),
        ({"Forest": 40, "Llanowar Elves": 1}, [("pool_count", "Llanowar Elves")]),
        ({"Forest": 0}, [("count", "Forest"), ("format", None)]),
        ({}, [("format", None)]),
    ],
)
def test_named_deck_issues_match_deck_records(
    deck: dict[str, int], expected: list[tuple[str, str | None]]
) -> None:
    limited = Limited()
    pool = managym.CardPool({})
    record = managym.Deck(deck)
    issues = limited.issues(deck, pool=pool)
    assert issues == limited.issues(record, pool=pool)
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        (code, name, "main") for code, name in expected
    ]
    for fmt in (Constructed([]), Limited([])):
        assert fmt.issues(deck) == fmt.issues(record)


@pytest.mark.parametrize(
    ("deck", "error", "message"),
    [
        ({1: 2}, TypeError, "(?i)str"),
        ({"Forest": True}, ValueError, "Forest"),
        ({"Forest": 2.0}, ValueError, "Forest"),
        ({"Forest": -1}, ValueError, "Forest"),
    ],
)
def test_issues_reject_malformed_card_counts(
    deck: dict[object, object], error: type[Exception], message: str
) -> None:
    malformed = cast("dict[str, int]", deck)
    limited = Limited()
    pool = managym.CardPool({})
    with pytest.raises(error, match=message):
        limited.issues(malformed, pool=pool)
    for fmt in (Constructed([]), Limited([])):
        with pytest.raises(error, match=message):
            fmt.issues(malformed)


def test_fixed_list_reprs_describe_the_format() -> None:
    fmt = Constructed(["Llanowar Elves"], include_basics=False, max_sideboard=None)
    assert repr(fmt) == (
        "Constructed(cards=1, min_cards=60, max_copies=4, max_sideboard=None)"
    )
    assert repr(Limited()) == "Limited()"
    limited = Limited([])
    assert repr(limited) == f"Limited(cards={len(limited.basic_cards())})"


def test_full_deck_diagnostics_cover_both_sections() -> None:
    fmt = Constructed(["Llanowar Elves"])
    main = {"Llanowar Elves": 3, "Forest": 57}
    assert fmt.issues(managym.Deck(main, {"Llanowar Elves": 1})) == []
    assert fmt.issues(managym.Deck(main, {"Island": 15})) == []
    issues = fmt.issues(managym.Deck(main, {"Island": 16}))
    assert [(i.code, i.section) for i in issues] == [("format", "sideboard")]

    deck = managym.Deck(main, {"Llanowar Elves": 2, "Island": 16, "Giant Growth": 1})
    assert [(i.code, i.card_name, i.section) for i in fmt.issues(deck)] == [
        ("format_card", "Giant Growth", "sideboard"),
        ("copy_limit", "Llanowar Elves", None),
        ("format", None, "sideboard"),
    ]
    issues = fmt.issues(
        managym.Deck({}, {"Crossroads of Destiny": 1, "Not a Card": 1, "Forest": 0})
    )
    assert {(i.code, i.card_name, i.section) for i in issues} == {
        ("unsupported", "Crossroads of Destiny", "sideboard"),
        ("unknown", "Not a Card", "sideboard"),
        ("count", "Forest", "sideboard"),
        ("format", None, "main"),
    }
    assert all("development-v1" not in i.message for i in issues)
    assert fmt.issues({"Forest": 59})[0].section == "main"

    uncapped = Constructed([], max_sideboard=None)
    assert uncapped.issues(managym.Deck({"Forest": 60}, {"Island": 940})) == []
    issues = uncapped.issues(managym.Deck({"Forest": 60}, {"Island": 941}))
    assert len(issues) == 1 and "1000-card resource limit" in issues[0].message
    no_sideboard = Constructed([], max_sideboard=0)
    issues = no_sideboard.issues(managym.Deck({"Forest": 60}, {"Island": 1}))
    assert [(i.code, i.section) for i in issues] == [("format", "sideboard")]
    issues = no_sideboard.issues(managym.Deck({"Forest": 60}, {"Not a Card": 941}))
    assert [(i.code, i.section) for i in issues] == [
        ("unknown", "sideboard"),
        ("format", "sideboard"),
        ("format", None),
    ]

    limited = Limited()
    pool = managym.CardPool({"Llanowar Elves": 6})
    main = {"Llanowar Elves": 3, "Forest": 37}
    assert limited.issues(managym.Deck(main, {"Llanowar Elves": 3}), pool=pool) == []
    issues = limited.issues(managym.Deck(main, {"Llanowar Elves": 4}), pool=pool)
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("pool_count", "Llanowar Elves", None)
    ]


@pytest.mark.parametrize(
    ("main_copies", "sideboard_copies", "section"),
    [(5, 0, "main"), (0, 5, "sideboard"), (5, 1, None), (1, 5, None)],
)
def test_copy_limit_identifies_sections_holding_the_card(
    main_copies: int, sideboard_copies: int, section: str | None
) -> None:
    fmt = Constructed(["Llanowar Elves"])
    main = {"Forest": 60 - main_copies}
    if main_copies:
        main["Llanowar Elves"] = main_copies
    sideboard = {"Llanowar Elves": sideboard_copies} if sideboard_copies else {}
    issues = fmt.issues(managym.Deck(main, sideboard))
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("copy_limit", "Llanowar Elves", section)
    ]


def test_tla_booster_format_includes_exactly_the_main_set_and_bonus_sheet() -> None:
    tla = {
        row["registry_name"]
        for row in managym.set_cards(["tla"])
        if row["eligibility"] == "eligible"
    }
    fixture = (
        Path(__file__).resolve().parents[2]
        / "managym/cards/tests/fixtures/tle-bonus-sheet.jsonl"
    )
    bonus = {
        json.loads(line)["card_name"]
        for line in fixture.read_text(encoding="utf-8").splitlines()
    }
    assert len(tla) == 286 and len(bonus) == 61 and tla.isdisjoint(bonus)
    fmt = Limited.of_boosters(["tla"])
    assert (fmt.min_cards, fmt.max_copies, fmt.max_sideboard) == (40, None, None)
    np.testing.assert_array_equal(fmt.cards, fmt.unlimited)
    ids = _card_ids()
    constructed_cards = Constructed.of_sets(["tla"]).cards
    assert {name for name, i in ids.items() if constructed_cards[i]} == tla
    named = (
        {"Accumulate Wisdom": 39},
        {"Lightning Strike": 40},
        {"Force of Negation": 60},
    )
    decks = _rows({}, *named)
    copies, can_stop = fmt.available(decks)
    cards = fmt.cards
    assert {name for name, i in ids.items() if cards[i]} == tla | bonus
    np.testing.assert_array_equal(copies[0], cards.astype(np.int32) * 60)
    assert list(can_stop) == list(fmt.legal(decks)) == [False, False, True, True]
    assert fmt.issues({"Force of Negation": 60}) == []
    assert not cards[ids["Aang, Air Nomad"]]
    with pytest.raises(ValueError, match="1000-card resource limit"):
        managym.CardPool(dict.fromkeys(tla | bonus, 60))


def test_wastes_is_unlimited_in_constructed_but_off_the_basic_land_station() -> None:
    wastes = _card_ids()["Wastes"]
    assert "Wastes" not in Limited.basic_cards()
    assert not Limited().basics[wastes]
    for code in ("tla", "fdn", "fra"):
        assert not Limited.of_boosters([code]).cards[wastes]
        assert not Constructed.of_sets([code]).cards[wastes]
    fmt = Constructed(["Wastes"])
    assert fmt.cards[wastes] and fmt.unlimited[wastes]
    assert fmt.legal(_rows({"Wastes": 60}))[0]
    pool = managym.CardPool({"Wastes": 2})
    copies, _ = Limited().available(_rows({}), pools=_rows({"Wastes": 2}))
    assert copies[0, wastes] == 2
    assert [
        issue.card_name
        for issue in Limited().issues({"Wastes": 3, "Forest": 37}, pool=pool)
    ] == ["Wastes"]


def test_limited_booster_sets_report_missing_indexes() -> None:
    for code in ("spg", "tle", "plst", "sos"):
        with pytest.raises(
            ValueError, match=rf'no booster index for "{code}".*Limited\(cards\)'
        ):
            Limited.of_boosters(["tla", code])


def test_fdn_booster_format_includes_exactly_the_foundations_special_guests() -> None:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "managym/cards/tests/fixtures/fdn-spg-bonus-sheet.jsonl"
    )
    bonus = {
        json.loads(line)["card_name"]
        for line in fixture.read_text(encoding="utf-8").splitlines()
    }
    ids = _card_ids()
    fdn = Limited.of_boosters(["fdn"])
    limited = fdn.cards
    constructed = Constructed.of_sets(["fdn"]).cards
    limited_cards = {name for name, i in ids.items() if limited[i]}
    constructed_cards = {name for name, i in ids.items() if constructed[i]}
    assert len(bonus) == 10
    assert limited_cards - constructed_cards == bonus
    assert len(limited_cards & constructed_cards) == 276
    assert len(limited_cards) == 286
    assert fdn.issues({"Forest": 30, **dict.fromkeys(bonus, 1)}) == []
    assert "Llanowar Elves" in limited_cards
    for name in ("Aggressive Mammoth", "Arcanis the Omnipotent"):
        assert name in constructed_cards - limited_cards
        assert [issue.card_name for issue in fdn.issues({"Forest": 39, name: 1})] == [
            name
        ]


def test_fra_booster_format_includes_main_set_and_special_guests() -> None:
    fmt = Limited.of_boosters(["fra"])
    deck = {"Ajani Resolute": 1, "Necrodominance": 1, "Swamp": 38}
    assert fmt.cards.sum() == 295
    assert fmt.issues(deck, pool=managym.CardPool(deck)) == []
    assert [
        issue.card_name for issue in fmt.issues({"Force of Negation": 1, "Swamp": 39})
    ] == ["Force of Negation"]


def test_limited_booster_sets_union() -> None:
    tla = Limited.of_boosters(["tla"])
    fdn = Limited.of_boosters(["fdn"])
    both = Limited.of_boosters(["tla", "fdn", "tla"])
    np.testing.assert_array_equal(both.cards, tla.cards | fdn.cards)


def test_constructed_of_sets_uses_printings_and_constructor_options() -> None:
    fmt = Constructed.of_sets(
        ("tla", "tle"),
        min_cards=30,
        max_copies=1,
        max_sideboard=0,
        unlimited=["Epic Downfall"],
        include_basics=False,
    )
    copies, can_stop = fmt.available(_rows({}))
    ids = _card_ids()
    assert copies[0, ids["Lightning Strike"]] == 1
    assert copies[0, ids["Bloodchief Ascension"]] == 1
    assert copies[0, ids["Epic Downfall"]] == 60
    assert copies[0, ids["Forest"]] == 0
    assert fmt.basics[ids["Forest"]] and not fmt.cards[ids["Forest"]]
    assert copies[0, ids["Pop Quiz"]] == 0
    assert not can_stop[0]
    assert (fmt.min_cards, fmt.max_sideboard) == (30, 0)


def test_fdn_constructed_derives_hare_apparent_copy_limit() -> None:
    fmt = Constructed.of_sets(["fdn"])
    ids = _card_ids()
    hare, elves = ids["Hare Apparent"], ids["Llanowar Elves"]
    assert fmt.cards[hare] and fmt.unlimited[hare] and not fmt.basics[hare]
    assert not fmt.unlimited[elves]

    main = {"Hare Apparent": 32, "Llanowar Elves": 4, "Plains": 24}
    assert fmt.issues(managym.Deck(main, {"Hare Apparent": 15})) == []
    issues = fmt.issues(managym.Deck(main, {"Hare Apparent": 14, "Llanowar Elves": 1}))
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("copy_limit", "Llanowar Elves", None)
    ]
    over = {**main, "Llanowar Elves": 5, "Plains": 23}
    assert fmt.legal(_rows(main, over)).tolist() == [True, False]

    copies, can_stop = fmt.available(_rows({"Hare Apparent": 10, "Llanowar Elves": 4}))
    assert (copies[0, hare], copies[0, elves]) == (46, 0)
    assert not can_stop[0]


def test_hare_apparent_copy_limit_composes_with_format_options() -> None:
    fmt = Constructed.of_sets(["fdn"], max_copies=1, include_basics=False)
    ids = _card_ids()
    hare, elves, plains = (
        ids[name] for name in ("Hare Apparent", "Llanowar Elves", "Plains")
    )
    copies, _ = fmt.available(_rows({}))
    assert (copies[0, hare], copies[0, elves], copies[0, plains]) == (60, 1, 0)
    assert fmt.legal(_rows({"Hare Apparent": 60}))[0]

    cards = ["Hare Apparent", "Llanowar Elves"]
    explicit = Constructed(cards)
    assert explicit.unlimited[hare] and not explicit.unlimited[elves]
    override = Constructed(cards, unlimited=cards)
    assert override.unlimited[[hare, elves]].all()


def test_hare_apparent_copy_limit_requires_format_legality() -> None:
    hare = _card_ids()["Hare Apparent"]
    for fmt in (Constructed.of_sets(["tla"]), Constructed(["Llanowar Elves"])):
        assert not fmt.cards[hare] and not fmt.unlimited[hare]
        copies, _ = fmt.available(_rows({}))
        assert copies[0, hare] == 0
        issues = fmt.issues({"Hare Apparent": 1, "Plains": 59})
        assert [(i.code, i.card_name) for i in issues] == [
            ("format_card", "Hare Apparent")
        ]
    with pytest.raises(
        ValueError, match="Hare Apparent: unlimited cards must be legal"
    ):
        Constructed(["Llanowar Elves"], unlimited=["Hare Apparent"])


def test_limited_pool_caps_hare_apparent() -> None:
    limited = Limited.of_boosters(["fdn"])
    hare = _card_ids()["Hare Apparent"]
    pool = managym.CardPool({"Hare Apparent": 2})
    pools = _rows(pool.cards, pool.cards)
    decks = _rows(
        {"Hare Apparent": 2, "Plains": 38}, {"Hare Apparent": 3, "Plains": 37}
    )
    assert limited.legal(decks, pools=pools).tolist() == [True, False]
    assert limited.legal(decks).all()
    copies, _ = limited.available(_rows({}), pools=pools[:1])
    assert copies[0, hare] == 2
    issues = limited.issues(
        managym.Deck({"Hare Apparent": 2, "Plains": 38}, {"Hare Apparent": 1}),
        pool=pool,
    )
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("pool_count", "Hare Apparent", None)
    ]


@pytest.mark.parametrize(
    ("factory", "set_kind"),
    [(Limited.of_boosters, "booster set"), (Constructed.of_sets, "set")],
)
def test_set_factories_reject_typos_and_empty_input(
    factory: Callable[..., Limited | Constructed], set_kind: str
) -> None:
    with pytest.raises(ValueError, match=f'unknown {set_kind} "tlx"'):
        factory(["tla", "tlx"])
    with pytest.raises(ValueError, match="at least one set code"):
        factory([])
    with pytest.raises(
        TypeError, match="sets must be a sequence of set codes, not str"
    ):
        factory("tla")


def test_format_constructors_reject_bare_card_names() -> None:
    for factory in (Limited, Constructed):
        with pytest.raises(
            TypeError, match="cards must be a sequence of card names, not str"
        ):
            factory("Lightning Strike")
    with pytest.raises(
        TypeError, match="unlimited must be a sequence of card names, not str"
    ):
        Constructed(["Lightning Strike"], unlimited="Lightning Strike")
