"""The native format rules agree across count rows, masks and named decks."""

import numpy as np
import pytest

import managym
from managym.format import Constructed, Limited, SetLimited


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


@pytest.mark.parametrize("format_type", [Constructed, SetLimited])
def test_available_matches_mask_and_legal_matches_named_decks(
    format_type: type[Constructed] | type[SetLimited],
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
        ["Llanowar Elves", "Lightning Bolt", "Forest", "Forest"],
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
    assert copies[0, ids["Forest"]] == 1
    assert copies[0, ids["Island"]] == 0
    assert copies[0, ids["Lightning Bolt"]] == 100

    unreachable = [
        ({"Giant Growth": 1, "Lightning Bolt": 99}, "Giant Growth: not legal"),
        (
            {"Forest": 2, "Lightning Bolt": 98},
            "Forest: deck exceeds the copy limit of 1",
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

    unsupported = managym.unsupported_cards(["Crossroads of Destiny"])
    assert unsupported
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


@pytest.mark.parametrize("name", ["Ally", "Crossroads of Destiny", "Not a Card"])
def test_fixed_lists_reject_ineligible_names(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        SetLimited([name])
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

    empty = _rows()
    for fmt in (Constructed([], include_basics=False), SetLimited([])):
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
    with pytest.raises(ValueError, match="^build size cap"):
        Limited().available(empty, empty, 39)

    limited = Limited()
    pool = _rows({"Llanowar Elves": 6})
    copies, can_stop = limited.available(pool, _rows({"Forest": 39}), 40)
    assert copies[0, _card_ids()["Llanowar Elves"]] == 6
    assert not can_stop[0]


def test_full_deck_diagnostics_cover_both_sections() -> None:
    fmt = Constructed(["Llanowar Elves"])
    main = {"Llanowar Elves": 3, "Forest": 57}
    assert fmt.issues(managym.Deck(main, {"Llanowar Elves": 1})) == []
    assert fmt.issues(managym.Deck(main, {"Island": 15})) == []
    issues = fmt.issues(managym.Deck(main, {"Island": 16}))
    assert [(i.code, i.section) for i in issues] == [("format", "sideboard")]

    deck = managym.Deck(main, {"Llanowar Elves": 2, "Island": 16, "Giant Growth": 1})
    assert {(i.code, i.card_name, i.section) for i in fmt.issues(deck)} == {
        ("copy_limit", "Llanowar Elves", None),
        ("format_card", "Giant Growth", "sideboard"),
        ("format", None, "sideboard"),
    }
    issues = fmt.issues({"Llanowar Elves": 5, "Forest": 55})
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("copy_limit", "Llanowar Elves", "main")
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

    limited = Limited()
    pool = managym.CardPool({"Llanowar Elves": 6})
    main = {"Llanowar Elves": 3, "Forest": 37}
    assert limited.issues(pool, managym.Deck(main, {"Llanowar Elves": 3})) == []
    issues = limited.issues(pool, managym.Deck(main, {"Llanowar Elves": 4}))
    assert [(i.code, i.card_name, i.section) for i in issues] == [
        ("pool_count", "Llanowar Elves", None)
    ]


def test_set_limited_tla_list_is_not_a_pool() -> None:
    tla = [
        row["registry_name"]
        for row in managym.set_cards(["tla"])
        if row["eligibility"] == "eligible"
    ]
    assert len(tla) > 250
    fmt = SetLimited(tla)
    assert (fmt.min_cards, fmt.max_copies, fmt.max_sideboard) == (40, None, None)
    np.testing.assert_array_equal(fmt.cards, fmt.unlimited)
    ids = _card_ids()
    named = ({"Accumulate Wisdom": 39}, {"Accumulate Wisdom": 40}, {"Cat-Gator": 60})
    decks = _rows({}, *named)
    copies, can_stop = fmt.available(decks)
    assert (copies[0, [ids[name] for name in tla + fmt.basic_cards()]] == 60).all()
    assert copies[0, ids["Lightning Bolt"]] == 0
    assert list(can_stop) == list(fmt.legal(decks)) == [False, False, True, True]
    assert fmt.issues({"Cat-Gator": 60}) == []
    with pytest.raises(ValueError, match="1000-card resource limit"):
        managym.CardPool(dict.fromkeys(tla, 60))
