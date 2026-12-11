"""Offline checks for MTGJSON collation generation."""

import gzip
import hashlib
import json

import pytest

from scripts.cards import limited_sheets, refresh_collation, validate_collation


def test_validator_discovers_sets_from_collation_files(tmp_path):
    (tmp_path / "new.json").touch()
    assert limited_sheets.collated_sets(tmp_path) == ["new"]
    assert validate_collation.SETS == limited_sheets.collated_sets()


def test_overrides_reject_unknown_set_before_reading_sources(monkeypatch):
    monkeypatch.setattr(
        refresh_collation, "OVERRIDES", {("new", "arena", "wildcard"): {}}
    )
    monkeypatch.setattr("sys.argv", ["refresh_collation.py"])
    with pytest.raises(SystemExit, match="OVERRIDES entries match no set.*new"):
        refresh_collation.main()


def test_cache_only_accepts_the_pinned_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh_collation, "CACHE", tmp_path)
    payload = {"meta": {"version": "fixture", "date": "2026-12-06"}, "data": {}}
    raw = gzip.compress(json.dumps(payload).encode())
    monkeypatch.setattr(refresh_collation.subprocess, "check_output", lambda cmd: raw)

    with pytest.raises(SystemExit, match="does not match pinned"):
        refresh_collation.fetch("tla")
    assert not list(tmp_path.iterdir())

    monkeypatch.setattr(refresh_collation, "MTGJSON_VERSION", "fixture")
    assert refresh_collation.fetch("tla") == (payload, hashlib.sha256(raw).hexdigest())
    assert (tmp_path / "fixture" / "TLA.json.gz").read_bytes() == raw


@pytest.mark.parametrize(
    ("rare_weights", "expected"),
    [
        ({"rare_or_mythic": 6}, [[0, 3], [1, 3], [2, 1], [3, 2]]),
        ({"rare": 8, "mythic": 1}, [[0, 3], [1, 6], [2, 2], [3, 1]]),
    ],
)
def test_rarity_override_uses_printing_rarity_before_merging_oracle_ids(
    monkeypatch, rare_weights, expected
):
    rarity_weights = {"common": 2, "uncommon": 1, **rare_weights}
    monkeypatch.setitem(
        refresh_collation.OVERRIDES,
        ("tla", "arena", "wildcard"),
        {"rarity_weights": rarity_weights},
    )
    printings = {
        uuid: {"identifiers": {"scryfallOracleId": oid}, "rarity": rarity}
        for uuid, oid, rarity in [
            ("c", "shared", "common"),
            ("u", "shared", "uncommon"),
            ("r1", "rare1", "rare"),
            ("r2", "rare2", "rare"),
            ("m", "mythic", "mythic"),
        ]
    }
    booster = {
        "sheets": {"wildcard": {"cards": {"c": 13, "u": 7, "r1": 6, "r2": 2, "m": 4}}},
        "boosters": [{"contents": {"wildcard": 1}, "weight": 1}],
    }
    index = {"shared": 0, "rare1": 1, "rare2": 2, "mythic": 3}
    result = refresh_collation.build_booster("tla", "arena", booster, printings, index)
    assert result["sheets"]["wildcard"] == {
        "balance_colors": False,
        "fixed": False,
        "allow_duplicates": False,
        "cards": expected,
    }

    printings["u"]["rarity"] = "special"
    with pytest.raises(ValueError, match="unsupported rarity 'special'"):
        refresh_collation.build_booster("tla", "arena", booster, printings, index)


def test_booster_rejects_unknown_sheet_option(monkeypatch):
    monkeypatch.setitem(
        refresh_collation.OVERRIDES,
        ("tla", "arena", "wildcard"),
        {"unknown_option": True},
    )
    with pytest.raises(TypeError, match="unknown_option"):
        refresh_collation.build_booster(
            "tla", "arena", {"sheets": {"wildcard": {}}}, {}, {}
        )


@pytest.mark.parametrize(
    "weights",
    [
        {"rare": 1},
        {"rare_or_mythic": 1, "rare": 1},
        {"rare_or_mythic": 1, "mythic": 1},
        {"rare_or_mythic": 0},
        {"rare_or_mythic": True},
    ],
)
def test_rarity_override_requires_positive_integer_weights_for_each_bucket(weights):
    with pytest.raises(ValueError, match="expected positive integer weights"):
        refresh_collation.rescale_rarity(
            {"r": 1, "m": 1},
            {"r": {"rarity": "rare"}, "m": {"rarity": "mythic"}},
            weights,
            ("fin", "arena", "rareMythic"),
        )


def test_card_weights_add_remove_and_collapse_printings_before_rarity_override():
    printings = {
        uuid: {
            "name": name,
            "identifiers": {"scryfallOracleId": name},
            "rarity": rarity,
        }
        for uuid, name, rarity in [
            ("ua", "Peer", "uncommon"),
            ("ub", "Peer", "uncommon"),
            ("ca", "Collapse", "uncommon"),
            ("cb", "Collapse", "uncommon"),
            ("w", "Remove", "common"),
            ("r", "Rare", "rare"),
            ("sr", "Add", "rare"),
            ("su", "Add", "uncommon"),
        ]
    }
    cards = {"ua": 2, "ub": 4, "ca": 5, "cb": 7, "w": 8, "r": 1}
    result = refresh_collation.build_sheet(
        {"cards": cards},
        printings,
        {"Peer": 0, "Collapse": 1, "Remove": 2, "Rare": 3, "Add": 4},
        ("fin", "arena", "sheet"),
        card_weights={"Collapse": "Peer", "Remove": None, "Add": "Peer"},
        rarity_weights={"uncommon": 3, "rare": 1},
    )
    assert result["cards"] == [[0, 1], [1, 1], [3, 1], [4, 1]]
    assert cards == {"ua": 2, "ub": 4, "ca": 5, "cb": 7, "w": 8, "r": 1}


@pytest.mark.parametrize(
    "card_weights",
    [{"Unknown": None}, {"Unknown": "Peer"}, {"Peer": "Unknown"}],
)
def test_card_weights_reject_unmatched_names(card_weights):
    with pytest.raises(ValueError, match="card 'Unknown'"):
        refresh_collation.build_sheet(
            {"cards": {"u": 1}},
            {
                "u": {
                    "name": "Peer",
                    "identifiers": {"scryfallOracleId": "peer"},
                    "rarity": "uncommon",
                }
            },
            {"peer": 0},
            ("fin", "arena", "sheet"),
            card_weights=card_weights,
        )


def test_arena_set_booster_is_read_from_that_sets_files(monkeypatch):
    def card(uuid, name, rarity, **extra):
        return {
            "uuid": uuid,
            "name": name,
            "identifiers": {"scryfallOracleId": name},
            "rarity": rarity,
            "types": ["Creature"],
            **extra,
        }

    def booster(cards, sources):
        return {
            "sourceSetCodes": sources,
            "sheets": {"s": {"cards": dict.fromkeys(cards, 1)}},
            "boosters": [{"contents": {"s": 1}, "weight": 1}],
        }

    def payload(cards, **boosters):
        meta = {"version": "v", "date": "d"}
        return {"meta": meta, "data": {"cards": cards, "booster": boosters}}

    files = {
        "spm": payload(
            [card("p1", "Hero", "common")], play=booster(["p1", "p2"], ["MAR", "SPM"])
        ),
        "mar": payload([card("p2", "Bonus", "mythic")]),
        "om1": payload(
            [card("a1", "Hero", "common", printedName="Omen // Back")],
            arena=booster(["a1", "a2"], ["OM1", "OMB"]),
        ),
        "omb": payload([card("a2", "Bonus", "rare")]),
    }
    monkeypatch.setattr(
        refresh_collation, "fetch", lambda code: (files[code.lower()], code.upper())
    )

    result = refresh_collation.build_set("spm")

    assert result["arena_set"] == "om1"
    assert list(result["source"]["files"]) == ["MAR", "OM1", "OMB", "SPM"]
    cards = {entry["name"]: entry for entry in result["cards"]}
    assert cards["Hero"]["arena_name"] == "Omen"
    assert "arena_name" not in cards["Bonus"]
    # The paper printing wins a rarity tie.
    assert cards["Bonus"]["rarity"] == "mythic"


def test_arena_printings_of_one_card_must_share_a_name():
    printings = {
        uuid: {
            "name": "Hero",
            "identifiers": {"scryfallOracleId": "hero"},
            "flavorName": name,
        }
        for uuid, name in [("a", "One"), ("b", "Two")]
    }
    with pytest.raises(ValueError, match="named both 'One' and 'Two'"):
        refresh_collation.arena_names(
            {"sheets": {"s": {"cards": {"a": 1, "b": 1}}}}, printings
        )


def test_validator_reads_arena_sets_under_their_own_event_and_names():
    assert validate_collation.source_url("spm").endswith(".OM1.PickTwoDraft.csv.gz")
    assert validate_collation.source_url("msh").endswith(".MSH.PremierDraft.csv.gz")
    collation = {"cards": [{"name": "Hero", "arena_name": "Omen"}]}
    assert validate_collation.canonical_names(collation)["Omen"] == "Hero"


def _paper_only(monkeypatch, boosters: tuple[str, str]) -> None:
    """MTGJSON data for a set that ships `play` and no Arena booster."""
    card = {
        "uuid": "c",
        "name": "Card",
        "rarity": "common",
        "types": ["Creature"],
        "identifiers": {"scryfallOracleId": "oid"},
    }
    booster = {
        "sourceSetCodes": ["NEW"],
        "sheets": {"common": {"cards": {"c": 1}}},
        "boosters": [{"contents": {"common": 1}, "weight": 1}],
    }
    payload = {
        "meta": {"version": "fixture", "date": "2026-12-10"},
        "data": {"cards": [card], "booster": {"play": booster}},
    }
    monkeypatch.setattr(refresh_collation, "fetch", lambda code: (payload, "digest"))
    monkeypatch.setitem(refresh_collation.BOOSTERS, "new", boosters)


def test_card_weights_override_may_add_a_card_no_sheet_draws(monkeypatch):
    monkeypatch.setattr(refresh_collation, "BOOSTERS", {"tla": ("play", "arena")})
    monkeypatch.setattr(
        refresh_collation,
        "OVERRIDES",
        {("tla", "arena", "guest"): {"card_weights": {"Alternate": "Drawn"}}},
    )
    cards = [
        {
            "uuid": name,
            "name": name,
            "identifiers": {"scryfallOracleId": name},
            "rarity": "mythic",
            "types": ["Artifact"],
        }
        for name in ("Drawn", "Alternate")
    ]
    booster = {
        "sourceSetCodes": ["TLA"],
        "sheets": {"guest": {"cards": {"Drawn": 1}}},
        "boosters": [{"contents": {"guest": 1}, "weight": 1}],
    }
    payload = {
        "meta": {"version": "fixture", "date": "2026-12-06"},
        "data": {"cards": cards, "booster": {"play": booster, "arena": booster}},
    }
    monkeypatch.setattr(refresh_collation, "fetch", lambda code: (payload, "digest"))

    built = refresh_collation.build_set("tla")

    names = [card["name"] for card in built["cards"]]
    drawn = {
        label: [
            names[i] for i, _ in built["boosters"][label]["sheets"]["guest"]["cards"]
        ]
        for label in ("paper", "arena")
    }
    assert drawn == {"paper": ["Drawn"], "arena": ["Alternate", "Drawn"]}


def test_paper_booster_serves_both_products_until_arena_departs(monkeypatch):
    _paper_only(monkeypatch, ("play", "play"))
    assert refresh_collation.build_set("new")["boosters"]["arena"] == "paper"

    monkeypatch.setitem(
        refresh_collation.OVERRIDES,
        ("new", "arena", "common"),
        {"balance_colors": True},
    )
    boosters = refresh_collation.build_set("new")["boosters"]
    assert boosters["arena"]["sheets"]["common"]["balance_colors"]
    assert not boosters["paper"]["sheets"]["common"]["balance_colors"]


def test_missing_arena_booster_names_the_fallback(monkeypatch):
    _paper_only(monkeypatch, ("play", "play-arena"))
    with pytest.raises(
        SystemExit, match=r'(?s)no play-arena booster.*\("play", "play"\)'
    ):
        refresh_collation.build_set("new")


def test_source_scale_moves_only_that_set_and_rarity():
    printings = {
        "a": {"setCode": "EOE", "rarity": "rare"},
        "b": {"setCode": "EOS", "rarity": "rare"},
        "c": {"setCode": "EOS", "rarity": "mythic"},
    }
    cards = {"a": 8, "b": 8, "c": 4}
    scales = {("EOS", "rare"): (9, 8)}
    assert refresh_collation.scale_source(cards, printings, scales, "sheet") == {
        "a": 64,
        "b": 72,
        "c": 32,
    }
    with pytest.raises(ValueError, match="match no printing"):
        refresh_collation.scale_source({"a": 8}, printings, scales, "sheet")
