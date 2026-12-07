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


def test_rarity_override_uses_printing_rarity_before_merging_oracle_ids(monkeypatch):
    rarity_weights = {"common": 2, "uncommon": 1, "rare_or_mythic": 6}
    monkeypatch.setattr(
        refresh_collation,
        "OVERRIDES",
        {("tla", "arena", "wildcard"): {"rarity_weights": rarity_weights}},
    )
    printings = {
        uuid: {"identifiers": {"scryfallOracleId": oid}, "rarity": rarity}
        for uuid, oid, rarity in [
            ("c", "shared", "common"),
            ("u", "shared", "uncommon"),
            ("r", "rare", "rare"),
            ("m", "mythic", "mythic"),
        ]
    }
    booster = {
        "sheets": {"wildcard": {"cards": {"c": 13, "u": 7, "r": 10, "m": 5}}},
        "boosters": [{"contents": {"wildcard": 1}, "weight": 1}],
    }
    result = refresh_collation.build_booster(
        "tla", "arena", booster, printings, {"shared": 0, "rare": 1, "mythic": 2}
    )
    assert result["sheets"]["wildcard"] == {
        "balance_colors": False,
        "fixed": False,
        "allow_duplicates": False,
        "cards": [[0, 3], [1, 4], [2, 2]],
    }

    printings["u"]["rarity"] = "special"
    with pytest.raises(ValueError, match="unsupported rarity 'special'"):
        refresh_collation.build_booster(
            "tla", "arena", booster, printings, {"shared": 0, "rare": 1, "mythic": 2}
        )


def test_overrides_reject_unknown_keys_and_invalid_rarity_weights(monkeypatch):
    printings = {
        "c": {"identifiers": {"scryfallOracleId": "common"}, "rarity": "common"},
        "u": {"identifiers": {"scryfallOracleId": "uncommon"}, "rarity": "uncommon"},
    }
    booster = {
        "sheets": {"wildcard": {"cards": {"c": 1, "u": 1}}},
        "boosters": [{"contents": {"wildcard": 1}, "weight": 1}],
    }
    index = {"common": 0, "uncommon": 1}

    monkeypatch.setattr(
        refresh_collation,
        "OVERRIDES",
        {("tla", "arena", "wildcard"): {"unknown_option": True}},
    )
    with pytest.raises(TypeError, match="unknown_option"):
        refresh_collation.build_booster("tla", "arena", booster, printings, index)

    for bad_weights in (
        {"common": 1},
        {"common": 1, "uncommon": 1, "rare_or_mythic": 1},
        {"common": 0, "uncommon": 1},
        {"common": True, "uncommon": 1},
    ):
        monkeypatch.setattr(
            refresh_collation,
            "OVERRIDES",
            {("tla", "arena", "wildcard"): {"rarity_weights": bad_weights}},
        )
        with pytest.raises(ValueError, match="expected positive integer weights"):
            refresh_collation.build_booster("tla", "arena", booster, printings, index)


def test_rarity_override_can_weight_rare_and_mythic_separately():
    printings = {
        uuid: {"identifiers": {"scryfallOracleId": oid}, "rarity": rarity}
        for uuid, oid, rarity in [
            ("r1a", "rare1", "rare"),
            ("r1b", "rare1", "rare"),
            ("r2", "rare2", "rare"),
            ("m", "mythic", "mythic"),
        ]
    }
    result = refresh_collation.build_sheet(
        {"cards": {"r1a": 2, "r1b": 1, "r2": 1, "m": 7}},
        printings,
        {"rare1": 0, "rare2": 1, "mythic": 2},
        ("fin", "arena", "rareMythic"),
        rarity_weights={"rare": 12, "mythic": 2},
    )
    assert result["cards"] == [[0, 9], [1, 3], [2, 2]]


@pytest.mark.parametrize("rarity", ["rare", "mythic"])
def test_rarity_override_rejects_mixed_rare_buckets(rarity):
    with pytest.raises(ValueError, match="cannot mix rare_or_mythic"):
        refresh_collation.rescale_rarity(
            {"r": 1, "m": 1},
            {"r": {"rarity": "rare"}, "m": {"rarity": "mythic"}},
            {"rare_or_mythic": 1, rarity: 1},
            ("fin", "arena", "rareMythic"),
        )


def test_rarity_override_requires_weights_for_all_sheet_buckets():
    with pytest.raises(ValueError, match="expected positive integer weights"):
        refresh_collation.rescale_rarity(
            {"r": 1, "m": 1},
            {"r": {"rarity": "rare"}, "m": {"rarity": "mythic"}},
            {"rare": 1},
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
