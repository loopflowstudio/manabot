"""Offline checks for MTGJSON collation generation."""

import gzip
import hashlib
import json

import pytest

from scripts.cards import limited_sheets, refresh_collation, validate_collation


def test_validator_discovers_sets_from_collation_files(tmp_path):
    (tmp_path / "new.json").write_text('{"cards": []}')
    assert list(limited_sheets.collation_cards(tmp_path)) == ["new"]
    assert validate_collation.SETS == sorted(limited_sheets.collation_cards())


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
    ):
        monkeypatch.setattr(
            refresh_collation,
            "OVERRIDES",
            {("tla", "arena", "wildcard"): {"rarity_weights": bad_weights}},
        )
        with pytest.raises(ValueError, match="expected positive integer weights"):
            refresh_collation.build_booster("tla", "arena", booster, printings, index)
