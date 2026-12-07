"""Both referees receive the same screened, seeded trophy main decks."""

from collections import Counter
import json

import pytest

from manabot.data import DataFile, DataManifest
from manabot.eval.forge import decks, run
from manabot.pools import Pool


def pool(pool_id, main, *, split="held_out"):
    return Pool(
        id=pool_id,
        cards={"Unimplemented Sideboard Card": 1},
        human_build=main,
        split=split,
    )


def test_screen_trophy_mains_not_training_or_unused_draft_cards():
    forest = pool("forest", {"Forest": 40})
    selected, excluded = decks.screen_trophies(
        [
            pool("train", {"Forest": 40}, split="train"),
            pool("missing", {"Forest": 38, "Imaginary Card": 1, "Island": 1}),
            forest,
            pool("short", {"Forest": 39}),
        ],
        {"Forest"},
    )
    assert selected == [forest]
    assert excluded == [
        {
            "deck_id": "missing",
            "main_size": 40,
            "unsupported_managym": ["Imaginary Card"],
            "missing_forge": ["Imaginary Card", "Island"],
        },
        {
            "deck_id": "short",
            "main_size": 39,
            "unsupported_managym": [],
            "missing_forge": [],
        },
    ]


def test_trophy_cli_uses_the_same_distinct_pairs_in_both_arms(tmp_path, monkeypatch):
    catalog = tmp_path / "cards.json"
    catalog.write_text('["Forest", "Island", "Swamp"]')
    manifest = DataManifest(
        store="r2://test", files={decks.FDN_POOLS: DataFile(sha256="a" * 64, bytes=1)}
    )
    pools = [pool(name, {name: 40}) for name in ("Forest", "Island", "Swamp", "Plains")]
    monkeypatch.setattr(decks, "card_catalog_path", lambda: catalog)
    monkeypatch.setattr(decks, "load_manifest", lambda: manifest)
    monkeypatch.setattr(decks, "fetch_data", lambda paths, **_: None)
    monkeypatch.setattr(decks, "read_pools", lambda *_: pools)
    captures = []

    def capture(pairs, *args, **kwargs):
        captures.append(pairs)
        return {}

    monkeypatch.setattr(run, "play_forge", capture)
    monkeypatch.setattr(run, "play_control", capture)
    for index, flags in enumerate(([], ["--control"])):
        output = tmp_path / f"{index}.json"
        run.main(
            [
                "--deck-suite",
                "fdn-trophies",
                "--pairs",
                "3",
                "--out",
                str(output),
                *flags,
            ]
        )
        receipt = json.loads(output.read_text())
        assert receipt["deck_screening"]["corpus_sha256"] == "a" * 64
        assert receipt["deck_screening"]["eligible_decks"] == 3
        assert receipt["deck_screening"]["excluded_decks"][0]["missing_forge"] == [
            "Plains"
        ]
        pools.reverse()  # Stable against source order.
    forge, control = captures
    assert forge == control
    assert Counter(p.deck_id for p in forge) == {"Forest": 1, "Island": 1, "Swamp": 1}
    assert [p.seed for p in forge] == [42, 43, 44]
    for pair in forge:
        first, second = pair.games()
        assert (first.seat, second.seat) == (0, 1)
        assert first.decks == second.decks == (pair.deck, pair.deck)
    with pytest.raises(ValueError, match="only 3 FDN trophy decks"):
        decks.trophy_main_decks(4, 42)
