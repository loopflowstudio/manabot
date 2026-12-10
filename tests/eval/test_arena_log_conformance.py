"""Independent native-metric and pinned-public-parser conformance, offline."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from pydantic import JsonValue
import pytest

from manabot.eval.card_metrics import reduce_cards
from managym.export_arena import ArenaPrinting, CardMapping, export_capture
from tests.eval.test_card_evaluation import card_fixture

FIXTURES = Path(__file__).parents[1] / "fixtures"


def mapping() -> CardMapping:
    return CardMapping(
        printings=tuple(
            ArenaPrinting(
                card=f"{'a' * 64}:{i}",
                scryfall=json.loads(
                    (FIXTURES / f"arena-card-log/{name}.json").read_text()
                ),
            )
            for i, name in ((1, "mountain"), (2, "forest"))
        )
    )


def _parse_log(path: Path) -> dict[str, JsonValue]:
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("arena_log_harness.py")),
            str(path),
        ],
        cwd=path.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(result.stdout)
    assert payload["errors"] == []
    assert len(payload["results"]) == 1
    return payload["results"][0]


@pytest.mark.parametrize("viewer", [0, 1])
def test_export_matches_pinned_parser_fields_without_network(
    tmp_path: Path, viewer: int
) -> None:
    assert (
        sha256((FIXTURES / "seventeenlands/mtga_follower.py").read_bytes()).hexdigest()
        == "71117bdd8b1ef75cc019bbddfaeab9a69a02c5ef9efd741ec05a2e660918f77d"
    )
    game = card_fixture()
    log = export_capture(
        game.cards,
        viewer,
        mapping(),
        match_id=game.game,
        winner=game.winner,
        reason=game.trace.data.get("termination_reason"),
    )
    path = tmp_path / "game.log"
    path.write_text(log)
    parsed = _parse_log(path)
    printing = 70504 if viewer == 0 else 70505
    assert parsed["match_id"] == game.game
    assert parsed["opening_hand"] == [printing] * (2 if viewer == 0 else 1)
    assert parsed["maindeck_card_ids"] == [printing] * (3 if viewer == 0 else 2)
    assert parsed["sideboard_card_ids"] == []
    assert parsed["drawn_hands"] == [] and parsed["mulligans"] == []
    assert parsed["mulligan_count"] == parsed["opponent_mulligan_count"] == -1
    assert parsed["turns"] == 8
    assert parsed["on_play"] == (viewer == 0)
    assert parsed["won"] == (viewer == 0)
    assert parsed["win_type"] == "ResultType_WinLoss"
    assert parsed["history"]["seat_id"] == viewer + 1
    assert Counter(parsed["drawn_cards"]) == {printing: 6 if viewer == 0 else 2}
    # A bounce and tutor appear in parser hand sightings; native GIH excludes them.
    rows = reduce_cards(game, game.seat_players)
    assert next(r for r in rows if r.seat == viewer).gih_copies == (
        4 if viewer == 0 else 2
    )
    assert parsed["opponent_card_ids"] == ([] if viewer == 0 else [70504])
    for event in parsed["history"]["events"]:
        state = event["gameStateMessage"]
        for zone in state["zones"]:
            if (
                zone["type"] == "ZoneType_Library"
                or zone["type"] == "ZoneType_Hand"
                and zone["ownerSeatId"] != viewer + 1
            ):
                assert zone["objectInstanceIds"] == []


def test_export_refuses_unmapped_or_mislabeled_printings() -> None:
    game = card_fixture()
    unmapped = export_capture(
        game.cards, 0, CardMapping(printings=()), match_id=game.game, winner=game.winner
    )
    assert '"overlayGrpId":0' in unmapped
    wrong = mapping().printings[1].model_copy(update={"card": "a" * 64 + ":1"})
    with pytest.raises(ValueError, match="printing differs"):
        export_capture(
            card_fixture().cards,
            0,
            CardMapping(printings=(wrong,)),
            match_id="fixture",
            winner=0,
        )
