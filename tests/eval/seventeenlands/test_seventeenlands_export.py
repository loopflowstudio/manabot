"""Offline wire conformance for a publicly shared 17Lands replay."""

from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from manabot.seventeenlands.client import (
    DeckBuild,
    DeckGroup,
    GameSummary,
    History,
)
from manabot.seventeenlands.export import arena_log, card_ids

FIXTURES = Path(__file__).parents[2] / "fixtures/arena_logs/17lands"
HARNESS = Path(__file__).parents[1] / "arena_log_harness.py"


def test_powered_cube_export_round_trips_through_pinned_parser(tmp_path: Path) -> None:
    log = gzip.decompress((FIXTURES / "games/dafore-powered-cube.log.gz").read_bytes())
    path = tmp_path / "Player.log"
    path.write_bytes(log)
    parsed = subprocess.run(
        [sys.executable, str(HARNESS), str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(parsed.stdout)
    assert payload["errors"] == []
    (game,) = payload["results"]
    assert (game["turns"], game["on_play"], game["won"], game["game_number"]) == (
        13,
        False,
        True,
        1,
    )
    replay = game["history"]
    assert replay["screen_name"] == "Dafore"
    assert replay["opponent_screen_name"] == "Opponent"
    assert (replay["seat_id"], replay["opponent_seat_id"]) == (2, 1)
    assert len(replay["events"]) == 431
    # Digest of the source API's ordered event array, independent of log framing.
    events = json.dumps(replay["events"], sort_keys=True, separators=(",", ":"))
    assert sha256(events.encode()).hexdigest() == (
        "488c992007ea9e2a5b2c334ce542dd01971fe6268dbe5908c67469ff2b786070"
    )

    deck = DeckBuild(
        groups=[
            DeckGroup(name="Maindeck", cards=game["maindeck_card_ids"]),
            DeckGroup(name="Sideboard", cards=game["sideboard_card_ids"]),
        ]
    )
    assert [len(group.cards) for group in deck.groups] == [40, 18]
    faces = json.loads((FIXTURES / "cards.json").read_bytes())
    assert set(map(int, faces)) == card_ids(deck, History.model_validate(replay))
    assert "90570" not in faces
    assert faces["83634"]["name"] == "Mox Emerald"
    assert faces["83634"]["scryfall_id"]


def test_export_redacts_chat_and_falls_back_to_event_time() -> None:
    history = History(
        seat_id=1,
        opponent_seat_id=2,
        events=[
            {
                "type": "GREMessageType_UIMessage",
                "uiMessage": {"onChat": {"text": "private detail"}},
            },
            {
                "type": "ClientMessageType_SelectNResp",
                "_timestamp": "2026-11-02T08:21:55.000",
                "selectNResp": {"ids": [1, 2]},
            },
        ],
    )
    deck = DeckBuild(groups=[DeckGroup(name="Maindeck", cards=[83634])])
    summary = GameSummary(
        match_id="match",
        event_name="Cube",
        on_play=True,
        won=False,
        win_type="ResultType_Draw",
        game_end_reason=None,
        game_number=2,
    )
    log = arena_log(
        history, deck, summary, player="Dafore", event_time=datetime(2026, 11, 2, 8, 0)
    )
    chat, response = log.splitlines()[2:4]
    assert chat.startswith("[UnityCrossThreadLogger]11/02/2026 08:00:00 ")
    assert '"onChat":{}' in chat
    assert "private detail" not in log
    assert response.startswith("[UnityCrossThreadLogger]11/02/2026 08:21:55 ")
    assert json.loads(response[response.index("{") :]) == {
        "clientToMatchServiceMessageType": "ClientToMatchServiceMessageType_ClientToGREMessage",
        "payload": history.events[-1],
    }


def test_card_ids_skip_ability_ids_but_include_playback_objects() -> None:
    history = History(
        seat_id=1,
        opponent_seat_id=2,
        events=[
            {
                "gameStateMessage": {
                    "gameObjects": [
                        {
                            "type": "GameObjectType_TriggerHolder",
                            "grpId": 5,
                            "objectSourceGrpId": 118898,
                        },
                        {
                            "type": "GameObjectType_Ability",
                            "grpId": 118898,
                            "objectSourceGrpId": 67518,
                        },
                        {
                            "type": "GameObjectType_Emblem",
                            "grpId": 2,
                            "objectSourceGrpId": 106223,
                        },
                    ]
                }
            }
        ],
    )
    deck = DeckBuild(groups=[DeckGroup(name="Maindeck", cards=[83634])])
    assert card_ids(deck, history) == {2, 5, 67518, 83634, 106223}
