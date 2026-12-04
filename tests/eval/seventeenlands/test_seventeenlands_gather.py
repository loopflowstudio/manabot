"""Exercise the CLI, rank evidence, and export with a real Powered Cube history."""

import csv
from dataclasses import replace
import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest

from manabot.seventeenlands import card_metadata, client
from manabot.seventeenlands.cli import main
from manabot.seventeenlands.features import measure
from manabot.seventeenlands.positions import Card, Position
from managym.arena_log_reader import read_arena_games

FIXTURES = Path(__file__).parents[2] / "fixtures/arena_logs/17lands"
HISTORY_DRAFT = "a" * 32
LINKED_DRAFT = "b" * 32
ACCOUNT_TOKEN = "c" * 32
GUEST_DRAFT = "d" * 32


def test_gather_writes_replay_and_transcript_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = gzip.decompress(
        (FIXTURES / "games/dafore-powered-cube.log.gz").read_bytes()
    ).decode()
    entries = [json.loads(line[line.index("{") :]) for line in original.splitlines()]
    match = entries[0]["matchGameRoomStateChangedEvent"]["gameRoomInfo"][
        "gameRoomConfig"
    ]["matchId"]
    deck = entries[1]["greToClientEvent"]["greToClientMessages"][0]["connectResp"][
        "deckMessage"
    ]
    events = [
        entry["payload"]
        if "payload" in entry
        else entry["greToClientEvent"]["greToClientMessages"][0]
        for entry in entries[2:-2]
    ]
    gap = next(
        i for i, event in enumerate(events) if i > 100 and event.get("gameStateMessage")
    )
    incomplete_events = events[:gap] + events[gap + 1 :]
    faces = json.loads((FIXTURES / "cards.json").read_bytes())
    catalog = tmp_path / "sources.json"
    publication = {
        "published_at": "https://example.org/show-notes",
        "published_in": "Podcast show notes",
    }
    catalog.write_text(
        json.dumps(
            {
                "players": [
                    {
                        "slug": "dafore",
                        "name": "Dafore",
                        "shares": [
                            {
                                **publication,
                                "url": f"{client.ORIGIN}/user_history/{ACCOUNT_TOKEN}",
                                "account": "Dafore",
                            },
                            {
                                **publication,
                                "url": f"{client.ORIGIN}/deck/{HISTORY_DRAFT}/0",
                            },
                            {
                                **publication,
                                "url": f"{client.ORIGIN}/history/{LINKED_DRAFT}/0/0",
                            },
                        ],
                        "searched": ["Show notes"],
                    },
                    {
                        "slug": "guest",
                        "name": "Guest",
                        "shares": [
                            {
                                **publication,
                                "url": f"{client.ORIGIN}/history/{GUEST_DRAFT}/0/0",
                            }
                        ],
                        "searched": ["Show notes"],
                    },
                ],
            }
        )
    )
    requested: list[str] = []
    summary = {
        "on_play": False,
        "won": True,
        "win_type": "ResultType_WinLoss",
        "game_end_reason": "ResultReason_Concede",
        "game_number": 1,
        "history_s3_path": "private-key",
        "total_turns": 13,
        "mtga_account_id": "private-account",
    }

    def open_response(request: Request, *, timeout: int) -> BytesIO:
        url = urlsplit(request.full_url)
        assert url.hostname == "www.17lands.com"
        params = parse_qs(url.query)
        requested.append(url.path)
        match url.path:
            case path if path == f"/api/user_history/events/{ACCOUNT_TOKEN}":
                body = {
                    "events": [
                        {
                            "id": HISTORY_DRAFT,
                            "account": "Dafore",
                            "event_time": "2026-11-02 07:45",
                            "expansion": "Cube - Powered",
                            "format": "PremierDraft",
                        }
                    ],
                    "next_cursor": None,
                }
            case "/data/event_details":
                assert params["draft_id"][0] in (
                    HISTORY_DRAFT,
                    LINKED_DRAFT,
                    GUEST_DRAFT,
                )
                body = {
                    "details": {
                        "event_name": "ArenaPoweredCube",
                        "expansion": "Cube - Powered",
                        "format": "PremierDraft",
                        "first_event_server_time": 1793605533.0,
                        "match_results": [
                            {
                                "match_id": match,
                                "game_results": [summary]
                                * (2 if params["draft_id"] == [HISTORY_DRAFT] else 1),
                            }
                        ],
                    }
                }
            case "/data/history_info/":
                body = {
                    "history_path": "incomplete-key"
                    if params["game_index"] == ["1"]
                    else "history-key",
                    "deck_build": {
                        "groups": [
                            {"name": "Maindeck", "cards": deck["deckCards"]},
                            {"name": "Sideboard", "cards": deck["sideboardCards"]},
                        ]
                    },
                }
            case "/data/history":
                body = {
                    "seat_id": 2,
                    "opponent_seat_id": 1,
                    "events": incomplete_events
                    if params["history_path"] == ["incomplete-key"]
                    else events,
                }
            case path:
                pytest.fail(f"Unexpected request to {path}")
        return BytesIO(json.dumps(body).encode())

    bulk_url = "https://data.scryfall.io/default-cards/test.jsonl.gz"
    printing = "c56d598c-5258-429f-bcfe-cd7b3f6b2619"

    def open_cards(request: Request, *, timeout: int) -> BytesIO:
        requested.append(request.full_url)
        if request.full_url == card_metadata.SCRYFALL_BULK:
            assert "Manabot" in request.get_header("User-agent")
            return BytesIO(json.dumps({"jsonl_download_uri": bulk_url}).encode())
        if request.full_url == bulk_url:
            rows = [
                {
                    "arena_id": int(key),
                    "id": face.get("scryfall_id", printing),
                    "name": face["name"],
                    "type_line": face.get("type_line", ""),
                }
                for key, face in faces.items()
                if key not in {"2", "5", "83634"}
            ]
            rows.append(
                {"name": "Mox Emerald", "id": printing, "image_uris": {"normal": "art"}}
            )
            return BytesIO(gzip.compress("\n".join(map(json.dumps, rows)).encode()))
        assert request.full_url == card_metadata.LANDS_CARDS
        output = StringIO()
        csv.writer(output).writerows(
            [("id", "name", "types"), (83634, "Mox Emerald", "Artifact")]
        )
        return BytesIO(output.getvalue().encode())

    monkeypatch.setattr(client, "urlopen", open_response)
    monkeypatch.setattr(card_metadata, "urlopen", open_cards)
    monkeypatch.setattr(client, "sleep", lambda seconds: None)
    out = tmp_path / "out"
    args = [
        "gather",
        "--out",
        str(out),
        "--sources",
        str(catalog),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    assert main(args) == 0
    assert requested.count("/data/history_info/") == 4
    assert requested.count("/data/history") == 2
    index = json.loads((out / "index.json").read_bytes())
    assert list(index["players"]["dafore"]["incomplete_replays"]) == [
        f"{HISTORY_DRAFT}-0-1"
    ]
    assert "evaluation" not in index["players"]["dafore"]
    # Guest has a game share but no history, so it adds no cross-player pair.
    assert index["players"]["guest"]["measured_games"] == 1
    assert index["ranking_evaluation"] == {"pairs": 1, "wins": 0, "ties": 1}
    history, linked = (game for game in index["games"] if game["player"] == "dafore")
    assert history["rank"] == 1 and linked["rank"] == 2
    assert history["share"]["url"].endswith(f"/deck/{HISTORY_DRAFT}/0")
    assert linked["share"]["url"].endswith(f"/history/{LINKED_DRAFT}/0/0")
    assert linked["features"]["turns"] == 13
    assert linked["features"]["life_lead_changes"] == 4
    assert linked["features"]["winner_lowest_life"] == 9
    assert linked["features"]["off_turn_spells"] == 2
    assert linked["features"]["lands_by_own_turn_five"] == {"1": 5, "2": 4}
    assert "private-account" not in (out / "index.json").read_text()

    log = out / linked["log"]
    transcript = log.with_suffix("").with_suffix(".md")
    (game,) = read_arena_games(gzip.decompress(log.read_bytes()).decode())
    assert game.winner == 2 and game.players == ("Opponent", "Dafore")
    assert "Turn 13" in transcript.read_text()
    assert "- Opponent's battlefield gains Mox Emerald." in transcript.read_text()
    assert "**Result:** Dafore wins." in transcript.read_text()
    exported = json.loads((out / "cards.json").read_bytes())
    assert exported.keys() == faces.keys()
    assert exported["2"] == {"name": "Emblem"}
    assert exported["5"] == {"name": "Trigger holder"}
    assert exported["83634"] == {
        "name": "Mox Emerald",
        "type_line": "Artifact",
        "scryfall_id": printing,
    }

    requested.clear()
    assert main([*args, "--per-player", "1"]) == 0
    assert not requested
    assert not log.exists() and not transcript.exists()
    assert (out / history["log"]).is_file()


def test_feature_counts_and_cube_fast_mana_exemption() -> None:
    card = Card(100, 123, 1, "GameObjectType_Card", False, None, False, ())
    first = Position(
        turn=1,
        active=1,
        phase="Main1",
        step="",
        life={1: 20, 2: 20},
        hand_sizes={1: 3},
        hand=tuple(replace(card, instance=i) for i in (101, 102, 103)),
        stack=(),
        battlefield=(),
        graveyard=(),
        exile=(),
        command=(),
        nonland_mana=frozenset({1}),
    )
    on_stack = replace(first, stack=(card,))
    response = replace(card, instance=110, seat=2)
    responded = replace(on_stack, stack=(card, response))
    blocked = replace(
        first,
        phase="Combat",
        step="DeclareBlock",
        battlefield=(
            replace(card, instance=120, blocking=(125,)),
            replace(card, instance=121, blocking=(125,)),
        ),
    )
    frames = [first, on_stack, responded, responded, blocked, blocked]
    frames.extend(
        replace(first, turn=turn, nonland_mana=frozenset()) for turn in (3, 5, 7, 9)
    )
    features, flags = measure(frames, viewer=1, winner=2, cube=True)
    assert (
        features.stack_responses
        == features.off_turn_spells
        == features.multi_block_combats
        == 1
    )
    assert features.spells_per_turn == 0.222
    assert features.lands_by_own_turn_five == {1: 0}
    assert features.early_nonland_mana_seats == (1,)
    assert not flags
    assert measure(frames, viewer=1, winner=2, cube=False)[1] == ("mana_screw",)
