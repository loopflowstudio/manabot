from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from manabot.pro_games.cards import CardTable, deck_names, resolve_cards
from manabot.pro_games.compile import arena_game, play_by_play
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import (
    Card,
    GameTranscript,
    Observation,
    ObservedCard,
    ObservedZone,
)
from manabot.pro_games.validate import load_catalog, load_corpus, validate
from managym.arena_log import format_line, write_log

CORPUS = Path(__file__).parents[2] / "content/pro_games"
PILOT = "pt-phyrexia-2023/qf/duke-steuer/g5"


def test_match_recording_can_be_cataloged_before_its_games() -> None:
    catalog = load_catalog(CORPUS)
    event = next(row for row in catalog.events if row.slug == "worlds-2018")
    final = next(match for match in event.matches if match.round == "final")
    assert final.videos == ("QV1Kix9dNqE",)
    assert not final.games
    assert not any(
        game_id.startswith("worlds-2018/final/") for game_id in catalog.games()
    )
    with pytest.raises(ValueError, match="must link a recording"):
        type(final).model_validate({**final.model_dump(), "videos": ()})


def test_list_references_and_mtgtop8_exports_use_the_same_catalog_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fetch(url: str, cache: Path) -> bytes:
        assert url == "https://www.mtgtop8.com/mtgo?d=507835"
        assert cache == tmp_path
        return b"1 Mountain\n\nSideboard\n1 Swamp\n"

    monkeypatch.setattr("manabot.pro_games.cards.http", fetch)
    games, cards, (game,) = load_corpus(CORPUS, [PILOT])
    source = games[PILOT]
    duke, steuer = source.match.players
    assert duke.decklist
    assert deck_names(duke.decklist, tmp_path) == ({"Mountain": 1}, {"Swamp": 1})
    reference = "https://mtg-jp.com/coverage/mtgwc16/decklist/0017449/"
    assert deck_names(reference, tmp_path) is None
    match = source.match.model_copy(
        update={"players": (duke.model_copy(update={"decklist": reference}), steuer)}
    )
    readable = play_by_play(
        game.model_copy(update={"decks": (None, game.decks[1])}),
        source.model_copy(update={"match": match}),
        cards,
    )
    assert f"[Decklist source]({reference})" in readable
    with pytest.raises(ValueError, match="numeric deck id"):
        deck_names("https://www.mtgtop8.com/event?e=41446", tmp_path)


def test_known_non_arena_printing_keeps_its_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def card(name: str, cache: Path) -> Card:
        return Card(name=name, scryfall_id=name, scryfall_uri="https://scryfall.com/")

    monkeypatch.setattr("manabot.pro_games.cards.scryfall_card", card)
    cards: CardTable = {}
    assert resolve_cards(("A", "B"), cards, tmp_path) == {"A": -1, "B": -2}
    assert resolve_cards(("B", "C"), cards, tmp_path) == {"B": -2, "C": -3}


def test_zone_moves_keep_only_unambiguous_ids() -> None:
    card = ObservedCard[int](card=-1)
    hand = ObservedZone[int](seat=1, kind="Hand", cards=(card, card), count=2)
    field = ObservedZone[int](seat=1, kind="Battlefield", cards=(card,), count=1)
    opening = Observation[int](at_s=5, turn=1, active_seat=1, zones=(hand,))
    played = Observation[int](
        at_s=7,
        turn=1,
        active_seat=1,
        zones=(
            hand.model_copy(update={"cards": (card,), "count": 1}),
            field,
        ),
    )
    cut = played.model_copy(
        update={"at_s": 11, "gap_before": "Camera switched tables."}
    )
    first, second, third = match_objects((opening, played, cut))
    assert first.zones == ((1, 2),)
    assert second.zones == ((1,), (3,)) and second.ambiguous == ((1, -1),)
    assert third.zones == ((4,), (5,))


def test_unexplained_position_change_requires_a_play_or_gap() -> None:
    games, cards, (game,) = load_corpus(CORPUS, [PILOT])
    unexplained = game.model_copy(update={"plays": ()})
    with pytest.raises(
        ValueError, match="unexplained differences|unmarked turn change"
    ):
        validate(unexplained, games, cards)
    states = (
        game.states[0],
        *(
            state.model_copy(update={"gap_before": "Camera cut."})
            for state in game.states[1:]
        ),
    )
    validate(unexplained.model_copy(update={"states": states}), games, cards)
    assert GameTranscript.model_validate_json(game.model_dump_json()) == game


def test_unity_formatter_accepts_recorded_envelopes() -> None:
    line = format_line(
        {"StartingTeamId": 2},
        label="LogBusinessEvents",
        timestamp=datetime(2023, 2, 19, 10, tzinfo=timezone(timedelta(hours=-5))),
    )
    assert (
        line
        == '[UnityCrossThreadLogger]2023-02-19 15:00:00 LogBusinessEvents {"StartingTeamId":2}'
    )


def test_committed_transcripts_compile_for_pinned_parser(tmp_path: Path) -> None:
    games, cards, transcripts = load_corpus(CORPUS, [])
    assert transcripts
    harness = CORPUS.parents[1] / "tests/eval/arena_log_harness.py"
    for transcript in transcripts:
        game = arena_game(transcript, games[transcript.game_id], cards)
        log = write_log(game)
        path = tmp_path / "game.log"
        path.write_text(log)
        assert all(
            obj.grp_id in cards for state in game.states for obj in state.objects
        )
        assert all(
            sum(len(zone.object_ids) for zone in state.zones) == len(state.objects)
            for state in game.states
        )
        assert '"systemSeatIds":[1,2]' in log
        parsed = json.loads(
            subprocess.run(
                [sys.executable, str(harness), str(path)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout
        )
        assert parsed["errors"] == []
        (result,) = parsed["results"]
        assert result["match_id"] == game.match_id
        assert result["on_play"] == (game.starting_seat == 1)
        assert result["won"] == (game.winner_seat == 1)
        assert result["turns"] == game.states[-1].turn
        assert result["maindeck_card_ids"] == list(game.players[0].deck_cards)


def test_pilot_gre_projects_the_final_combat_and_visible_hands() -> None:
    games, cards, (transcript,) = load_corpus(CORPUS, [PILOT])
    game = arena_game(transcript, games[PILOT], cards)
    opening = [zone for zone in game.states[0].zones if zone.kind == "Hand"]
    assert [
        (zone.owner_seat, zone.object_count, len(zone.object_ids)) for zone in opening
    ] == [
        (1, 7, 7),
        (2, 5, 5),
    ]
    final = game.states[-1]
    names = {cards[obj.grp_id].name: obj for obj in final.objects}
    wurm = names["Worldspine Wurm"]
    shark = names["Shark"]
    stage = names["Thespian's Stage"]
    assert (wurm.attacking, wurm.power, wurm.toughness) == (True, 30, 30)
    assert shark.grp_id < 0 and shark.is_token and shark.attacking
    assert (
        stage.overlay_grp_id is not None
        and cards[stage.overlay_grp_id].name == "Lotus Field"
    )
    assert final.life == {1: 20, 2: 19}
    assert [(len(p.deck_cards), len(p.sideboard_cards)) for p in game.players] == [
        (60, 15)
    ] * 2
