from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from manabot.pro_games.__main__ import main
from manabot.pro_games.cards import CardTable, deck_names, resolve_cards
from manabot.pro_games.compile import arena_game
from manabot.pro_games.identity import match_objects
from manabot.pro_games.readable import play_by_play, render_index
from manabot.pro_games.schema import (
    Card,
    GameTranscript,
    Observation,
    ObservedCard,
    ObservedZone,
    Play,
)
from manabot.pro_games.validate import (
    load_catalog,
    load_corpus,
    unexplained_changes,
    validate,
)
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
    def card(name: str, cache: Path) -> tuple[int | None, Card]:
        return None, Card(
            name=name, scryfall_id=name, scryfall_uri="https://scryfall.com/"
        )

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


def test_narration_must_name_the_changed_card_and_affected_seat() -> None:
    games, cards, (game,) = load_corpus(CORPUS, [PILOT])
    land = next(play for play in game.plays if play.kind == "land")
    damage = next(play for play in game.plays if play.kind == "damage")
    for original, replacement, message in (
        (land, land.model_copy(update={"card": damage.card}), "Breeding Pool"),
        (damage, damage.model_copy(update={"target_seat": None}), r"seats \[2\]"),
    ):
        plays = tuple(replacement if play is original else play for play in game.plays)
        with pytest.raises(ValueError, match=message):
            validate(game.model_copy(update={"plays": plays}), games, cards)


def test_hidden_draws_and_tap_only_changes() -> None:
    card = ObservedCard[int](card=70504, tapped=True)
    field = ObservedZone[int](seat=1, kind="Battlefield", cards=(card,))
    hand = ObservedZone[int](seat=1, kind="Hand", count=2)
    before = Observation[int](at_s=5, turn=1, active_seat=1, zones=(field, hand))
    untapped = field.model_copy(
        update={"cards": (card.model_copy(update={"tapped": False}),)}
    )
    untap = before.model_copy(update={"at_s": 6, "zones": (untapped, hand)})
    assert unexplained_changes(before, untap, []) == (set(), set())
    after = untap.model_copy(
        update={"at_s": 7, "zones": (untapped, hand.model_copy(update={"count": 3}))}
    )
    assert unexplained_changes(untap, after, []) == (set(), {1})
    draw = Play[int](
        after_state=2, at_s=7, kind="draw", seat=1, text="Draws.", evidence="frame"
    )
    assert unexplained_changes(untap, after, [draw]) == (set(), set())


def test_transcript_seat_order_survives_catalog_reordering() -> None:
    games, cards, (game,) = load_corpus(CORPUS, [PILOT])
    source = games[PILOT]
    first, second = source.match.players
    reordered = source.model_copy(
        update={"match": source.match.model_copy(update={"players": (second, first)})}
    )
    validate(game, {PILOT: reordered}, cards)
    assert arena_game(game, reordered, cards) == arena_game(game, source, cards)
    assert play_by_play(game, source, cards) == play_by_play(game, reordered, cards)
    with pytest.raises(ValueError, match="seat players"):
        validate(
            game.model_copy(update={"players": (first.slug, first.slug)}), games, cards
        )


def test_look_uses_cached_sources_without_writing_the_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    catalog_bytes = (CORPUS / "catalog.json").read_bytes()
    (corpus / "catalog.json").write_bytes(catalog_bytes)
    cache = tmp_path / "cache"
    source = load_catalog(corpus).games()[PILOT].game.sources[0]
    start = source.start_s
    frames = cache / "frames" / source.video
    frames.mkdir(parents=True)
    for second in (start, start + 2, start + 3):
        (frames / f"{second}.jpg").write_bytes(b"cached frame")
    captions = cache / "captions"
    captions.mkdir()
    (captions / f"{source.video}.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tStartMs": (start + offset) * 1000,
                        "segs": [{"utf8": str(offset)}],
                    }
                    for offset in range(5)
                ]
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pro_games",
            "look",
            PILOT,
            "--corpus",
            str(corpus),
            "--cache",
            str(cache),
            "--from",
            str(start),
            "--to",
            str(start + 3),
            "--every",
            "2",
        ],
    )
    main()
    caption_path, *image_paths = capsys.readouterr().out.splitlines()
    assert [Path(path).stem for path in image_paths] == [
        str(start),
        str(start + 2),
        str(start + 3),
    ]
    assert json.loads(Path(caption_path).read_bytes()) == [
        [start + offset, str(offset)] for offset in range(4)
    ]
    assert list(corpus.iterdir()) == [corpus / "catalog.json"]
    assert (corpus / "catalog.json").read_bytes() == catalog_bytes


def test_admit_writes_reviewed_track_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "catalog.json").write_bytes((CORPUS / "catalog.json").read_bytes())
    (tmp_path / "cards.json").write_bytes((CORPUS / "cards.json").read_bytes())

    def no_deck(url: str, cache: Path) -> None:
        return None

    monkeypatch.setattr("manabot.pro_games.admit.deck_names", no_deck)
    track = tmp_path / "track.json"
    track.write_text(
        json.dumps(
            {
                "players": ["steuer", "duke"],
                "starting_seat": 1,
                "result": "draw",
                "states": [
                    {
                        "at_s": 5042,
                        "turn": 1,
                        "active_seat": 1,
                        "zones": [
                            {
                                "seat": 1,
                                "kind": "Hand",
                                "cards": [{"card": "Make Disappear"}],
                                "count": 7,
                            }
                        ],
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pro_games",
            "admit",
            PILOT,
            str(track),
            "--corpus",
            str(tmp_path),
        ],
    )
    main()
    games, cards, (game,) = load_corpus(tmp_path, [])
    assert game.players == ("steuer", "duke")
    assert game.states[0].zones[0].count == 7
    assert game.winner_seat is None
    assert (tmp_path / "readable" / f"{PILOT}.md").read_text() == play_by_play(
        game, games[PILOT], cards
    )
    assert (tmp_path / "INDEX.md").read_text() == render_index(games, (game,))


def test_committed_markdown_matches_transcripts() -> None:
    games, cards, transcripts = load_corpus(CORPUS, [])
    for game in transcripts:
        assert (CORPUS / "readable" / f"{game.game_id}.md").read_text() == play_by_play(
            game, games[game.game_id], cards
        )
    assert (CORPUS / "INDEX.md").read_text() == render_index(games, transcripts)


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
            obj.grp_id in cards
            for state in game.states
            for zone in state.zones
            for obj in zone.objects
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
        zone_ids = {}
        for event in result["history"]["events"]:
            state = event["gameStateMessage"]
            objects = {obj["instanceId"]: obj for obj in state["gameObjects"]}
            for zone in state["zones"]:
                zone_id = zone["zoneId"]
                key = (zone["ownerSeatId"], zone["type"])
                assert zone_ids.setdefault(key, zone_id) == zone_id
                for instance in zone["objectInstanceIds"]:
                    assert objects.pop(instance)["zoneId"] == zone_id
            assert not objects


def test_pilot_gre_projects_the_final_combat_and_visible_hands() -> None:
    games, cards, (transcript,) = load_corpus(CORPUS, [PILOT])
    game = arena_game(transcript, games[PILOT], cards)
    opening = [zone for zone in game.states[0].zones if zone.kind == "Hand"]
    assert [
        (zone.owner_seat, zone.object_count, len(zone.objects)) for zone in opening
    ] == [
        (1, 7, 7),
        (2, 5, 5),
    ]
    final = game.states[-1]
    names = {
        cards[obj.grp_id].name: obj for zone in final.zones for obj in zone.objects
    }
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


def test_classic_tabletop_preserves_hidden_hand_and_camera_cut() -> None:
    game_id = "worlds-2017/final/dominguez-jensen/g2"
    games, cards, (transcript,) = load_corpus(CORPUS, [game_id])
    game = arena_game(transcript, games[game_id], cards)
    jensen_hand = next(
        zone
        for zone in game.states[0].zones
        if zone.kind == "Hand" and zone.owner_seat == 2
    )
    assert jensen_hand.object_count == 7 and not jensen_hand.objects
    (gap,) = (state for state in transcript.states if state.gap_before)
    assert (gap.turn, gap.active_seat) == (8, 2)
    (discard,) = (play for play in transcript.plays if play.kind == "discard")
    assert (
        discard.card is not None and cards[discard.card].name == "Hazoret the Fervent"
    )
    assert game.states[-1].life == {1: 20, 2: 1}


def test_tabletop_finish_uses_jaces_illusion_printing() -> None:
    game_id = "worlds-2026/qf/huschenbeth-sajgalik/g1"
    games, cards, (transcript,) = load_corpus(CORPUS, [game_id])
    game = arena_game(transcript, games[game_id], cards)
    final_illusions = [
        obj
        for zone in game.states[-1].zones
        for obj in zone.objects
        if cards[obj.grp_id].name == "Illusion"
    ]
    assert len(final_illusions) == 2
    for obj in final_illusions:
        assert obj.is_token and obj.card_types == ("Creature",)
        assert (obj.attacking, obj.power, obj.toughness) == (True, 12, 12)
        assert cards[obj.grp_id].power == cards[obj.grp_id].toughness == 1
