from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from manabot.pro_games.__main__ import main
from manabot.pro_games.cards import CardTable, resolve_cards
from manabot.pro_games.compile import arena_game
from manabot.pro_games.decks import deck_names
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

    monkeypatch.setattr("manabot.pro_games.decks.http", fetch)
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    source = corpus.games[PILOT]
    duke, steuer = source.match.players
    assert duke.decklist
    assert deck_names(duke.decklist, tmp_path) == ({"Mountain": 1}, {"Swamp": 1})
    reference = "https://mtg-jp.com/coverage/mtgwc16/decklist/0017449/"
    assert deck_names(reference, tmp_path) is None
    match = source.match.model_copy(
        update={"players": (duke.model_copy(update={"decklist": reference}), steuer)}
    )
    readable = play_by_play(
        game,
        source.model_copy(update={"match": match}),
        corpus.cards,
        corpus.decks,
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


def test_neon_dynasty_keeps_the_rebalanced_opening_cards() -> None:
    game_id = "neon-dynasty-2022/upper-qf/jim-davis-kassis/g1"
    corpus = load_corpus(CORPUS, [game_id])
    opening = arena_game(game_id, corpus).states[0]
    kassis_hand = next(
        zone for zone in opening.zones if zone.owner_seat == 2 and zone.kind == "Hand"
    )
    ids = {card.grp_id for card in kassis_hand.objects}
    assert {81189, 81195} <= ids
    assert ids.isdisjoint({77220, 77342})
    assert corpus.cards[81189].cost == "{1}{B}"
    assert corpus.cards[81195].power == 2
    assert corpus.cards[81195].scryfall_id is None

    readable = play_by_play(
        corpus.transcripts[game_id], corpus.games[game_id], corpus.cards, corpus.decks
    )
    opening_interval = readable.split("## To turn 1 · Eli Kassis active\n")[1]
    assert "Davis starts with a tapped Stormcarved Coast" in opening_interval.split(
        "\n## ", 1
    )[0]


def test_zone_moves_keep_only_unambiguous_ids() -> None:
    card = ObservedCard(card="Treasure")
    named_print = ObservedCard(card="ttrk/26")
    hand = ObservedZone(seat=1, kind="Hand", cards=(card, card), count=2)
    field = ObservedZone(seat=1, kind="Battlefield", cards=(named_print,), count=1)
    opening = Observation(at_s=5, turn=1, active_seat=1, zones=(hand,))
    played = Observation(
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
    first, second, third = match_objects(
        (opening, played, cut), {"Treasure": -1, "ttrk/26": -1}
    )
    assert first.zones == ((1, 2),)
    assert second.zones == ((1,), (3,)) and second.ambiguous == ((1, -1),)
    assert third.zones == ((4,), (5,))


def test_unexplained_position_change_requires_a_play_or_gap() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    unexplained = game.model_copy(update={"plays": ()})
    with pytest.raises(ValueError, match="unexplained differences"):
        validate(PILOT, unexplained, corpus.games, corpus.cards)
    states = (
        game.states[0],
        *(
            state.model_copy(update={"gap_before": "Camera cut."})
            for state in game.states[1:]
        ),
    )
    validate(
        PILOT,
        unexplained.model_copy(update={"states": states}),
        corpus.games,
        corpus.cards,
    )
    assert GameTranscript.model_validate_json(game.model_dump_json()) == game


def test_narration_must_name_the_changed_card_and_affected_seat() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    land = next(play for play in game.plays if play.kind == "land")
    damage = next(play for play in game.plays if play.kind == "damage")
    for original, replacement, message in (
        (land, land.model_copy(update={"card": damage.card}), "Breeding Pool"),
        (damage, damage.model_copy(update={"target_seat": None}), r"seats \[2\]"),
    ):
        plays = tuple(replacement if play is original else play for play in game.plays)
        with pytest.raises(ValueError, match=message):
            validate(
                PILOT,
                game.model_copy(update={"plays": plays}),
                corpus.games,
                corpus.cards,
            )


def test_hidden_draws_and_tap_only_changes() -> None:
    card = ObservedCard(card="Island", tapped=True)
    card_ids = {"Island": 70504}
    field = ObservedZone(seat=1, kind="Battlefield", cards=(card,))
    hand = ObservedZone(seat=1, kind="Hand", count=2)
    before = Observation(at_s=5, turn=1, active_seat=1, zones=(field, hand))
    untapped = field.model_copy(
        update={"cards": (card.model_copy(update={"tapped": False}),)}
    )
    untap = before.model_copy(update={"at_s": 6, "zones": (untapped, hand)})
    assert unexplained_changes(before, untap, [], card_ids) == (set(), set())
    after = untap.model_copy(
        update={"at_s": 7, "zones": (untapped, hand.model_copy(update={"count": 3}))}
    )
    assert unexplained_changes(untap, after, [], card_ids) == (set(), {1})
    draw = Play(
        after_state=2, at_s=7, kind="draw", seat=1, text="Draws.", evidence="frame"
    )
    assert unexplained_changes(untap, after, [draw], card_ids) == (set(), set())


def test_transcript_seat_order_survives_catalog_reordering() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    source = corpus.games[PILOT]
    first, second = source.match.players
    reordered = source.model_copy(
        update={"match": source.match.model_copy(update={"players": (second, first)})}
    )
    validate(PILOT, game, {PILOT: reordered}, corpus.cards)
    assert arena_game(PILOT, replace(corpus, games={PILOT: reordered})) == arena_game(
        PILOT, corpus
    )
    assert play_by_play(game, source, corpus.cards, corpus.decks) == play_by_play(
        game, reordered, corpus.cards, corpus.decks
    )
    with pytest.raises(ValueError, match="seat players"):
        validate(
            PILOT,
            game.model_copy(update={"players": (first.slug, first.slug)}),
            corpus.games,
            corpus.cards,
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


def test_admit_refreshes_a_transcript_edited_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "catalog.json").write_bytes((CORPUS / "catalog.json").read_bytes())
    (tmp_path / "cards.json").write_bytes((CORPUS / "cards.json").read_bytes())

    fetched = []

    def deck_export(url: str, cache: Path) -> bytes:
        fetched.append(url)
        return b"1 Make Disappear\n"

    monkeypatch.setattr("manabot.pro_games.decks.http", deck_export)
    file = tmp_path / "reviewed.json"
    source = load_catalog(tmp_path).games()[PILOT].game.sources[0]
    file.write_text(
        json.dumps(
            {
                "video": source.model_dump(),
                "players": ["steuer", "duke"],
                "starting_seat": 1,
                "result": "draw",
                "ending": {
                    "at_s": 5048,
                    "how": "draw_agreement",
                    "text": "The players agree to draw.",
                    "evidence": "caption",
                },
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
                    },
                    {"at_s": 5048, "turn": 2, "active_seat": 1},
                ],
            },
            indent=4,
        )
    )
    command = ["pro_games", "admit", PILOT, "--corpus", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*command, str(file)])
    main()
    assert len(fetched) == 2
    transcript_path = tmp_path / "transcripts" / f"{PILOT}.json"
    assert transcript_path.read_bytes() == file.read_bytes()
    edited = file.read_text().replace(
        "The players agree to draw.", "Both confirm the draw."
    )
    transcript_path.write_text(edited)
    readable = tmp_path / "readable" / f"{PILOT}.md"
    index = tmp_path / "INDEX.md"
    index.unlink()

    monkeypatch.setattr(sys, "argv", command)
    main()

    assert transcript_path.read_text() == edited
    assert len(fetched) == 2
    corpus = load_corpus(tmp_path, [])
    game = corpus.transcripts[PILOT]
    assert game.players == ("steuer", "duke")
    assert game.states[0].zones[0].cards[0].card == "Make Disappear"
    assert game.states[0].zones[0].count == 7
    assert game.winner_seat is None
    assert len(corpus.decks) == 2
    assert "Both confirm the draw." in readable.read_text()
    assert "Turn 2 · Nathan Steuer" in readable.read_text()
    assert index.read_text() == render_index(corpus.games, corpus.transcripts)


def test_admit_rejects_unexplained_changes_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = CORPUS / "transcripts" / f"{PILOT}.json"
    for source in (
        path,
        CORPUS / "cards.json",
        CORPUS / "catalog.json",
        CORPUS / "decks.json",
        CORPUS / "INDEX.md",
        CORPUS / "readable" / f"{PILOT}.md",
    ):
        destination = tmp_path / source.relative_to(CORPUS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    original = {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
    replacement = tmp_path / "unexplained.json"
    transcript = json.loads(path.read_bytes())
    transcript["plays"] = []
    replacement.write_text(json.dumps(transcript))
    monkeypatch.setattr(
        sys,
        "argv",
        ["pro_games", "admit", PILOT, str(replacement), "--corpus", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="1"):
        main()
    assert "unexplained differences" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in original} == original


def test_ambiguous_token_needs_a_printing_during_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("catalog.json", "cards.json", "decks.json"):
        (tmp_path / name).write_bytes((CORPUS / name).read_bytes())
    game_id = "worlds-2026/qf/huschenbeth-sajgalik/g1"
    file = tmp_path / "reviewed.json"
    reviewed = (CORPUS / "transcripts" / f"{game_id}.json").read_text()
    transcript = json.loads(reviewed.replace('"tfra/4"', '"Illusion"', 1))
    transcript["plays"][-1].setdefault("targets", []).append("ttrk/24")
    reviewed = json.dumps(transcript)
    file.write_text(reviewed)

    def fetch(url: str, cache: Path, *, interval: float) -> bytes:
        assert url == "https://api.scryfall.com/cards/ttrk/24"
        return json.dumps(
            {
                "name": "Illusion",
                "id": "d760eee8-e49a-4662-8bfc-fcf8ed2ad2d8",
                "scryfall_uri": "https://scryfall.com/card/ttrk/24/illusion",
                "type_line": "Token Artifact Creature — Illusion",
                "power": "3",
                "toughness": "3",
            }
        ).encode()

    monkeypatch.setattr("manabot.pro_games.cards.http", fetch)
    monkeypatch.setattr(
        sys,
        "argv",
        ["pro_games", "admit", game_id, str(file), "--corpus", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="1"):
        main()
    assert (
        "ambiguous card reference 'Illusion'; use one of tfra/4, ttrk/24"
        in capsys.readouterr().err
    )
    assert (tmp_path / "cards.json").read_bytes() == (
        CORPUS / "cards.json"
    ).read_bytes()
    assert not (tmp_path / "transcripts").exists()

    # Mention the alternate token as part of narration, without changing a visible object.
    file.write_text(reviewed.replace('"Illusion"', '"tfra/4"', 1))
    main()
    corpus = load_corpus(tmp_path, [])
    printings = resolve_cards(("tfra/4", "ttrk/24"), corpus.cards)
    assert printings["tfra/4"] != printings["ttrk/24"]
    assert corpus.cards[printings["tfra/4"]].power == 1
    assert corpus.cards[printings["ttrk/24"]].power == 3


def test_committed_markdown_matches_transcripts() -> None:
    corpus = load_corpus(CORPUS, [])
    for game_id, game in corpus.transcripts.items():
        assert (CORPUS / "readable" / f"{game_id}.md").read_text() == play_by_play(
            game, corpus.games[game_id], corpus.cards, corpus.decks
        )
    assert (CORPUS / "INDEX.md").read_text() == render_index(
        corpus.games, corpus.transcripts
    )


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
    corpus = load_corpus(CORPUS, [])
    assert corpus.transcripts
    harness = CORPUS.parents[1] / "tests/eval/arena_log_harness.py"
    for game_id, transcript in corpus.transcripts.items():
        game = arena_game(game_id, corpus)
        log = write_log(game)
        path = tmp_path / "game.log"
        path.write_text(log)
        assert all(
            obj.grp_id in corpus.cards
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
        assert result["game_end_reason"] == transcript.ending.how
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
    corpus = load_corpus(CORPUS, [PILOT])
    game = arena_game(PILOT, corpus)
    cards = corpus.cards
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
    corpus = load_corpus(CORPUS, [game_id])
    transcript = corpus.transcripts[game_id]
    game = arena_game(game_id, corpus)
    jensen_hand = next(
        zone
        for zone in game.states[0].zones
        if zone.kind == "Hand" and zone.owner_seat == 2
    )
    assert jensen_hand.object_count == 7 and not jensen_hand.objects
    (gap,) = (state for state in transcript.states if state.gap_before)
    assert (gap.turn, gap.active_seat) == (8, 2)
    (discard,) = (play for play in transcript.plays if play.kind == "discard")
    assert discard.card == "Hazoret the Fervent"
    assert transcript.states[-1].at_s == 216
    assert transcript.ending.at_s == 218
    assert game.states[-1].life == {1: 20, 2: 1}


def test_tabletop_finish_uses_jaces_illusion_printing() -> None:
    game_id = "worlds-2026/qf/huschenbeth-sajgalik/g1"
    corpus = load_corpus(CORPUS, [game_id])
    game = arena_game(game_id, corpus)
    cards = corpus.cards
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


def test_spotlight_broadcast_projects_counted_hands_and_final_combat() -> None:
    game_id = "worlds-2026/sf/drake-schutz/g4"
    corpus = load_corpus(CORPUS, [game_id])
    game = arena_game(game_id, corpus)
    opening_hands = {
        zone.owner_seat: zone for zone in game.states[0].zones if zone.kind == "Hand"
    }
    assert opening_hands[1].object_count == 7
    assert not opening_hands[1].objects
    assert opening_hands[2].object_count == 6
    (harmonizer,) = opening_hands[2].objects
    assert corpus.cards[harmonizer.grp_id].name == "Mightform Harmonizer"

    final = game.states[-1]
    attacking = {
        corpus.cards[obj.grp_id].name: obj
        for zone in final.zones
        for obj in zone.objects
        if obj.attacking
    }
    assert set(attacking) == {"Bothersome Noisemaker", "Goblin Army"}
    army = attacking["Goblin Army"]
    assert (army.is_token, army.power, army.toughness) == (True, 13, 13)
    assert final.life == {1: 8, 2: 16}
