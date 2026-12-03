from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from manabot.pro_games.__main__ import main
from manabot.pro_games.cards import CardTable, read_cards, resolve_cards
from manabot.pro_games.compile import arena_game
from manabot.pro_games.decks import deck_names
from manabot.pro_games.identity import match_objects
from manabot.pro_games.positions import ObservedCard, positions
from manabot.pro_games.readable import play_by_play, render_index
from manabot.pro_games.schema import (
    Card,
    CardMove,
    CardState,
    Ending,
    GameTranscript,
    Look,
    Play,
    Turn,
    ZoneAddress,
    ZoneLook,
)
from manabot.pro_games.validate import (
    PlayErasure,
    load_catalog,
    load_corpus,
    play_erasures,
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
    opening_interval = readable.split("## Turn 1 · Jim Davis\n")[1]
    assert (
        "Davis starts with a tapped Stormcarved Coast"
        in opening_interval.split("\n## ", 1)[0]
    )


def test_rebalanced_printing_requires_provenance(tmp_path: Path) -> None:
    path = tmp_path / "cards.json"
    table = json.loads((CORPUS / "cards.json").read_bytes())
    path.write_text(json.dumps(table))
    resolved = resolve_cards(("afr/115", "afr/237", "afr/255"), read_cards(path))
    assert resolved == {"afr/115": 81189, "afr/237": 81195, "afr/255": 81196}
    assert table["81195"]["arena_source"]["rebalances"] == 77342
    del table["81195"]["arena_source"]
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="81195 has no printing provenance"):
        read_cards(path)


def test_zone_moves_keep_only_unambiguous_ids() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    card = "Treasure"
    hand = ZoneLook(seat=1, kind="Hand", cards=(card, "ttrk/26"), count=2)
    field = ZoneLook(seat=1, kind="Battlefield", cards=(card,), count=1)
    turn = Turn(entry="turn", at_s=5, turn=1, active_seat=1)
    opening = Look(entry="look", at_s=5, zones=(hand,))
    moved = Play(
        entry="play",
        at_s=6,
        kind="resolve",
        text="Moves a Treasure.",
        evidence="frame",
        moves=(
            CardMove(card="ttrk/26", from_zone=(1, "Hand"), to_zone=(1, "Battlefield")),
        ),
    )
    played = Look(entry="look", at_s=7, zones=(field,))
    reset_hand = hand.model_copy(update={"cards": (card,), "count": 1})
    cut = played.model_copy(
        update={
            "at_s": 11,
            "zones": (reset_hand, field),
            "gap_before": "Camera switched tables.",
        }
    )
    game = corpus.transcripts[PILOT].model_copy(
        update={"timeline": (turn, opening, moved, played, cut)}
    )
    ids = {"Treasure": -1, "ttrk/26": -1}
    assert match_objects(positions(game, ids), ids) == (
        (),
        ((1, 2),),
        ((1,), (3,)),
        ((1,), (3,)),
        ((4,), (5,)),
    )


def test_move_selects_a_copy_when_recorded_states_differ() -> None:
    game = load_corpus(CORPUS, [PILOT]).transcripts[PILOT]
    field: ZoneAddress = (1, "Battlefield")
    graveyard: ZoneAddress = (1, "Graveyard")
    opening = Look(
        entry="look",
        at_s=5,
        zones=(
            ZoneLook(
                seat=1, kind="Battlefield", cards=("Treasure", "Island", "ttrk/26")
            ),
        ),
        cards=(CardState(card="Treasure", zone=field, nth=1, tapped=True, power=3),),
    )
    ids = {"Treasure": -1, "ttrk/26": -1, "Island": 2}

    def transcript(nth: int | None) -> GameTranscript:
        play = Play(
            entry="play",
            at_s=6,
            kind="resolve",
            text="Sacrifices the second Treasure.",
            evidence="frame",
            moves=(
                CardMove(card="ttrk/26", from_zone=field, to_zone=graveyard, nth=nth),
            ),
        )
        return game.model_copy(update={"timeline": (opening, play)})

    with pytest.raises(ValueError, match="play at 6s: .*requires nth to select a copy"):
        tuple(positions(transcript(None), ids))
    with pytest.raises(ValueError, match="play at 6s: copy 3 of ttrk/26 absent"):
        tuple(positions(transcript(3), ids))

    _, after = positions(transcript(2), ids)
    remaining, arrived = after.zones
    assert remaining.cards == (
        ObservedCard(card="Treasure", tapped=True, power=3),
        ObservedCard(card="Island"),
    )
    assert arrived.cards == (ObservedCard(card="ttrk/26"),)


def test_turn_entries_increase_and_start_with_the_player_on_the_play() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    first, second, *_ = (e for e in game.timeline if isinstance(e, Turn))
    for old, replacement, message in (
        (
            first,
            first.model_copy(update={"active_seat": second.active_seat}),
            "turn 1 belongs to the starting seat",
        ),
        (
            second,
            second.model_copy(update={"turn": first.turn}),
            "game turns must increase",
        ),
    ):
        timeline = tuple(replacement if e is old else e for e in game.timeline)
        with pytest.raises(ValueError, match=message):
            validate(
                PILOT,
                game.model_copy(update={"timeline": timeline}),
                corpus.games,
                corpus.cards,
            )
    assert (
        GameTranscript.model_validate_json(game.model_dump_json(exclude_unset=True))
        == game
    )


def test_card_state_addresses_a_visible_copy_and_looks_override_plays() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    address: ZoneAddress = (1, "Battlefield")
    turn = Turn(entry="turn", at_s=5, turn=1, active_seat=1)
    opening = Look(
        entry="look",
        at_s=5,
        zones=(ZoneLook(seat=1, kind="Battlefield", cards=("Treasure",)),),
        cards=(CardState(card="Treasure", zone=address, tapped=True),),
    )
    played = Play(
        entry="play",
        at_s=6,
        kind="resolve",
        evidence="frame",
        text="Another Treasure.",
        moves=(CardMove(card="Treasure", to_zone=address),),
        cards=(CardState(card="ttrk/26", zone=address, nth=2, tapped=True, power=3),),
    )
    look = Look(
        entry="look",
        at_s=7,
        zones=(
            ZoneLook(
                seat=1, kind="Battlefield", cards=("Island", "ttrk/26", "ttrk/26")
            ),
        ),
        cards=(CardState(card="Treasure", zone=address, nth=2, tapped=None),),
    )
    cut = look.model_copy(update={"at_s": 10, "cards": (), "gap_before": "Camera cut."})
    game = game.model_copy(update={"timeline": (turn, opening, played, look, cut)})
    ids = {"Treasure": -1, "ttrk/26": -1, "Island": 2}
    for transcript in (
        game,
        GameTranscript.model_validate_json(game.model_dump_json(exclude_unset=True)),
    ):
        _, _, play_frame, look_frame, cut_frame = positions(transcript, ids)
        assert [card.tapped for card in play_frame.zones[0].cards] == [True, True]
        assert look_frame.zones[0].cards == (
            ObservedCard(card="Island"),
            ObservedCard(card="Treasure", tapped=True),
            ObservedCard(card="Treasure", power=3),
        )
        assert cut_frame.zones[0].cards == tuple(
            ObservedCard(card=reference)
            for reference in ("Island", "ttrk/26", "ttrk/26")
        )

    for nth, error in ((None, "requires nth"), (3, "copy 3 of ttrk/26 absent")):
        wrong = played.model_copy(
            update={
                "cards": (
                    CardState(card="ttrk/26", zone=address, nth=nth, tapped=True),
                )
            }
        )
        with pytest.raises(ValueError, match=f"play at 6s: .*{error}"):
            tuple(
                positions(
                    game.model_copy(update={"timeline": (turn, opening, wrong)}), ids
                )
            )

    identical = opening.model_copy(update={"cards": ()})
    unnumbered = played.model_copy(
        update={"cards": (CardState(card="ttrk/26", zone=address, tapped=True),)}
    )
    _, _, frame = positions(
        game.model_copy(update={"timeline": (turn, identical, unnumbered)}), ids
    )
    assert frame.zones[0].cards == (
        ObservedCard(card="Treasure", tapped=True),
        ObservedCard(card="Treasure"),
    )


def test_turn_forgets_active_taps_and_every_attack() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    turn = Turn(entry="turn", at_s=5, turn=1, active_seat=1)
    attacker = ObservedCard(card="Shark", tapped=True, attacking=True, power=1)
    waiting = ObservedCard(card="Thespian's Stage", tapped=True, attacking=True)
    borrowed = ObservedCard(card="Island", tapped=False, controller=2)
    opening = Look(
        entry="look",
        at_s=5,
        zones=(
            ZoneLook(seat=1, kind="Battlefield", cards=(attacker.card, borrowed.card)),
            ZoneLook(seat=2, kind="Battlefield", cards=(waiting.card,)),
        ),
        cards=(
            CardState(
                zone=(1, "Battlefield"), **attacker.model_dump(exclude_unset=True)
            ),
            CardState(
                zone=(1, "Battlefield"), **borrowed.model_dump(exclude_unset=True)
            ),
            CardState(
                zone=(2, "Battlefield"), **waiting.model_dump(exclude_unset=True)
            ),
        ),
    )
    next_turn = Turn(entry="turn", at_s=6, turn=2, active_seat=2)
    game = game.model_copy(update={"timeline": (turn, opening, next_turn)})
    _, before, after = positions(
        game, {"Shark": -1, "Thespian's Stage": 1, "Island": 2}
    )
    assert before.zones[0].cards == (attacker, borrowed)
    assert after.zones[0].cards == (
        attacker.model_copy(update={"attacking": False}),
        borrowed.model_copy(update={"tapped": None}),
    )
    assert after.zones[1].cards == (
        waiting.model_copy(update={"tapped": None, "attacking": False}),
    )


def test_unnamed_draw_only_changes_the_hand_count() -> None:
    game_id = "worlds-2026/sf/drake-schutz/g4"
    corpus = load_corpus(CORPUS, [game_id])
    transcript = corpus.transcripts[game_id]
    draw = next(play for play in transcript.plays if play.at_s == 2385)
    assert draw.moves == (CardMove(from_zone=(2, "Library"), to_zone=(2, "Hand")),)
    revised = tuple(entry for entry in transcript.timeline if entry is not draw)
    with pytest.raises(
        ValueError, match=r"look at 2436s: \(2, 'Hand'\) count is 4, expected 3"
    ):
        validate(
            game_id,
            transcript.model_copy(update={"timeline": revised}),
            corpus.games,
            corpus.cards,
        )
    look = next(look for look in transcript.looks if look.at_s == 2436)
    assert PlayErasure(draw, look) in play_erasures(transcript, corpus.cards)


def test_play_erasure_reports_the_first_rejection() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    start = game.looks[0].at_s
    turn = Turn(entry="turn", at_s=start, turn=1, active_seat=game.starting_seat)
    opening = Look(
        entry="look",
        at_s=start,
        life={1: 20},
        zones=(ZoneLook(seat=1, kind="Hand", count=0),),
    )
    draw = Play(
        entry="play",
        at_s=start + 1,
        kind="draw",
        text="Draws Island.",
        evidence="frame",
        moves=(CardMove(card="Island", from_zone=(1, "Library"), to_zone=(1, "Hand")),),
    )
    land = Play(
        entry="play",
        at_s=start + 2,
        kind="land",
        text="Plays Island.",
        evidence="frame",
        moves=(
            CardMove(card="Island", from_zone=(1, "Hand"), to_zone=(1, "Battlefield")),
        ),
    )
    damage = Play(
        entry="play",
        at_s=start + 3,
        kind="damage",
        text="Loses one life.",
        evidence="frame",
        life_change={1: -1},
    )
    look = Look(
        entry="look",
        at_s=start + 4,
        life={1: 19},
        zones=(ZoneLook(seat=1, kind="Hand", count=0, cards=()),),
    )
    transcript = game.model_copy(
        update={"timeline": (turn, opening, draw, land, damage, look)}
    )
    validate(PILOT, transcript, corpus.games, corpus.cards)
    assert play_erasures(transcript, corpus.cards) == (
        PlayErasure(draw, land),
        PlayErasure(land, look),
        PlayErasure(damage, look),
    )


def test_terminal_play_is_compiled_at_its_timestamp_and_reported_if_unchecked() -> None:
    corpus = load_corpus(CORPUS, [PILOT])
    game = corpus.transcripts[PILOT]
    damage = Play(
        entry="play",
        at_s=game.ending.at_s + 1,
        kind="damage",
        text="Shark hits for one.",
        evidence="frame",
        life_change={2: -1},
    )
    ended_on_play = game.model_copy(
        update={
            "timeline": (*game.timeline, damage),
            "ending": game.ending.model_copy(update={"at_s": damage.at_s}),
        }
    )
    validate(PILOT, ended_on_play, corpus.games, corpus.cards)
    before = arena_game(PILOT, corpus).states
    after = arena_game(
        PILOT, replace(corpus, transcripts={PILOT: ended_on_play})
    ).states
    assert len(after) == len(before) + 1
    assert after[:-1] == before
    assert before[-1].timestamp is not None
    assert after[-1].timestamp == before[-1].timestamp + timedelta(seconds=1)
    assert after[-1].life == {1: 20, 2: 18}
    assert PlayErasure(damage, None) in play_erasures(ended_on_play, corpus.cards)
    with pytest.raises(ValueError, match="concession.*lethal_damage"):
        Ending.model_validate({**game.ending.model_dump(), "how": "unknown"})


def test_catalog_range_is_the_source_for_validation_and_reporting(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    game_id = "pt-final-fantasy-2025/final/robb-yukuhiro/g1"
    corpus = load_corpus(CORPUS, [game_id])
    game = corpus.transcripts[game_id]
    source = corpus.games[game_id]
    (video,) = source.game.sources
    shortened = source.game.model_copy(
        update={"sources": (video.model_copy(update={"end_s": 442}),)}
    )
    with pytest.raises(ValueError, match="ending is outside"):
        validate(
            game_id,
            game,
            {game_id: source.model_copy(update={"game": shortened})},
            corpus.cards,
        )
    monkeypatch.setattr(sys, "argv", ["pro_games", "report", "--corpus", str(CORPUS)])
    main()
    report = capsys.readouterr().out
    assert "catalog 179–616s · first look 183s · ending 443s" in report
    assert report.count("Moves or life:") == 9
    assert (
        "14 seen by a look · 7 needed by a later play · 7 unconfirmed (of 28 plays)"
        " · card state only (never checked): 1 plays" in report
    )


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
                "video": source.video,
                "players": ["steuer", "duke"],
                "starting_seat": 1,
                "result": "win_loss",
                "winner_seat": 1,
                "ending": {
                    "at_s": 5048,
                    "how": "concession",
                    "text": "Duke concedes.",
                    "evidence": "caption",
                },
                "timeline": [
                    {"entry": "turn", "at_s": 5042, "turn": 1, "active_seat": 1},
                    {
                        "entry": "look",
                        "at_s": 5042,
                        "zones": [
                            {
                                "seat": 1,
                                "kind": "Hand",
                                "cards": ["Make Disappear"],
                                "count": 7,
                            }
                        ],
                    },
                    {"entry": "turn", "at_s": 5048, "turn": 2, "active_seat": 1},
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
    edited = file.read_text().replace("Duke concedes.", "Duke extends his hand.")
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
    hand = game.looks[0].zones[0]
    assert hand.cards == ("Make Disappear",)
    assert hand.count == 7
    assert game.winner_seat == 1
    assert len(corpus.decks) == 2
    assert "Duke extends his hand." in readable.read_text()
    assert "Turn 2 · Nathan Steuer" in readable.read_text()
    assert index.read_text() == render_index(corpus.games, corpus.transcripts)


def test_admit_rejects_the_wrong_draw_at_the_next_hand_look(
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
    replacement = tmp_path / "wrong-draw.json"
    transcript = json.loads(path.read_bytes())
    draw = next(
        entry
        for entry in transcript["timeline"]
        if entry["at_s"] == 5060 and entry["entry"] == "play"
    )
    draw["moves"][0]["card"] = "Steam Vents"
    draw["text"] = "Steuer draws Steam Vents."
    replacement.write_text(json.dumps(transcript))
    monkeypatch.setattr(
        sys,
        "argv",
        ["pro_games", "admit", PILOT, str(replacement), "--corpus", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="1"):
        main()
    assert "look at 5064s: (2, 'Hand') showed" in capsys.readouterr().err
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
    play = next(
        entry for entry in reversed(transcript["timeline"]) if entry["entry"] == "play"
    )
    play.setdefault("moves", []).extend(
        (
            {"card": "ttrk/24", "to_zone": [1, "Battlefield"]},
            {"card": "ttrk/24", "from_zone": [1, "Battlefield"]},
        )
    )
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

    # The alternate token enters and leaves between two looks.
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
        opening = transcript.timeline.index(transcript.looks[0])
        assert len(game.states) == len(transcript.timeline) - opening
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
        assert result["game_end_reason"] == (
            "ResultReason_Concede"
            if transcript.ending.how == "concession"
            else "ResultReason_Game"
        )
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
    first_land = game.states[1]
    (pool,) = (
        obj
        for zone in first_land.zones
        if zone.kind == "Battlefield"
        for obj in zone.objects
        if cards[obj.grp_id].name == "Breeding Pool"
    )
    assert pool.tapped is True
    next_steuer_turn = next(state for state in game.states if state.turn == 3)
    (pool,) = (
        obj
        for zone in next_steuer_turn.zones
        if zone.kind == "Battlefield"
        for obj in zone.objects
        if cards[obj.grp_id].name == "Breeding Pool"
    )
    assert pool.tapped is None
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
    (gap,) = (state for state in transcript.looks if state.gap_before)
    cut = next(
        frame
        for frame in positions(
            transcript, resolve_cards(transcript.card_references(), corpus.cards)
        )
        if frame.entry is gap
    )
    assert cut.turn and (cut.turn.turn, cut.turn.active_seat) == (8, 2)
    (discard,) = (
        play
        for play in transcript.timeline
        if isinstance(play, Play) and play.kind == "discard"
    )
    assert discard.moves[0].card == "Hazoret the Fervent"
    assert transcript.looks[-1].at_s == 216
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

    transcript = corpus.transcripts[game_id]
    opening = transcript.timeline.index(transcript.looks[0])
    sizes = []
    drake_field = {}
    for entry, state in zip(transcript.timeline[opening:], game.states, strict=True):
        if entry.at_s in {2589, 2616, 2619, 2638, 2891}:
            drake_field[entry.at_s] = next(
                zone.objects
                for zone in state.zones
                if zone.owner_seat == 2 and zone.kind == "Battlefield"
            )
        if not isinstance(entry, Play) or "amasses Goblins" not in entry.text:
            continue
        (army,) = (
            obj
            for zone in state.zones
            if zone.kind == "Battlefield"
            for obj in zone.objects
            if corpus.cards[obj.grp_id].name == "Goblin Army"
        )
        sizes.append((army.power, army.toughness))
    assert sizes == [(size, size) for size in range(1, 14)]
    assert sum(obj.attacking for obj in drake_field[2589]) == 3
    assert sum(obj.attacking for obj in drake_field[2616]) == 3
    assert not any(obj.attacking for obj in drake_field[2619])
    assert sorted(
        corpus.cards[obj.grp_id].name for obj in drake_field[2638] if obj.tapped
    ) == ["Llanowar Elves", "Llanowar Elves", "Mightform Harmonizer"]
    assert [
        corpus.cards[obj.grp_id].name for obj in drake_field[2891] if obj.tapped
    ] == ["Mightform Harmonizer"]
    readable = play_by_play(
        transcript, corpus.games[game_id], corpus.cards, corpus.decks
    )
    attack = readable.split("Drake attacks with the Harmonizer and both Elves.", 1)[1]
    assert (
        "Mightform Harmonizer (James Drake’s battlefield) · tapped, attacking"
        in attack.split("\n- ", 1)[0]
    )
    amass, draw = (play for play in transcript.plays if play.at_s == 2852)
    assert not amass.moves
    assert draw.moves == (CardMove(from_zone=(1, "Library"), to_zone=(1, "Hand")),)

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
