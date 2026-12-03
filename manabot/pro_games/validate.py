"""Check catalog joins and reconcile the timeline against its looks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from manabot.pro_games.cards import CardTable, read_cards, resolve_cards
from manabot.pro_games.decks import DeckLists, read_decks
from manabot.pro_games.positions import TimelineError, positions
from manabot.pro_games.schema import (
    Catalog,
    GameSource,
    GameTranscript,
    Look,
    Play,
    Turn,
)


@dataclass(frozen=True)
class Corpus:
    games: dict[str, GameSource]
    cards: CardTable
    decks: DeckLists
    transcripts: dict[str, GameTranscript]


def load_catalog(corpus: Path) -> Catalog:
    return Catalog.model_validate_json((corpus / "catalog.json").read_bytes())


def load_transcripts(
    corpus: Path, game_ids: list[str], *, replacing: str | None = None
) -> dict[str, GameTranscript]:
    folder = corpus / "transcripts"
    paths = (
        [folder / f"{game_id}.json" for game_id in game_ids]
        if game_ids
        else sorted(folder.rglob("*.json"))
    )
    transcripts: dict[str, GameTranscript] = {}
    for path in paths:
        game_id = path.relative_to(folder).with_suffix("").as_posix()
        if game_id == replacing:
            continue
        transcripts[game_id] = GameTranscript.model_validate_json(path.read_bytes())
    return transcripts


def load_corpus(corpus: Path, game_ids: list[str]) -> Corpus:
    catalog = load_catalog(corpus).games()
    cards = read_cards(corpus / "cards.json")
    decks = read_decks(corpus / "decks.json", cards)
    if missing := set(game_ids) - catalog.keys():
        raise ValueError(f"uncataloged game ids: {', '.join(sorted(missing))}")
    transcripts = load_transcripts(corpus, game_ids)
    for game_id, transcript in transcripts.items():
        validate(game_id, transcript, catalog, cards)
    return Corpus(catalog, cards, decks, transcripts)


def validate(
    game_id: str,
    transcript: GameTranscript,
    catalog: dict[str, GameSource],
    cards: CardTable,
) -> None:
    try:
        source = catalog[game_id]
        video = source.video_source(transcript.video)
        source.match.players_in_seat_order(transcript.players)
        if (transcript.result == "draw") != (transcript.winner_seat is None):
            raise ValueError("result and winner disagree")

        looks = transcript.looks
        if not looks or looks[0].gap_before:
            raise ValueError("invalid opening look")
        previous: Look | None = None
        turn: Turn | None = None
        last_second = video.start_s
        last_play = looks[0].at_s
        plays_since_look = False
        for entry in transcript.timeline:
            if not last_second <= entry.at_s <= video.end_s:
                raise ValueError(
                    f"{entry.entry} at {entry.at_s}s is out of order or outside its VOD range"
                )
            last_second = entry.at_s
            if isinstance(entry, Turn):
                if turn is not None and entry.turn <= turn.turn:
                    raise ValueError(f"game turns must increase at {entry.at_s}s")
                if entry.turn == 1 and entry.active_seat != transcript.starting_seat:
                    raise ValueError("turn 1 belongs to the starting seat")
                turn = entry
                continue
            if isinstance(entry, Play):
                if previous is None and (
                    entry.moves or entry.cards or entry.life_change
                ):
                    raise ValueError(
                        f"play at {entry.at_s}s changes the position before the opening look"
                    )
                last_play = max(last_play, entry.at_s)
                plays_since_look = True
                continue
            if turn is None:
                raise ValueError("opening look requires a turn entry")
            if previous is not None and entry.at_s <= previous.at_s:
                raise ValueError(f"looks out of order at {entry.at_s}s")
            if entry.gap_before and plays_since_look:
                raise ValueError(f"camera gap at {entry.at_s}s contains plays")
            previous = entry
            plays_since_look = False
        if not last_play <= transcript.ending.at_s <= video.end_s:
            raise ValueError("ending is outside the narrated game interval")
        card_ids = resolve_cards(transcript.card_references(), cards)
        for _ in positions(transcript, card_ids):
            pass
    except (ValueError, KeyError) as error:
        raise ValueError(f"{game_id}: {error}") from error


@dataclass(frozen=True)
class PlayErasure:
    play: Play
    rejected_by: Look | Play | None


def play_erasures(
    transcript: GameTranscript, cards: CardTable
) -> tuple[PlayErasure, ...]:
    """Find the first rejection for each erased play in a validated transcript."""
    card_ids = resolve_cards(transcript.card_references(), cards)
    erasures = []
    for index, entry in enumerate(transcript.timeline):
        if not isinstance(entry, Play) or not (entry.moves or entry.life_change):
            continue
        erased = entry.model_copy(update={"moves": (), "cards": (), "life_change": {}})
        timeline = (
            *transcript.timeline[:index],
            erased,
            *transcript.timeline[index + 1 :],
        )
        rejected_by = None
        try:
            for _ in positions(
                transcript.model_copy(update={"timeline": timeline}), card_ids
            ):
                pass
        except TimelineError as error:
            if not isinstance(error.entry, (Look, Play)):
                raise
            rejected_by = error.entry
        erasures.append(PlayErasure(entry, rejected_by))
    return tuple(erasures)
