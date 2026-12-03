"""Check catalog joins and reconcile the timeline against its looks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from manabot.pro_games.cards import CardTable, read_cards, resolve_cards
from manabot.pro_games.decks import DeckLists, read_decks
from manabot.pro_games.positions import positions
from manabot.pro_games.schema import (
    Catalog,
    GameSource,
    GameTranscript,
    Look,
    Play,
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
        if (
            not looks
            or looks[0].gap_before
            or (looks[0].turn == 1 and looks[0].active_seat != transcript.starting_seat)
        ):
            raise ValueError("invalid opening look")
        previous: Look | None = None
        last_second = video.start_s
        last_play = looks[0].at_s
        pending = False
        for entry in transcript.timeline:
            if not last_second <= entry.at_s <= video.end_s:
                raise ValueError(
                    f"{entry.entry} at {entry.at_s}s is out of order or outside its VOD range"
                )
            last_second = entry.at_s
            if isinstance(entry, Play):
                if previous is None and (entry.moves or entry.life_change):
                    raise ValueError(
                        f"play at {entry.at_s}s changes the position before the opening look"
                    )
                last_play = max(last_play, entry.at_s)
                pending = True
                continue
            if previous is not None:
                if entry.at_s <= previous.at_s or entry.turn < previous.turn:
                    raise ValueError(f"looks out of order at {entry.at_s}s")
                if (
                    entry.turn == previous.turn
                    and entry.active_seat != previous.active_seat
                ):
                    raise ValueError(
                        f"active seat changed within turn {entry.turn} at {entry.at_s}s"
                    )
            if entry.gap_before and pending:
                raise ValueError(f"camera gap at {entry.at_s}s contains plays")
            previous = entry
            pending = False
        if pending:
            raise ValueError("plays follow the final look")
        if not last_play <= transcript.ending.at_s <= video.end_s:
            raise ValueError("ending is outside the narrated game interval")
        card_ids = resolve_cards(transcript.card_references(), cards)
        for _ in positions(transcript, card_ids):
            pass
    except (ValueError, KeyError) as error:
        raise ValueError(f"{game_id}: {error}") from error
