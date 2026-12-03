"""Resolve a reviewed game and write its transcript and readable views."""

from __future__ import annotations

from pathlib import Path

from manabot.infra.files import atomic_output, exclusive_file_lock
from manabot.pro_games.cards import (
    CARD_TABLE,
    CardTable,
    deck_from_names,
    deck_names,
    read_cards,
    resolve_cards,
)
from manabot.pro_games.readable import play_by_play, render_index
from manabot.pro_games.schema import GameSource, GameTrack, GameTranscript
from manabot.pro_games.validate import load_transcripts, validate


def transcript_from_track(
    game_id: str,
    source: GameSource,
    track: GameTrack[str],
    cards: CardTable,
    cache: Path,
) -> GameTranscript:
    """Resolve the reviewed track, extending its card table in place."""
    players = source.match.players_in_seat_order(track.players)
    decks = tuple(
        deck_names(p.decklist, cache) if p.decklist else None for p in players
    )
    names = {
        c.card for state in track.states for zone in state.zones for c in zone.cards
    }
    names.update(
        c.copy_of
        for state in track.states
        for zone in state.zones
        for c in zone.cards
        if c.copy_of is not None
    )
    for deck in decks:
        if deck:
            names.update(deck[0])
            names.update(deck[1])
    for play in track.plays:
        if play.card:
            names.add(play.card)
        names.update(play.targets)
    ids = resolve_cards(names, cards, cache)
    states = []
    for state in track.states:
        zones = []
        for zone in state.zones:
            zone_cards = [
                {
                    **card.model_dump(),
                    "card": ids[card.card],
                    "copy_of": ids[card.copy_of] if card.copy_of else None,
                }
                for card in zone.cards
            ]
            zones.append({**zone.model_dump(exclude={"cards"}), "cards": zone_cards})
        states.append({**state.model_dump(exclude={"zones"}), "zones": zones})
    plays = [
        {
            **play.model_dump(),
            "card": ids[play.card] if play.card else None,
            "targets": [ids[target] for target in play.targets],
        }
        for play in track.plays
    ]
    return GameTranscript.model_validate(
        {
            "game_id": game_id,
            "video": source.game.sources[0],
            "decks": tuple(
                deck_from_names(deck, ids) if deck else None for deck in decks
            ),
            **track.model_dump(exclude={"states", "plays"}),
            "states": states,
            "plays": plays,
        }
    )


def admit(
    game_id: str,
    track: GameTrack[str],
    catalog: dict[str, GameSource],
    corpus: Path,
    cache: Path,
) -> GameTranscript:
    card_path = corpus / "cards.json"
    source = catalog[game_id]
    with exclusive_file_lock(corpus / ".pro-games-admit.lock"):
        cards = read_cards(card_path) if card_path.exists() else {}
        transcript = transcript_from_track(game_id, source, track, cards, cache)
        validate(transcript, catalog, cards)
        transcripts = (*load_transcripts(corpus, [], replacing=game_id), transcript)
        readable = play_by_play(transcript, source, cards)
        index = render_index(catalog, transcripts)
        serialized = transcript.model_dump_json(
            indent=2, exclude_none=True, exclude_defaults=True
        )
        # Extend the card table before publishing a transcript that refers to it.
        files = (
            (
                card_path,
                CARD_TABLE.dump_json(cards, indent=2, exclude_none=True) + b"\n",
            ),
            (corpus / "transcripts" / f"{game_id}.json", (serialized + "\n").encode()),
            (corpus / "readable" / f"{game_id}.md", readable.encode()),
            (corpus / "INDEX.md", index.encode()),
        )
        for path, content in files:
            with atomic_output(path) as output:
                output.write(content)
    return transcript
