"""Report corpus coverage and the later observations or plays that check each move."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from manabot.pro_games.cards import CardTable, read_cards, resolve_cards
from manabot.pro_games.positions import Position, TimelineError, positions
from manabot.pro_games.schema import (
    ROSTER,
    CatalogMatch,
    GameTranscript,
    Look,
    Play,
    TimelineEntry,
)
from manabot.pro_games.validate import load_catalog, load_transcripts, validate


@dataclass(frozen=True)
class PlayErasure:
    play: Play
    rejected_by: Look | Play | None


def first_rejection(
    later: tuple[TimelineEntry, ...], before: Position | None, card_ids: dict[str, int]
) -> Look | Play | None:
    try:
        for _ in positions(later, card_ids, after=before):
            pass
    except TimelineError as error:
        if isinstance(error.entry, (Look, Play)):
            return error.entry
        raise
    return None


def play_erasures(
    transcript: GameTranscript, cards: CardTable
) -> tuple[PlayErasure, ...]:
    """Find the first rejection for each erased play in a validated transcript."""
    card_ids = resolve_cards(transcript.card_references(), cards)
    timeline = transcript.timeline
    erasures = []
    before = None
    for index, frame in enumerate(positions(timeline, card_ids)):
        entry = frame.entry
        if isinstance(entry, Play) and (entry.moves or entry.life_change):
            # Skipping the entire play also erases its card updates.
            rejected_by = first_rejection(timeline[index + 1 :], before, card_ids)
            erasures.append(PlayErasure(entry, rejected_by))
        before = frame
    return tuple(erasures)


def report_erasures(transcript: GameTranscript, cards: CardTable) -> None:
    erasures = play_erasures(transcript, cards)
    seen = sum(isinstance(trial.rejected_by, Look) for trial in erasures)
    needed = sum(isinstance(trial.rejected_by, Play) for trial in erasures)
    unconfirmed = [trial.play for trial in erasures if trial.rejected_by is None]
    state_only = sum(
        bool(play.cards) and not (play.moves or play.life_change)
        for play in transcript.plays
    )
    print(
        f"    Moves or life: {seen} seen by a look · {needed} needed by a later play"
        f" · {len(unconfirmed)} unconfirmed (of {len(erasures)} plays)"
        f" · card state only (never checked): {state_only} plays"
    )
    for play in unconfirmed:
        print(f"      {play.at_s}s · {play.text}")


def appearances(matches: Iterable[CatalogMatch]) -> Counter[str]:
    return Counter(
        slug for match in matches for slug in {p.slug for p in match.players}
    )


def report(corpus: Path) -> None:
    catalog = load_catalog(corpus)
    games = catalog.games()
    transcripts = load_transcripts(corpus)
    matches = [match for event in catalog.events for match in event.matches]
    chatter = sum(len(match.chatter) for match in matches)
    pending = sum(not match.games for match in matches)
    cataloged = appearances(matches)
    transcribed = appearances(games[game_id].match for game_id in transcripts)
    selected_by_player = Counter(
        player.slug
        for row in catalog.selected
        for player in games[row.game_id].match.players
    )
    print(
        f"Cataloged: {len(catalog.events)} events, {len(matches)} matches, {len(games)} games ({chatter} chatter items)"
    )
    print(f"Awaiting game timestamps: {pending} matches")
    print(
        f"Selected: {len(catalog.selected)} | Transcribed: {len(transcripts)} distinct games"
    )
    for slug, name in ROSTER.items():
        print(
            f"  {name}: {transcribed[slug]} transcribed, {selected_by_player[slug]} selected, "
            f"{cataloged[slug]} cataloged matches"
        )
    gaps = sum(
        state.gap_before is not None
        for game in transcripts.values()
        for state in game.looks
    )
    print(
        f"Timeline: {sum(len(game.looks) for game in transcripts.values())} looks, {sum(len(game.plays) for game in transcripts.values())} plays, {gaps} gaps"
    )
    cards = read_cards(corpus / "cards.json") if transcripts else {}
    for game_id, transcript in transcripts.items():
        validate(game_id, transcript, games, cards)
        source = games[game_id].video_source(transcript.video)
        print(
            f"  {game_id} · {source.video} · "
            f"catalog {source.start_s}–{source.end_s}s · "
            f"first look {transcript.looks[0].at_s}s · ending {transcript.ending.at_s}s"
        )
        report_erasures(transcript, cards)
