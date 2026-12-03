"""Check corpus joins and the observed differences covered by narration."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from manabot.pro_games.cards import CardTable, read_cards, resolve_cards
from manabot.pro_games.decks import DeckLists, read_decks
from manabot.pro_games.schema import (
    Catalog,
    GameSource,
    GameTranscript,
    Observation,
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


def plays_by_state(plays: tuple[Play, ...]) -> dict[int, list[Play]]:
    grouped: dict[int, list[Play]] = defaultdict(list)
    for play in plays:
        grouped[play.after_state].append(play)
    return grouped


def unexplained_changes(
    before: Observation, after: Observation, plays: list[Play], card_ids: dict[str, int]
) -> tuple[set[int], set[int]]:
    named = {card_ids[card] for play in plays for card in play.targets}
    named.update(card_ids[play.card] for play in plays if play.card is not None)
    involved = {
        seat
        for play in plays
        for seat in (play.seat, play.target_seat)
        if seat is not None
    }
    changed_cards: set[int] = set()
    changed_seats = {
        seat
        for seat in before.life.keys() & after.life.keys()
        if before.life[seat] != after.life[seat]
    }
    old = {(zone.seat, zone.kind): zone for zone in before.zones}
    for zone in after.zones:
        # No delta can be established when either snapshot omits the zone.
        prior = old.get((zone.seat, zone.kind))
        if prior is None:
            continue
        # Compare visible characteristics using resolved printings. Tapping
        # alone does not require narration.
        previous, current = (
            Counter(
                (
                    card_ids[card.card],
                    card_ids[card.copy_of] if card.copy_of is not None else None,
                    card.controller,
                    card.face,
                    card.card_types,
                    card.power,
                    card.toughness,
                    card.attacking,
                )
                for card in observed.cards
            )
            for observed in (prior, zone)
        )
        changed_cards.update(
            card_id for card_id, *_ in (previous - current) | (current - previous)
        )
        if (
            prior.count is not None
            and zone.count is not None
            and prior.count != zone.count
        ):
            changed_seats.add(zone.seat)
    return changed_cards - named, changed_seats - involved


def validate(
    game_id: str,
    transcript: GameTranscript,
    catalog: dict[str, GameSource],
    cards: CardTable,
) -> None:
    source = catalog.get(game_id)
    if source is None or transcript.video not in source.game.sources:
        raise ValueError(f"{game_id}: transcript source is missing from catalog")
    source.match.players_in_seat_order(transcript.players)
    if (transcript.result == "draw") != (transcript.winner_seat is None):
        raise ValueError(f"{game_id}: result and winner disagree")
    states = transcript.states
    if states[0].gap_before or states[0].active_seat != transcript.starting_seat:
        raise ValueError(f"{game_id}: invalid opening observation")
    grouped = plays_by_state(transcript.plays)
    try:
        card_ids = resolve_cards(transcript.card_references(), cards)
    except ValueError as error:
        raise ValueError(f"{game_id}: {error}") from error
    prior_play = -1
    for play in transcript.plays:
        i = play.after_state
        if i >= len(states) or states[i].gap_before:
            raise ValueError(
                f"{game_id}: play references an absent state or a gap: {i}"
            )
        lower = states[i - 1].at_s if i else transcript.video.start_s
        if not lower <= play.at_s <= states[i].at_s or play.at_s < prior_play:
            raise ValueError(
                f"{game_id}: play is outside its observation interval: {i}"
            )
        prior_play = play.at_s
    if (
        not max(states[0].at_s, prior_play)
        <= transcript.ending.at_s
        <= transcript.video.end_s
    ):
        raise ValueError(f"{game_id}: ending is outside the game interval")
    for i, state in enumerate(states):
        if not transcript.video.start_s <= state.at_s <= transcript.video.end_s:
            raise ValueError(f"{game_id}: state {i} is outside its VOD range")
        if i == 0:
            continue
        before = states[i - 1]
        if state.at_s <= before.at_s or state.turn < before.turn:
            raise ValueError(f"{game_id}: observations out of order at state {i}")
        if state.gap_before:
            continue
        plays = grouped.get(i, [])
        missing_cards, missing_seats = unexplained_changes(
            before, state, plays, card_ids
        )
        if missing_cards or missing_seats:
            names = ", ".join(sorted(cards[card].name for card in missing_cards))
            raise ValueError(
                f"{game_id}: unexplained differences at state {i}: cards [{names}], seats {sorted(missing_seats)}"
            )
