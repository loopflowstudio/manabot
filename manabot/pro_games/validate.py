"""Check corpus joins and the observed differences covered by narration."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from manabot.pro_games.cards import CardTable, read_cards
from manabot.pro_games.schema import (
    Catalog,
    GameSource,
    GameTranscript,
    Observation,
    Play,
)
from managym.arena_log import ArenaSeat
from managym.card_capture import Zone


def load_catalog(corpus: Path) -> Catalog:
    return Catalog.model_validate_json((corpus / "catalog.json").read_bytes())


def load_transcripts(corpus: Path, game_ids: list[str]) -> tuple[GameTranscript, ...]:
    folder = corpus / "transcripts"
    paths = (
        [folder / f"{game_id}.json" for game_id in game_ids]
        if game_ids
        else sorted(folder.rglob("*.json"))
    )
    transcripts: list[GameTranscript] = []
    for path in paths:
        transcript = GameTranscript.model_validate_json(path.read_bytes())
        if path.relative_to(folder).with_suffix("").as_posix() != transcript.game_id:
            raise ValueError(f"{path}: game id must match its nested path")
        transcripts.append(transcript)
    return tuple(transcripts)


def load_corpus(
    corpus: Path, game_ids: list[str]
) -> tuple[dict[str, GameSource], CardTable, tuple[GameTranscript, ...]]:
    catalog = load_catalog(corpus).games()
    cards = read_cards(corpus / "cards.json")
    for identity, card in cards.items():
        if not identity or card.arena_id != (identity if identity > 0 else None):
            raise ValueError(
                f"card {identity} has inconsistent Arena id {card.arena_id}"
            )
    if missing := set(game_ids) - catalog.keys():
        raise ValueError(f"uncataloged game ids: {', '.join(sorted(missing))}")
    transcripts = load_transcripts(corpus, game_ids)
    for transcript in transcripts:
        validate(transcript, catalog, cards)
    return catalog, cards, transcripts


def plays_by_state(plays: tuple[Play[int], ...]) -> dict[int, list[Play[int]]]:
    grouped: dict[int, list[Play[int]]] = defaultdict(list)
    for play in plays:
        grouped[play.after_state].append(play)
    return grouped


def changed_zones(
    before: Observation[int], after: Observation[int]
) -> set[tuple[ArenaSeat, Zone]]:
    old = {(zone.seat, zone.kind): zone for zone in before.zones}
    changed = set()
    for zone in after.zones:
        key = zone.seat, zone.kind
        if key not in old:
            continue
        prior = old[key]
        if (
            Counter(prior.cards) != Counter(zone.cards)
            or prior.count != zone.count
            and prior.count is not None
            and zone.count is not None
        ):
            changed.add(key)
    return changed


def validate(
    transcript: GameTranscript, catalog: dict[str, GameSource], cards: CardTable
) -> None:
    game_id = transcript.game_id
    source = catalog.get(game_id)
    if source is None or transcript.video not in source.game.sources:
        raise ValueError(f"{game_id}: transcript source is missing from catalog")
    if (transcript.result == "draw") != (transcript.winner_seat is None):
        raise ValueError(f"{game_id}: result and winner disagree")
    states = transcript.states
    if states[0].gap_before or states[0].active_seat != transcript.starting_seat:
        raise ValueError(f"{game_id}: invalid opening observation")
    grouped = plays_by_state(transcript.plays)
    references = {
        c.card for state in states for zone in state.zones for c in zone.cards
    }
    references.update(
        c.copy_of
        for state in states
        for zone in state.zones
        for c in zone.cards
        if c.copy_of is not None
    )
    for deck in transcript.decks:
        if deck is not None:
            references.update(entry.card for entry in (*deck.main, *deck.sideboard))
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
        references.update(play.targets)
        if play.card is not None:
            references.add(play.card)
    if absent := references - cards.keys():
        raise ValueError(f"{game_id}: missing card ids: {sorted(absent)}")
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
        plays = grouped.get(i, ())
        zones = changed_zones(before, state) - {
            (zone.seat, zone.kind) for play in plays for zone in play.zones
        }
        life = {
            seat
            for seat in before.life.keys() & state.life.keys()
            if before.life[seat] != state.life[seat]
        } - {seat for play in plays for seat in play.life}
        if zones or life:
            raise ValueError(
                f"{game_id}: unexplained differences at state {i}: zones {sorted(zones)}, life {sorted(life)}"
            )
        if state.turn != before.turn and not any(play.kind == "turn" for play in plays):
            raise ValueError(f"{game_id}: unmarked turn change at state {i}")
