"""Project observed positions into the shared GRE state representation."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from itertools import dropwhile
from pathlib import Path

from manabot.infra.files import atomic_output
from manabot.pro_games.cards import resolve_cards
from manabot.pro_games.decks import deck_for
from manabot.pro_games.identity import match_objects
from manabot.pro_games.positions import positions
from manabot.pro_games.schema import DeckEntry
from manabot.pro_games.validate import Corpus
from managym.arena_log import (
    ARENA_RESULT_REASONS,
    ArenaGame,
    ArenaObject,
    ArenaPlayer,
    ArenaSeat,
    ArenaState,
    ArenaZone,
    write_log,
)

SEATS: tuple[ArenaSeat, ArenaSeat] = (1, 2)


def expand(entries: tuple[DeckEntry, ...]) -> tuple[int, ...]:
    return tuple(entry.card for entry in entries for _ in range(entry.count))


def arena_game(game_id: str, corpus: Corpus) -> ArenaGame:
    transcript = corpus.transcripts[game_id]
    source = corpus.games[game_id]
    card_ids = resolve_cards(transcript.card_references(), corpus.cards)
    anchors = datetime.combine(source.match.date, time.min, timezone.utc)
    players = []
    for seat, player in zip(
        SEATS, source.match.players_in_seat_order(transcript.players), strict=True
    ):
        deck = deck_for(player, corpus.decks)
        players.append(
            ArenaPlayer(
                seat,
                player.name,
                expand(deck.main) if deck else (),
                expand(deck.sideboard) if deck else (),
            )
        )
    states: list[ArenaState] = []
    # Prelude narration has no board. Watch opens on the first observed position.
    opening = transcript.looks[0]
    frames = tuple(
        dropwhile(
            lambda frame: frame.entry is not opening, positions(transcript, card_ids)
        )
    )
    for frame, identity in zip(frames, match_objects(frames, card_ids), strict=True):
        assert frame.turn is not None
        zones = []
        for zone, ids in zip(frame.zones, identity, strict=True):
            seat, kind = zone.address
            objects = []
            for instance, card in zip(ids, zone.cards, strict=True):
                grp_id = card_ids[card.card]
                overlay = card_ids[card.copy_of] if card.copy_of is not None else None
                printing = corpus.cards[overlay if overlay is not None else grp_id]
                face = printing.faces[-1 if card.face == "back" else 0]
                objects.append(
                    ArenaObject(
                        instance,
                        grp_id,
                        seat,
                        controller_seat=card.controller,
                        tapped=card.tapped,
                        overlay_grp_id=overlay,
                        card_types=card.card_types or face.card_types,
                        is_token=face.is_token,
                        power=card.power if kind == "Battlefield" else printing.power,
                        toughness=card.toughness
                        if kind == "Battlefield"
                        else printing.toughness,
                        attacking=card.attacking,
                    )
                )
            zones.append(ArenaZone(kind, seat, tuple(objects), zone.count))
        states.append(
            ArenaState(
                turn=frame.turn.turn,
                zones=tuple(zones),
                active_seat=frame.turn.active_seat,
                phase=frame.phase,
                step=frame.step,
                life={seat: frame.life[seat] for seat in SEATS if seat in frame.life},
                timestamp=anchors + timedelta(seconds=frame.entry.at_s),
            )
        )
    return ArenaGame(
        game_id,
        (players[0], players[1]),
        SEATS,
        transcript.starting_seat,
        transcript.winner_seat,
        transcript.result,
        tuple(states),
        reason=ARENA_RESULT_REASONS[transcript.ending.how],
        game_number=source.game.number,
    )


def compile_game(game_id: str, corpus: Corpus, out: Path) -> None:
    with atomic_output(out / f"{game_id}.arena.log") as output:
        output.write(write_log(arena_game(game_id, corpus)).encode())
