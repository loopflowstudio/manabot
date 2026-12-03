"""Project observed positions into the shared GRE state representation."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path

from manabot.infra.files import atomic_output
from manabot.pro_games.cards import CardTable
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import DeckEntry, GameSource, GameTranscript
from managym.arena_log import (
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


def arena_game(
    transcript: GameTranscript, source: GameSource, cards: CardTable
) -> ArenaGame:
    anchors = datetime.combine(source.match.date, time.min, timezone.utc)
    players = tuple(
        ArenaPlayer(
            seat,
            player.name,
            expand(deck.main) if deck else (),
            expand(deck.sideboard) if deck else (),
        )
        for seat, player, deck in zip(
            SEATS,
            source.match.players_in_seat_order(transcript.players),
            transcript.decks,
            strict=True,
        )
    )
    states: list[ArenaState] = []
    for frame, identity in zip(
        transcript.states, match_objects(transcript.states), strict=True
    ):
        zones = []
        for zone, ids in zip(frame.zones, identity.zones, strict=True):
            objects = []
            for instance, card in zip(ids, zone.cards, strict=True):
                printing = cards[card.copy_of or card.card]
                face = printing.faces[-1 if card.face == "back" else 0]
                objects.append(
                    ArenaObject(
                        instance,
                        card.card,
                        zone.seat,
                        controller_seat=card.controller,
                        tapped=card.tapped,
                        overlay_grp_id=card.copy_of,
                        card_types=card.card_types or face.card_types,
                        is_token=face.is_token,
                        power=card.power
                        if zone.kind == "Battlefield"
                        else printing.power,
                        toughness=card.toughness
                        if zone.kind == "Battlefield"
                        else printing.toughness,
                        attacking=card.attacking,
                    )
                )
            zones.append(ArenaZone(zone.kind, zone.seat, tuple(objects), zone.count))
        states.append(
            ArenaState(
                turn=frame.turn,
                zones=tuple(zones),
                active_seat=frame.active_seat,
                phase=frame.phase,
                step=frame.step,
                life={seat: frame.life[seat] for seat in SEATS if seat in frame.life},
                timestamp=anchors + timedelta(seconds=frame.at_s),
            )
        )
    return ArenaGame(
        transcript.game_id,
        (players[0], players[1]),
        SEATS,
        transcript.starting_seat,
        transcript.winner_seat,
        transcript.result,
        tuple(states),
        game_number=source.game.number,
    )


def compile_game(
    transcript: GameTranscript, source: GameSource, cards: CardTable, out: Path
) -> None:
    with atomic_output(out / f"{transcript.game_id}.arena.log") as output:
        output.write(write_log(arena_game(transcript, source, cards)).encode())
