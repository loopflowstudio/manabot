"""Compile observed positions into GRE and render their evidence as Markdown."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path

from manabot.infra.files import atomic_output
from manabot.pro_games.cards import CardTable
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import DeckEntry, GameSource, GameTranscript
from manabot.pro_games.validate import plays_by_state
from managym.arena_log import (
    ArenaGame,
    ArenaObject,
    ArenaPlayer,
    ArenaSeat,
    ArenaState,
    ArenaZone,
    write_log,
)
from managym.card_capture import Zone

ZONES: tuple[Zone, ...] = (
    "Hand",
    "Library",
    "Battlefield",
    "Graveyard",
    "Stack",
    "Exile",
    "Command",
)
SEATS: tuple[ArenaSeat, ArenaSeat] = (1, 2)


def expand(entries: tuple[DeckEntry, ...]) -> tuple[int, ...]:
    return tuple(entry.card for entry in entries for _ in range(entry.count))


def arena_game(
    transcript: GameTranscript, source: GameSource, cards: CardTable
) -> ArenaGame:
    anchors = datetime.combine(source.match.date, time.min, timezone.utc)
    players = []
    for seat, player, deck in zip(
        SEATS, source.match.players, transcript.decks, strict=True
    ):
        players.append(
            ArenaPlayer(
                seat,
                player.name,
                expand(deck.main) if deck else (),
                expand(deck.sideboard) if deck else (),
            )
        )
    zone_ids = {
        (seat, kind): seat * 10 + number
        for seat in SEATS
        for number, kind in enumerate(ZONES, 1)
    }
    states: list[ArenaState] = []
    for frame, identity in zip(
        transcript.states, match_objects(transcript.states), strict=True
    ):
        zones = []
        objects = []
        for zone, ids in zip(frame.zones, identity.zones, strict=True):
            zone_id = zone_ids[zone.seat, zone.kind]
            zones.append(ArenaZone(zone_id, zone.kind, zone.seat, ids, zone.count))
            for instance, card in zip(ids, zone.cards, strict=True):
                printing = cards[card.copy_of or card.card]
                type_line = (printing.type_line or "").split(" // ")
                face = type_line[-1] if card.face == "back" else type_line[0]
                types = face.split(" — ")[0].split()
                objects.append(
                    ArenaObject(
                        instance,
                        card.card,
                        zone.seat,
                        zone_id,
                        controller_seat=card.controller,
                        tapped=card.tapped,
                        overlay_grp_id=card.copy_of,
                        card_types=card.card_types
                        or tuple(
                            kind
                            for kind in types
                            if kind not in {"Token", "Legendary", "Basic", "Snow"}
                        ),
                        is_token="Token" in types,
                        power=card.power
                        if zone.kind == "Battlefield"
                        else printing.power,
                        toughness=card.toughness
                        if zone.kind == "Battlefield"
                        else printing.toughness,
                        attacking=card.attacking,
                    )
                )
        states.append(
            ArenaState(
                turn=frame.turn,
                zones=tuple(zones),
                objects=tuple(objects),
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


def write_text(path: Path, text: str) -> None:
    with atomic_output(path) as output:
        output.write(text.encode())


def game_title(source: GameSource) -> str:
    return " vs. ".join(player.name for player in source.match.players)


def moment(url: str, second: int) -> str:
    minutes, seconds = divmod(second, 60)
    hours, minutes = divmod(minutes, 60)
    label = (
        f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
    )
    return f"[{label}]({url}&t={second}s)"


def play_by_play(
    transcript: GameTranscript, source: GameSource, cards: CardTable
) -> str:
    url = transcript.video.url
    players = source.match.players
    winner = (
        players[transcript.winner_seat - 1].name if transcript.winner_seat else None
    )
    lines = [
        f"# {game_title(source)} · Game {source.game.number}",
        "",
        f"{source.event}, {source.match.format}, {source.match.date.isoformat()}. "
        f"[Broadcast]({url}&t={transcript.video.start_s}s).",
        "",
        f"{players[transcript.starting_seat - 1].name} on the play. "
        + (f"{winner} wins." if winner else "Draw."),
    ]
    for player, deck in zip(players, transcript.decks, strict=True):
        if deck is None and player.decklist is None:
            continue
        lines += ["", f"## {player.name}'s registered list", ""]
        if player.decklist:
            lines += [f"[Decklist source]({player.decklist})", ""]
        if deck is None:
            continue
        for entries, label in ((deck.main, "Main deck"), (deck.sideboard, "Sideboard")):
            contents = ", ".join(f"{e.count} × {cards[e.card].name}" for e in entries)
            lines += [f"**{label}.** {contents}", ""]
    grouped = plays_by_state(transcript.plays)
    last_turn = 0
    last_life: dict[int, int] = {}
    for i, (state, identity) in enumerate(
        zip(transcript.states, match_objects(transcript.states), strict=True)
    ):
        if state.turn != last_turn:
            lines += [
                "",
                f"## Turn {state.turn} · {players[state.active_seat - 1].name}",
                "",
            ]
            last_turn = state.turn
        for play in grouped.get(i, ()):
            lines.append(f"- {moment(url, play.at_s)} {play.text} *({play.evidence})*")
        if state.gap_before:
            lines.append(f"- {moment(url, state.at_s)} **Gap.** {state.gap_before}")
        if state.note:
            lines.append(f"- {moment(url, state.at_s)} {state.note}")
        if identity.ambiguous:
            names = ", ".join(cards[card_id].name for _, card_id in identity.ambiguous)
            lines.append(
                f"- {moment(url, state.at_s)} Copy identity ambiguous for {names}."
            )
        if i == 0:
            for zone in state.zones:
                if zone.kind == "Hand":
                    names = ", ".join(cards[card.card].name for card in zone.cards)
                    known = (
                        f"{len(zone.cards)}/{zone.count}"
                        if zone.count is not None
                        else str(len(zone.cards))
                    )
                    lines.append(
                        f"- {players[zone.seat - 1].name}'s hand ({known} visible). {names}"
                    )
        if state.life and state.life != last_life:
            last_life = state.life
            life = ", ".join(
                f"{players[seat - 1].name} {total}"
                for seat, total in sorted(state.life.items())
            )
            lines.append(f"- {moment(url, state.at_s)} Life totals. {life}.")
    return "\n".join(lines).rstrip() + "\n"


def compile_game(
    transcript: GameTranscript,
    source: GameSource,
    cards: CardTable,
    corpus: Path,
    out: Path,
    *,
    logs_only: bool,
) -> None:
    write_text(
        out / f"{transcript.game_id}.arena.log",
        write_log(arena_game(transcript, source, cards)),
    )
    if not logs_only:
        write_text(
            corpus / "readable" / f"{transcript.game_id}.md",
            play_by_play(transcript, source, cards),
        )


def write_index(
    corpus: Path,
    catalog: dict[str, GameSource],
    transcripts: tuple[GameTranscript, ...],
) -> None:
    lines = [
        "# Pro-game transcriptions",
        "",
        "| Event | Match | Game | States | Gaps |",
        "|---|---|---:|---:|---:|",
    ]
    for transcript in transcripts:
        source = catalog[transcript.game_id]
        gaps = sum(state.gap_before is not None for state in transcript.states)
        lines.append(
            f"| {source.event} | {game_title(source)} | [{source.game.number}](readable/{transcript.game_id}.md) | {len(transcript.states)} | {gaps} |"
        )
    write_text(corpus / "INDEX.md", "\n".join(lines) + "\n")
