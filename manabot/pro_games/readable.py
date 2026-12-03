"""Render admitted observations and narration for corpus review."""

from __future__ import annotations

from manabot.pro_games.cards import CardTable, resolve_cards
from manabot.pro_games.decks import DeckLists, deck_for
from manabot.pro_games.schema import GameSource, GameTranscript, Play, Player


def game_title(players: tuple[Player, Player]) -> str:
    return " vs. ".join(player.name for player in players)


def moment(url: str, second: int) -> str:
    minutes, seconds = divmod(second, 60)
    hours, minutes = divmod(minutes, 60)
    label = (
        f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
    )
    return f"[{label}]({url}&t={second}s)"


def play_by_play(
    transcript: GameTranscript, source: GameSource, cards: CardTable, decks: DeckLists
) -> str:
    video = source.video_source(transcript.video)
    url = video.url
    players = source.match.players_in_seat_order(transcript.players)
    winner = (
        players[transcript.winner_seat - 1].name if transcript.winner_seat else None
    )
    lines = [
        f"# {game_title(players)} · Game {source.game.number}",
        "",
        f"{source.event}, {source.match.format}, {source.match.date.isoformat()}. "
        f"[Broadcast]({url}&t={video.start_s}s).",
        "",
        f"{players[transcript.starting_seat - 1].name} on the play. "
        + (f"{winner} wins." if winner else "Draw."),
    ]
    for player in players:
        deck = deck_for(player, decks)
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
    card_ids = resolve_cards(transcript.card_references(), cards)
    opening = transcript.looks[0]
    last_turn = (opening.turn, opening.active_seat)
    lines += [
        "",
        f"## Turn {opening.turn} · {players[opening.active_seat - 1].name}",
        "",
    ]
    life: dict[int, int] = {}
    for entry in transcript.timeline:
        if isinstance(entry, Play):
            lines.append(
                f"- {moment(url, entry.at_s)} {entry.text} *({entry.evidence})*"
            )
            continue
        turn = (entry.turn, entry.active_seat)
        if turn != last_turn:
            lines += [
                "",
                f"## Turn {entry.turn} · {players[entry.active_seat - 1].name}",
                "",
            ]
            last_turn = turn
        if entry.gap_before:
            lines.append(f"- {moment(url, entry.at_s)} **Gap.** {entry.gap_before}")
            life.clear()
        if entry.note:
            lines.append(f"- {moment(url, entry.at_s)} {entry.note}")
        if entry is opening:
            for zone in entry.zones:
                if zone.kind != "Hand":
                    continue
                hand_cards = zone.cards or ()
                names = ", ".join(
                    cards[card_ids[card.card]].name for card in hand_cards
                )
                known = (
                    f"{len(hand_cards)}/{zone.count}"
                    if zone.count is not None
                    else str(len(hand_cards))
                )
                hand = f"- {players[zone.seat - 1].name}'s hand ({known} visible)."
                lines.append(f"{hand} {names}" if names else hand)
        if entry.life and any(
            life.get(seat) != total for seat, total in entry.life.items()
        ):
            life.update(entry.life)
            totals = ", ".join(
                f"{players[seat - 1].name} {total}"
                for seat, total in sorted(life.items())
            )
            lines.append(f"- {moment(url, entry.at_s)} Life totals. {totals}.")
    ending = transcript.ending
    lines += [
        "",
        "## Game end",
        "",
        f"- {moment(url, ending.at_s)} {ending.text} *({ending.evidence})*",
    ]
    return "\n".join(lines).rstrip() + "\n"


def render_index(
    catalog: dict[str, GameSource],
    transcripts: dict[str, GameTranscript],
) -> str:
    lines = [
        "# Pro-game transcriptions",
        "",
        "| Event | Match | Game | Looks | Gaps |",
        "|---|---|---:|---:|---:|",
    ]
    for game_id, transcript in sorted(transcripts.items()):
        source = catalog[game_id]
        players = source.match.players_in_seat_order(transcript.players)
        gaps = sum(state.gap_before is not None for state in transcript.looks)
        lines.append(
            f"| {source.event} | {game_title(players)} | [{source.game.number}](readable/{game_id}.md) | {len(transcript.looks)} | {gaps} |"
        )
    return "\n".join(lines) + "\n"
