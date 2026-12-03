"""Render admitted observations and narration for corpus review."""

from __future__ import annotations

from manabot.pro_games.cards import CardTable, resolve_cards
from manabot.pro_games.decks import DeckLists, deck_for
from manabot.pro_games.identity import match_objects
from manabot.pro_games.schema import GameSource, GameTranscript, Player
from manabot.pro_games.validate import plays_by_state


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
    url = transcript.video.url
    players = source.match.players_in_seat_order(transcript.players)
    winner = (
        players[transcript.winner_seat - 1].name if transcript.winner_seat else None
    )
    lines = [
        f"# {game_title(players)} · Game {source.game.number}",
        "",
        f"{source.event}, {source.match.format}, {source.match.date.isoformat()}. "
        f"[Broadcast]({url}&t={transcript.video.start_s}s).",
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
    grouped = plays_by_state(transcript.plays)
    card_ids = resolve_cards(transcript.card_references(), cards)
    last_turn = None
    last_life: dict[int, int] = {}
    for i, (state, identity) in enumerate(
        zip(transcript.states, match_objects(transcript.states, card_ids), strict=True)
    ):
        turn = (state.turn, state.active_seat)
        if turn != last_turn:
            lines += [
                "",
                f"## To turn {state.turn} · {players[state.active_seat - 1].name} active",
                "",
            ]
            last_turn = turn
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
                    names = ", ".join(
                        cards[card_ids[card.card]].name for card in zone.cards
                    )
                    known = (
                        f"{len(zone.cards)}/{zone.count}"
                        if zone.count is not None
                        else str(len(zone.cards))
                    )
                    hand = f"- {players[zone.seat - 1].name}'s hand ({known} visible)."
                    lines.append(f"{hand} {names}" if names else hand)
        if state.life and state.life != last_life:
            last_life = state.life
            life = ", ".join(
                f"{players[seat - 1].name} {total}"
                for seat, total in sorted(state.life.items())
            )
            lines.append(f"- {moment(url, state.at_s)} Life totals. {life}.")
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
        "| Event | Match | Game | States | Gaps |",
        "|---|---|---:|---:|---:|",
    ]
    for game_id, transcript in sorted(transcripts.items()):
        source = catalog[game_id]
        players = source.match.players_in_seat_order(transcript.players)
        gaps = sum(state.gap_before is not None for state in transcript.states)
        lines.append(
            f"| {source.event} | {game_title(players)} | [{source.game.number}](readable/{game_id}.md) | {len(transcript.states)} | {gaps} |"
        )
    return "\n".join(lines) + "\n"
