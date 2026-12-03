"""Render observed turns, stack, combat, and zone changes as Markdown."""

from collections.abc import Iterable

from manabot.seventeenlands.positions import Card, Position
from managym.arena_card_table import ArenaCard


def card_name(card: Card, cards: dict[int, ArenaCard]) -> str:
    if card.kind == "GameObjectType_Ability":
        source = cards.get(card.source_printing) if card.source_printing else None
        return f"{source.name} ability" if source else "Ability"
    face = cards.get(card.printing) if card.printing else None
    if face:
        return face.name
    return f"Arena card {card.printing}" if card.printing else "Face-down card"


def listed(cards: Iterable[Card], faces: dict[int, ArenaCard]) -> str:
    return ", ".join(card_name(card, faces) for card in cards)


def additions(before: tuple[Card, ...], after: tuple[Card, ...]) -> list[Card]:
    ids = {card.instance for card in before}
    return [card for card in after if card.instance not in ids]


def describe_turns(
    positions: Iterable[Position],
    faces: dict[int, ArenaCard],
    *,
    players: tuple[str, str],
    viewer: int,
    winner: int | None,
) -> str:
    """Describe changes in replay order using only the recording viewer's hand.

    A public-zone entry names the card's controller, or its owner where the
    recording gives no controller.
    """
    names = dict(enumerate(players, 1))
    lines = [f"# {names[viewer]} vs. {names[3 - viewer]}", ""]
    previous: Position | None = None
    for frame in positions:
        if frame.turn <= 0:
            if previous is None and frame.hand:
                lines.extend(["## Opening hand", "", listed(frame.hand, faces), ""])
                previous = frame
            continue
        old_stack = previous.stack if previous else ()
        old_battlefield = previous.battlefield if previous else ()
        if previous is None or frame.turn != previous.turn:
            active = names.get(frame.active, "Unknown player")
            lines.extend(["", f"## Turn {frame.turn} · {active}", ""])
            if frame.hand:
                lines.append(f"- {names[viewer]}'s hand: {listed(frame.hand, faces)}.")
        elif gained := additions(previous.hand, frame.hand):
            lines.append(f"- {names[viewer]}'s hand gains {listed(gained, faces)}.")
        for card in additions(old_stack, frame.stack):
            lines.append(
                f"- {names.get(card.seat, 'Unknown player')} puts {card_name(card, faces)} on the stack."
            )
        if left := additions(frame.stack, old_stack):
            lines.append(f"- Leaves the stack: {listed(left, faces)}.")
        for field, label in (
            ("battlefield", "battlefield"),
            ("graveyard", "graveyard"),
            ("exile", "exile"),
            ("command", "command zone"),
        ):
            before = getattr(previous, field) if previous else ()
            entered = additions(before, getattr(frame, field))
            for seat in sorted({card.seat for card in entered}):
                cards = [card for card in entered if card.seat == seat]
                whose = names.get(seat, "Unknown player")
                lines.append(f"- {whose}'s {label} gains {listed(cards, faces)}.")
        previous_attackers = {
            card.instance for card in old_battlefield if card.attacker
        }
        attackers = {
            card.instance: card
            for card in frame.battlefield
            if card.attacker and card.instance not in previous_attackers
        }
        if attackers:
            lines.append(f"- Attacking: {listed(attackers.values(), faces)}.")
        previous_blocks = {card.instance: card.blocking for card in old_battlefield}
        if frame.phase == "Combat":
            battlefield = {card.instance: card for card in frame.battlefield}
            for card in frame.battlefield:
                if card.blocking and card.blocking != previous_blocks.get(
                    card.instance
                ):
                    blocked = listed(
                        (battlefield[i] for i in card.blocking if i in battlefield),
                        faces,
                    )
                    lines.append(
                        f"- {card_name(card, faces)} blocks {blocked or 'an attacker'}."
                    )
        if frame.life and (previous is None or frame.life != previous.life):
            totals = ", ".join(
                f"{names[seat]} {life}"
                for seat, life in sorted(frame.life.items())
                if seat in names
            )
            lines.append(f"- Life: {totals}.")
        previous = frame
    lines.extend(
        [
            "",
            f"**Result:** {names[winner]} wins." if winner else "**Result:** Draw.",
            "",
        ]
    )
    return "\n".join(lines)
