"""Fold narrated card moves and partial looks into positions for the GRE writer."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from manabot.pro_games.schema import (
    CardAttributes,
    CardMove,
    CardReference,
    CardState,
    Play,
    SeatNumber,
    TimelineEntry,
    Turn,
    ZoneAddress,
    ZoneLook,
)
from managym.arena_log import ArenaPhase, ArenaSeat, ArenaStep


class ObservedCard(CardAttributes):
    card: CardReference


@dataclass(frozen=True)
class ZonePosition:
    address: ZoneAddress
    cards: tuple[ObservedCard, ...] = ()
    count: int | None = None


@dataclass(frozen=True)
class Position:
    entry: TimelineEntry
    turn: Turn | None
    phase: ArenaPhase | None
    step: ArenaStep | None
    zones: tuple[ZonePosition, ...]
    life: dict[SeatNumber, int]


class TimelineError(ValueError):
    """A timeline entry disagrees with the position derived so far."""

    def __init__(self, entry: TimelineEntry, message: str) -> None:
        self.entry = entry
        super().__init__(f"{entry.entry} at {entry.at_s}s: {message}")


def recorded_attributes(
    card: ObservedCard, card_ids: dict[str, int]
) -> dict[str, object]:
    attributes = card.model_dump(exclude={"card"})
    if card.copy_of is not None:
        attributes["copy_of"] = card_ids[card.copy_of]
    return attributes


def select_copy(
    zone: ZonePosition,
    reference: CardReference,
    nth: int | None,
    card_ids: dict[str, int],
) -> int | None:
    """Select a visible copy, defaulting to the first if they are interchangeable."""
    printing = card_ids[reference]
    matches = [
        i for i, card in enumerate(zone.cards) if card_ids[card.card] == printing
    ]
    if nth is not None:
        if nth > len(matches):
            raise ValueError(f"copy {nth} of {reference} absent from {zone.address}")
        return matches[nth - 1]
    if not matches:
        return None
    if len(matches) > 1:
        first = recorded_attributes(zone.cards[matches[0]], card_ids)
        if any(
            recorded_attributes(zone.cards[i], card_ids) != first for i in matches[1:]
        ):
            raise ValueError(
                f"{reference} in {zone.address} requires nth to select a copy"
            )
    return matches[0]


def apply_move(
    zones: dict[ZoneAddress, ZonePosition], move: CardMove, card_ids: dict[str, int]
) -> None:
    """Move one card in the tracked zones. An unnamed card occupies a count only."""
    origin = zones.get(move.from_zone) if move.from_zone is not None else None
    departure = None
    if move.from_zone is not None and move.card is not None:
        departure = select_copy(
            origin or ZonePosition(move.from_zone), move.card, move.nth, card_ids
        )
    if origin is not None:
        cards = list(origin.cards)
        if departure is not None:
            cards.pop(departure)
        if (
            departure is None
            and origin.count is not None
            and origin.count == len(cards)
        ):
            raise ValueError(
                f"{move.card or 'unnamed card'} absent from {origin.address}"
            )
        zones[origin.address] = replace(
            origin,
            cards=tuple(cards),
            count=None if origin.count is None else origin.count - 1,
        )
    if move.to_zone is not None:
        destination = zones.get(move.to_zone, ZonePosition(move.to_zone))
        cards = list(destination.cards)
        if move.card is not None and not move.concealed:
            cards.append(ObservedCard(card=move.card))
        zones[destination.address] = replace(
            destination,
            cards=tuple(cards),
            count=None if destination.count is None else destination.count + 1,
        )


def check_zone(
    seen: ZoneLook, prior: ZonePosition | None, card_ids: dict[str, int]
) -> ZonePosition:
    if prior is None:
        prior = ZonePosition(seen.address)
    if seen.count is not None and prior.count is not None and prior.count != seen.count:
        raise ValueError(
            f"{seen.address} count is {seen.count}, expected {prior.count}"
        )
    count = seen.count if seen.count is not None else prior.count
    cards = prior.cards
    if seen.cards is not None:
        by_printing = defaultdict[int, deque[ObservedCard]](deque)
        for card in prior.cards:
            by_printing[card_ids[card.card]].append(card)
        listed = []
        for reference in seen.cards:
            copies = by_printing[card_ids[reference]]
            listed.append(copies.popleft() if copies else ObservedCard(card=reference))
        if any(by_printing.values()):
            names = ", ".join(card.card for card in prior.cards)
            observed_names = ", ".join(seen.cards)
            raise ValueError(
                f"{seen.address} showed [{observed_names}], expected [{names}]"
            )
        cards = tuple(listed)
    if count is not None and count < len(cards):
        raise ValueError(f"{seen.address} count is smaller than its known cards")
    return ZonePosition(seen.address, cards, count)


def apply_card_state(
    zones: dict[ZoneAddress, ZonePosition], state: CardState, card_ids: dict[str, int]
) -> None:
    """Update only the recorded attributes of the addressed card in place."""
    zone = zones.get(state.zone) or ZonePosition(state.zone)
    index = select_copy(zone, state.card, state.nth, card_ids)
    if index is None:
        raise ValueError(f"{state.card} absent from {state.zone}")
    changes = state.model_dump(exclude_unset=True, exclude={"card", "zone", "nth"})
    cards = list(zone.cards)
    cards[index] = cards[index].model_copy(update=changes)
    zones[state.zone] = replace(zone, cards=tuple(cards))


def start_turn(zones: dict[ZoneAddress, ZonePosition], active_seat: ArenaSeat) -> None:
    """Forget old taps on the active battlefield and end combat in place."""
    for address, zone in zones.items():
        seat, kind = address
        cards = tuple(
            card.model_copy(
                update={
                    "attacking": False,
                    "tapped": None
                    if kind == "Battlefield"
                    and (card.controller or seat) == active_seat
                    else card.tapped,
                }
            )
            for card in zone.cards
        )
        zones[address] = replace(zone, cards=cards)


def positions(
    timeline: Iterable[TimelineEntry],
    card_ids: dict[str, int],
    *,
    after: Position | None = None,
) -> Iterator[Position]:
    """Walk timeline entries from the opening or a previously observed position."""
    zones = {zone.address: zone for zone in after.zones} if after else {}
    life = after.life.copy() if after else {}
    turn = after.turn if after else None
    phase = after.phase if after else None
    step = after.step if after else None
    for entry in timeline:
        try:
            if isinstance(entry, Turn):
                turn = entry
                phase = step = None
                start_turn(zones, entry.active_seat)
            elif isinstance(entry, Play):
                for move in entry.moves:
                    apply_move(zones, move, card_ids)
                for seat, change in entry.life_change.items():
                    if seat in life:
                        life[seat] += change
            else:
                phase, step = entry.phase, entry.step
                if entry.gap_before:
                    zones.clear()
                    life.clear()
                for address in entry.unobserved:
                    zones.pop(address, None)
                for seen in entry.zones:
                    zones[seen.address] = check_zone(
                        seen, zones.get(seen.address), card_ids
                    )
                for seat, total in entry.life.items():
                    if seat in life and life[seat] != total:
                        raise ValueError(
                            f"seat {seat} life is {total}, expected {life[seat]}"
                        )
                    life[seat] = total
            if not isinstance(entry, Turn):
                for card in entry.cards:
                    apply_card_state(zones, card, card_ids)
        except ValueError as error:
            raise TimelineError(entry, str(error)) from error
        yield Position(entry, turn, phase, step, tuple(zones.values()), life.copy())
