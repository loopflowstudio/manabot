"""Fold narrated card moves and partial looks into positions for the GRE writer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

from manabot.pro_games.schema import (
    CardMove,
    GameTranscript,
    Look,
    ObservedCard,
    Play,
    SeatNumber,
    ZoneAddress,
    ZoneLook,
)


@dataclass(frozen=True)
class ZonePosition:
    address: ZoneAddress
    cards: tuple[ObservedCard, ...] = ()
    count: int | None = None


@dataclass(frozen=True)
class Position:
    look: Look
    zones: tuple[ZonePosition, ...]
    life: dict[SeatNumber, int]


def apply_move(
    zones: dict[ZoneAddress, ZonePosition], move: CardMove, card_ids: dict[str, int]
) -> None:
    """Move one card in the tracked zones. An unnamed card occupies a count only."""
    if move.from_zone is not None and (origin := zones.get(move.from_zone)):
        cards = list(origin.cards)
        if move.card is not None:
            identity = card_ids[move.card]
            for i, card in enumerate(cards):
                if card_ids[card.card] == identity:
                    cards.pop(i)
                    break
        if (
            len(cards) == len(origin.cards)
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
            index = len(cards) if move.index is None else move.index
            if index > len(cards):
                raise ValueError(f"destination index outside {destination.address}")
            cards.insert(index, ObservedCard(card=move.card))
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
    cards = list(prior.cards if seen.cards is None else seen.cards)
    if count is not None and count < len(cards):
        raise ValueError(f"{seen.address} count is smaller than its known cards")
    if seen.cards is not None:
        expected = Counter(card_ids[card.card] for card in prior.cards)
        observed = Counter(card_ids[card.card] for card in cards)
        if expected - observed:
            names = ", ".join(card.card for card in prior.cards)
            observed_names = ", ".join(card.card for card in cards)
            raise ValueError(
                f"{seen.address} showed [{observed_names}], expected [{names}]"
            )
    for index, detail in seen.details.items():
        if index >= len(cards) or card_ids[detail.card] != card_ids[cards[index].card]:
            raise ValueError(f"{seen.address} card {index} is not {detail.card}")
        cards[index] = detail
    return ZonePosition(seen.address, tuple(cards), count)


def positions(
    transcript: GameTranscript, card_ids: dict[str, int]
) -> Iterator[Position]:
    """Keep prior facts until moves change them or a cut starts a new position."""
    zones: dict[ZoneAddress, ZonePosition] = {}
    life: dict[SeatNumber, int] = {}
    for entry in transcript.timeline:
        try:
            if isinstance(entry, Play):
                for move in entry.moves:
                    apply_move(zones, move, card_ids)
                for seat, change in entry.life_change.items():
                    if seat in life:
                        life[seat] += change
                continue
            if entry.gap_before:
                zones.clear()
                life.clear()
            for address in entry.unobserved:
                zones.pop(address, None)
            for seen in entry.zones:
                prior = zones.get(seen.address)
                zone = check_zone(seen, prior, card_ids)
                if seen.index is None:
                    zones[seen.address] = zone
                else:
                    if prior is not None or seen.index > len(zones):
                        raise ValueError(f"invalid index for new zone {seen.address}")
                    ordered = list(zones.items())
                    ordered.insert(seen.index, (seen.address, zone))
                    zones = dict(ordered)
            for seat, total in entry.life.items():
                if seat in life and life[seat] != total:
                    raise ValueError(
                        f"seat {seat} life is {total}, expected {life[seat]}"
                    )
                life[seat] = total
        except ValueError as error:
            raise ValueError(f"{entry.entry} at {entry.at_s}s: {error}") from error
        yield Position(entry, tuple(zones.values()), life.copy())
