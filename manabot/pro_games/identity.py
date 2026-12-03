"""Assign log object identities to observed copies across neighbouring frames."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator

from manabot.pro_games.positions import Position
from manabot.pro_games.schema import Look
from managym.arena_log import ArenaSeat

type PositionIds = tuple[tuple[int, ...], ...]


def match_objects(
    positions: Iterable[Position], card_ids: dict[str, int]
) -> Iterator[tuple[Position, PositionIds]]:
    """Keep same-zone copies first, then link only unique visible zone moves.

    Identical cards are interchangeable in a frame. Same-zone ties keep list
    order for a stable view, while a tied move gets fresh IDs.
    Cuts discard all previous links.
    """
    next_id = 1
    in_zone = defaultdict[tuple[ArenaSeat, str, int], deque[int]](deque)
    for position in positions:
        if isinstance(position.entry, Look) and position.entry.gap_before is not None:
            in_zone.clear()
        duplicates = {key for key, ids in in_zone.items() if len(ids) > 1}
        current: list[list[int]] = []
        arrivals = defaultdict[tuple[ArenaSeat, int], list[tuple[int, int]]](list)
        for i, zone in enumerate(position.zones):
            current.append([])
            for j, card in enumerate(zone.cards):
                card_id = card_ids[card.card]
                remaining = in_zone[*zone.address, card_id]
                if remaining:
                    current[i].append(remaining.popleft())
                else:
                    current[i].append(0)
                    arrivals[zone.address[0], card_id].append((i, j))
        departures = defaultdict[tuple[ArenaSeat, int], list[int]](list)
        tied = set()
        for (seat, kind, card_id), ids in in_zone.items():
            departures[seat, card_id].extend(ids)
            if ids and (seat, kind, card_id) in duplicates:
                tied.add((seat, card_id))
        for key, slots in arrivals.items():
            prior_ids = departures[key]
            if len(slots) == len(prior_ids) == 1 and key not in tied:
                i, j = slots[0]
                current[i][j] = prior_ids[0]
                continue
            for i, j in slots:
                current[i][j] = next_id
                next_id += 1
        in_zone.clear()
        for zone, ids in zip(position.zones, current, strict=True):
            for card, identity in zip(zone.cards, ids, strict=True):
                in_zone[*zone.address, card_ids[card.card]].append(identity)
        yield position, tuple(tuple(ids) for ids in current)
