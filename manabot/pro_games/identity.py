"""Assign log object identities to observed copies across neighbouring frames."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable

from manabot.pro_games.positions import Position
from manabot.pro_games.schema import Look
from managym.arena_log import ArenaSeat

type PositionIds = tuple[tuple[int, ...], ...]


def match_objects(
    positions: Iterable[Position], card_ids: dict[str, int]
) -> tuple[PositionIds, ...]:
    """Keep same-zone copies first, then link only unique visible zone moves.

    Identical cards are interchangeable in a frame. Same-zone ties keep list
    order for a stable view, while a tied move gets fresh IDs.
    Cuts discard all previous links.
    """
    results: list[PositionIds] = []
    previous: Position | None = None
    next_id = 1
    for position in positions:
        in_zone = defaultdict[tuple[ArenaSeat, str, int], deque[int]](deque)
        cut = isinstance(position.entry, Look) and position.entry.gap_before is not None
        if previous is not None and not cut:
            for zone, ids in zip(previous.zones, results[-1], strict=True):
                for card, identity in zip(zone.cards, ids, strict=True):
                    in_zone[*zone.address, card_ids[card.card]].append(identity)
        prior_counts = Counter({key: len(ids) for key, ids in in_zone.items()})
        current: list[list[int]] = []
        arrivals = defaultdict[tuple[ArenaSeat, int], list[tuple[int, int]]](list)
        for i, zone in enumerate(position.zones):
            current.append([])
            for j, card in enumerate(zone.cards):
                card_id = card_ids[card.card]
                remaining = in_zone[*zone.address, card_id]
                current[i].append(remaining.popleft() if remaining else 0)
                if not current[i][-1]:
                    arrivals[zone.address[0], card_id].append((i, j))
        departures = defaultdict[tuple[ArenaSeat, int], list[int]](list)
        tied = set()
        for (seat, kind, card_id), ids in in_zone.items():
            departures[seat, card_id].extend(ids)
            if ids and prior_counts[seat, kind, card_id] > 1:
                tied.add((seat, card_id))
        for key, positions in arrivals.items():
            prior_ids = departures[key]
            if len(positions) == len(prior_ids) == 1 and key not in tied:
                i, j = positions[0]
                current[i][j] = prior_ids[0]
                continue
            for i, j in positions:
                current[i][j] = next_id
                next_id += 1
        results.append(tuple(tuple(ids) for ids in current))
        previous = position
    return tuple(results)
