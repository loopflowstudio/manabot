"""Assign log object identities to observed copies across neighbouring frames."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from manabot.pro_games.schema import Observation
from managym.arena_log import ArenaSeat


@dataclass(frozen=True)
class StateIdentity:
    """Instance IDs in the same zone and card order as the observation."""

    zones: tuple[tuple[int, ...], ...]
    ambiguous: tuple[tuple[ArenaSeat, int], ...]


def match_objects(
    states: tuple[Observation, ...], card_ids: dict[str, int]
) -> tuple[StateIdentity, ...]:
    """Keep same-zone copies first, then link only unique visible zone moves.

    Identical cards are interchangeable in a frame. Same-zone ties keep list
    order for a stable view, while a tied move gets fresh IDs and a diagnostic.
    Cuts discard all previous links.
    """
    results: list[StateIdentity] = []
    previous: Observation | None = None
    next_id = 1
    for state in states:
        in_zone = defaultdict[tuple[ArenaSeat, str, int], list[int]](list)
        if previous is not None and state.gap_before is None:
            for zone, ids in zip(previous.zones, results[-1].zones, strict=True):
                for card, identity in zip(zone.cards, ids, strict=True):
                    in_zone[zone.seat, zone.kind, card_ids[card.card]].append(identity)
        prior_counts = Counter({key: len(ids) for key, ids in in_zone.items()})
        current: list[list[int]] = []
        arrivals = defaultdict[tuple[ArenaSeat, int], list[tuple[int, int]]](list)
        for i, zone in enumerate(state.zones):
            current.append([])
            for j, card in enumerate(zone.cards):
                card_id = card_ids[card.card]
                remaining = in_zone[zone.seat, zone.kind, card_id]
                current[i].append(remaining.pop(0) if remaining else 0)
                if not current[i][-1]:
                    arrivals[zone.seat, card_id].append((i, j))
        departures = defaultdict[tuple[ArenaSeat, int], list[int]](list)
        tied = set()
        for (seat, kind, card_id), ids in in_zone.items():
            departures[seat, card_id].extend(ids)
            if ids and prior_counts[seat, kind, card_id] > 1:
                tied.add((seat, card_id))
        ambiguous = []
        for key, positions in arrivals.items():
            prior_ids = departures[key]
            if len(positions) == len(prior_ids) == 1 and key not in tied:
                i, j = positions[0]
                current[i][j] = prior_ids[0]
                continue
            if prior_ids:
                ambiguous.append(key)
            for i, j in positions:
                current[i][j] = next_id
                next_id += 1
        results.append(
            StateIdentity(tuple(tuple(ids) for ids in current), tuple(ambiguous))
        )
        previous = state
    return tuple(results)
