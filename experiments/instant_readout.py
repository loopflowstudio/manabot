"""Measure predicted and observed hand events at held-out replay roots."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
import math
from typing import TypedDict

import numpy as np

from experiments.planted_hand_tell import (
    LOST_DAYS,
    front_instants,
    mana_value,
    source_colors,
)
from manabot.belief.hand_prediction import draw_hidden_hands, hand_catalog
from manabot.belief.hand_trajectories import HandTrajectoryRoot

DRAWS = 64
EVENTS = ("any_instant", "lost_days", "instant_mv_at_most_two")
PASS_BUCKETS = (
    "no_pass",
    "passed_tapped_out",
    "passed_1_to_2",
    "passed_3_to_4",
    "passed_5_plus",
)
type NextCard = Callable[[np.ndarray], np.ndarray]


def untapped_mana(records: np.ndarray) -> int:
    """Count ready untapped sources on the viewer-safe board at the pass."""
    ready = (
        (records["tapped"] == 0)
        & (records["abilities_lost"] == 0)
        & (
            (records["is_creature"] == 0)
            | (records["summoning_sick"] == 0)
            | (records["haste"] != 0)
        )
    )
    return sum(
        bool(source_colors(int(row["definition"]) - 1)) for row in records[ready]
    )


def pass_bucket(mana: int | None) -> str:
    if mana is None:
        return "no_pass"
    if mana == 0:
        return "passed_tapped_out"
    if mana <= 2:
        return "passed_1_to_2"
    if mana <= 4:
        return "passed_3_to_4"
    return "passed_5_plus"


@cache
def instant_events(key: str) -> tuple[bool, bool, bool]:
    name = hand_catalog().by_key[key].name
    spell = front_instants().get(name)
    return (
        spell is not None,
        name == LOST_DAYS,
        spell is not None and mana_value(spell) <= 2,
    )


@dataclass(frozen=True)
class InstantReadout:
    root: HandTrajectoryRoot
    mask: np.ndarray  # [event, candidate definition]
    known: np.ndarray
    truth: np.ndarray

    @classmethod
    def from_root(cls, root: HandTrajectoryRoot) -> "InstantReadout":
        mask = np.array([instant_events(key) for key in root.conditions.keys]).T
        known = (mask @ root.conditions.known_hand) > 0
        return cls(root, mask, known, known | ((mask @ root.target) > 0))

    def physical(self) -> np.ndarray:
        available = self.root.conditions.available
        size = self.root.conditions.hidden_size
        denominator = math.comb(int(available.sum()), size)
        return np.where(
            self.known,
            1.0,
            [
                1 - math.comb(int(available[~event].sum()), size) / denominator
                for event in self.mask
            ],
        )

    def probability(self, score: NextCard, seed: int) -> np.ndarray:
        available = self.root.conditions.available
        size = self.root.conditions.hidden_size
        possible = ~self.known & ((self.mask @ available) > 0)
        probability = self.known.astype(np.float64)
        if not possible.any():
            return probability
        if size == 1:
            probability[possible] = self.mask[possible] @ np.exp(
                score(np.zeros_like(available)[None])[0]
            )
            return probability.clip(0, 1)

        def next_card(_: np.ndarray, partial: np.ndarray) -> np.ndarray:
            return score(partial)

        hands = draw_hidden_hands(
            np.broadcast_to(available, (DRAWS, len(available))),
            np.full(DRAWS, size),
            next_card,
            np.random.default_rng(seed),
        )
        probability[possible] = ((hands @ self.mask[possible].T) > 0).mean(axis=0)
        return probability


class InstantRow(TypedDict):
    bucket: str
    event: str
    roots: int
    truth: float
    predicted: dict[str, float]


def instant_table(
    mana_at_pass: Sequence[int | None],
    readouts: Sequence[InstantReadout],
    predictions: dict[str, list[np.ndarray]],
) -> list[InstantRow]:
    buckets = [pass_bucket(mana) for mana in mana_at_pass]
    truth = np.stack([readout.truth for readout in readouts])
    estimates = {
        arm: np.stack(probabilities) for arm, probabilities in predictions.items()
    }
    rows: list[InstantRow] = []
    for bucket in ("all", "passed_with_mana", "passed_at_most_two", *PASS_BUCKETS):
        if bucket == "all":
            selected = np.ones(len(buckets), dtype=bool)
        elif bucket == "passed_with_mana":
            selected = np.array(
                [mana is not None and mana > 0 for mana in mana_at_pass]
            )
        elif bucket == "passed_at_most_two":
            selected = np.array(
                [mana is not None and mana <= 2 for mana in mana_at_pass]
            )
        else:
            selected = np.asarray(buckets) == bucket
        if selected.any():
            for event, name in enumerate(EVENTS):
                rows.append(
                    {
                        "bucket": bucket,
                        "event": name,
                        "roots": int(selected.sum()),
                        "truth": float(truth[selected, event].mean()),
                        "predicted": {
                            arm: float(values[selected, event].mean())
                            for arm, values in estimates.items()
                        },
                    }
                )
    return rows
