"""Retained hidden-hand samples and their public-constraint validation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math

from manabot.belief.sampling_types import SamplerInput

PHYSICAL_SAMPLER_IDENTITY = "physical-compatible-hand/v1"


@dataclass(frozen=True)
class PreparedHands:
    distribution_identity: str
    history_identity: str
    card_names: tuple[str, ...]
    inputs: SamplerInput
    constraints_json: str


@dataclass(frozen=True)
class HandSample:
    counts: tuple[tuple[str, int], ...]
    log_probability: float


@dataclass(frozen=True)
class HandBatch:
    prepared: PreparedHands
    seed: int
    hands: tuple[HandSample, ...]


def draw_hand_batch(
    prepared: PreparedHands,
    count: int,
    seed: int,
    check: Callable[[], None],
    draw: Callable[[], tuple[Sequence[int], float]],
) -> HandBatch:
    """Record nonzero counts in vocabulary order, checking the budget around each draw."""
    hands = []
    for _ in range(count):
        check()
        counts, log_probability = draw()
        cards = tuple(
            (card, n) for card, n in zip(prepared.card_names, counts, strict=True) if n
        )
        hands.append(HandSample(cards, log_probability))
        check()
    return HandBatch(prepared, seed, tuple(hands))


def validate_hand(hand: HandSample, constraints_json: str) -> None:
    """Validate persisted or injected samples before any native branch is opened."""
    validate_hand_counts(hand.counts, constraints_json)
    if not math.isfinite(hand.log_probability) or hand.log_probability > 1e-8:
        raise ValueError("sampled hand violates public constraints")


def validate_hand_counts(
    cards: tuple[tuple[str, int], ...], constraints_json: str
) -> dict[str, int]:
    """Admit full hand counts, reserving the known hand and library copies."""
    source = json.loads(constraints_json)
    counts = dict(cards)
    if (
        len(counts) != len(cards)
        or any(
            type(n) is not int
            or n <= 0
            or n
            > source["pool"].get(name, 0) - source.get("known_library", {}).get(name, 0)
            for name, n in cards
        )
        or sum(counts.values()) != source["hand_size"]
        or any(counts.get(name, 0) < n for name, n in source["known_hand"].items())
    ):
        raise ValueError("sampled hand violates public constraints")
    return counts
