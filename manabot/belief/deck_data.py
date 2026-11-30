"""Build deck examples from frozen draft splits and expose physical copies."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from manabot.pools import PoolCorpus, PoolSplit, salted_pool_ids


@dataclass(frozen=True, slots=True)
class DeckExample:
    pool_id: str
    main: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class DeckReveal:
    known_main: Mapping[str, int]
    residual: Mapping[str, int]


def corpus_decks(corpus: PoolCorpus, split: PoolSplit) -> tuple[DeckExample, ...]:
    """Use each pool's human main deck on its original split."""
    return tuple(
        DeckExample(pool.id, MappingProxyType(dict(pool.human_build)))
        for pool in corpus.pools
        if pool.split == split
    )


def validation_ids(pool_ids: Sequence[str], fraction: float = 0.1) -> frozenset[str]:
    """Reserve validation separately within the original train split."""
    return salted_pool_ids(
        pool_ids,
        round(fraction * len(pool_ids)),
        salt="mtg-525-deck-completer-validation-v1",
    )


def reveal(deck: Mapping[str, int], rng: np.random.Generator) -> tuple[str, ...]:
    """Shuffle physical copies so every prefix is a uniform reveal."""
    cards = [name for name, count in sorted(deck.items()) for _ in range(count)]
    rng.shuffle(cards)
    return tuple(cards)


def reveal_at(cards: Sequence[str], known: int) -> DeckReveal:
    """Split a single shuffle into a fixed-size reveal and its held-out counts."""
    if not 0 <= known <= len(cards):
        raise ValueError("known card count must fit the deck")
    return DeckReveal(
        MappingProxyType(dict(Counter(cards[:known]))),
        MappingProxyType(dict(Counter(cards[known:]))),
    )
