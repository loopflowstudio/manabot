"""Format construction rules (`managym/src/format/`), separate from the cards a
build draws from. A native submodule: reach it as ``managym.format``.

Array forms read and return NumPy arrays over the card axis: index ``i`` is
``card_def_id`` ``i``, with ``CARD_DEFINITION_COUNT`` entries."""

from collections.abc import Sequence

import numpy as np

from . import CardPool, Deck, DeckIssue

class BoosterCollation:
    """One set's Play Booster: realistic seeded packs and sealed pools.

    Foils are ordinary cards. A set with cards not yet authored is absent from
    ``sets()`` and ``of_set`` raises ``ValueError`` naming them."""
    @staticmethod
    def sets() -> list[str]:
        """Set codes ``of_set`` opens: those with every card authored."""
    @staticmethod
    def of_set(set_code: str, *, arena: bool = False) -> BoosterCollation:
        """The paper Play Booster (Arena's with ``arena=True``) of a complete set."""
    @property
    def set(self) -> str: ...
    @property
    def arena(self) -> bool: ...
    @property
    def pack_size(self) -> int: ...
    @property
    def cards(self) -> np.ndarray:
        """Cards a pack can hold, bool ``[cards]``."""
    def open_packs(self, seed: int, count: int) -> list[CardPool]:
        """Packs ``0..count`` of ``seed``; pack ``i`` depends on ``(seed, i)`` only,
        so a draft is ``open_packs(seed, seats * rounds)``."""
    def open_sealed(self, seed: int, packs: int = 6) -> CardPool:
        """Packs ``0..packs`` of ``seed`` merged into one pool."""

class Limited:
    """Limited rules: at least 40 main-deck cards, basics free, no copy limit.

    Pass ``cards`` for set-level Limited (no pool required). Unscoped
    ``Limited()`` requires ``pools=`` for ``available`` and ``legal``, and
    ``pool=`` for ``issues``. Its ``cards`` and ``unlimited`` contain all
    world-eligible cards. For GPU masks over a pool, use ``basics`` as the
    exemption from pool counts."""
    def __init__(self, cards: Sequence[str] | None = None) -> None: ...
    @staticmethod
    def of_boosters(sets: Sequence[str]) -> Limited:
        """Set-level Limited over the supported cards in these booster pools."""
    @property
    def cards(self) -> np.ndarray:
        """Legal cards, bool ``[cards]``."""
    @property
    def unlimited(self) -> np.ndarray:
        """Legal cards with no format copy limit, bool ``[cards]``."""
    @property
    def basics(self) -> np.ndarray:
        """The basic land station: supported non-snow basic lands with a basic land
        type, unlimited by any pool (MTR 7.3), bool ``[cards]``. Wastes comes from the pool."""
    @property
    def min_cards(self) -> int: ...
    @property
    def max_copies(self) -> None: ...
    @property
    def max_sideboard(self) -> None: ...
    def build(self, pool: CardPool, max_cards: int = 60) -> LimitedBuild: ...
    def issues(
        self,
        deck: Deck | dict[str, int],
        *,
        pool: CardPool | None = None,
    ) -> list[DeckIssue]:
        """Check ``issues(deck, *, pool=None)``."""
    def available(
        self,
        decks: np.ndarray,
        max_cards: int | None = None,
        *,
        pools: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copies still addable (int32 ``[n, cards]``) and ``can_stop`` (bool ``[n]``).

        Offers are bounded by slots left. Raises ``ValueError`` naming the row
        for a deck no build could reach."""
    def legal(
        self,
        decks: np.ndarray,
        *,
        pools: np.ndarray | None = None,
    ) -> np.ndarray:
        """Check ``legal(decks, *, pools=None)`` (bool ``[n]``)."""
    @staticmethod
    def basic_cards() -> list[str]: ...

class LimitedBuild:
    """One deck being built from one pool; each selection commits."""
    def select(self, card: str) -> None: ...
    @property
    def available(self) -> dict[str, int]:
        """Each card that can still be selected, with its remaining copies."""
    @property
    def can_stop(self) -> bool: ...
    @property
    def deck(self) -> dict[str, int]: ...

class Constructed:
    """Fixed card list with a minimum main-deck size and copy limits.

    ``include_basics=False`` forbids basics, including those listed in ``cards``."""
    def __init__(
        self,
        cards: Sequence[str],
        *,
        min_cards: int = 60,
        max_copies: int = 4,
        max_sideboard: int | None = 15,
        unlimited: Sequence[str] = (),
        include_basics: bool = True,
    ) -> None: ...
    @staticmethod
    def of_sets(
        sets: Sequence[str],
        *,
        min_cards: int = 60,
        max_copies: int = 4,
        max_sideboard: int | None = 15,
        unlimited: Sequence[str] = (),
        include_basics: bool = True,
    ) -> Constructed:
        """Constructed over the supported printings in these set codes."""
    @property
    def cards(self) -> np.ndarray:
        """Legal cards, bool ``[cards]``."""
    @property
    def unlimited(self) -> np.ndarray:
        """Legal cards with no copy limit, including printed exceptions, bool ``[cards]``."""
    @property
    def basics(self) -> np.ndarray:
        """Basic lands ``include_basics`` admits: supported non-snow basic lands with a
        basic land type, bool ``[cards]``. List Wastes in ``cards`` to admit it."""
    @property
    def min_cards(self) -> int: ...
    @property
    def max_copies(self) -> int:
        """Default copy limit for legal cards without an exception."""
    @property
    def max_sideboard(self) -> int | None: ...
    def available(
        self, decks: np.ndarray, max_cards: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copies still addable (int32 ``[n, cards]``) and ``can_stop`` (bool ``[n]``)."""
    def legal(self, decks: np.ndarray) -> np.ndarray:
        """Whether each main deck is legal, with no build cap (bool ``[n]``)."""
    def issues(self, deck: Deck | dict[str, int]) -> list[DeckIssue]: ...
    @staticmethod
    def basic_cards() -> list[str]: ...
