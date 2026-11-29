"""Format construction rules (`managym/src/format/`), separate from the cards a
build draws from. A native submodule: reach it as ``managym.format``.

Array forms read and return NumPy arrays over the card axis: index ``i`` is
``card_def_id`` ``i``, with ``CARD_DEFINITION_COUNT`` entries."""

from collections.abc import Sequence

import numpy as np

from . import CardPool, Deck, DeckIssue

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
        """Basic lands supported by the world (unlimited by any pool), bool ``[cards]``."""
    @property
    def min_cards(self) -> int: ...
    @property
    def max_copies(self) -> None: ...
    @property
    def max_sideboard(self) -> None: ...
    def build(self, pool: CardPool, max_cards: int = 60) -> LimitedBuild: ...
    def issues(
        self,
        entry: Deck | dict[str, int] | CardPool | None = None,
        /,
        deck: Deck | dict[str, int] | None = None,
        *,
        pool: CardPool | None = None,
    ) -> list[DeckIssue]:
        """Check ``issues(deck, *, pool=None)``. Passing the pool first is deprecated."""
    def available(
        self,
        rows: np.ndarray | None = None,
        /,
        decks: np.ndarray | int | None = None,
        max_cards: int | None = None,
        *,
        pools: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copies still addable (int32 ``[n, cards]``) and ``can_stop`` (bool ``[n]``).

        Call as ``available(decks, max_cards=None, *, pools=None)``.
        Passing the pools first is deprecated. Offers are bounded by slots left.
        Raises ``ValueError`` naming the row
        for a deck no build could reach."""
    def legal(
        self,
        rows: np.ndarray | None = None,
        /,
        decks: np.ndarray | None = None,
        *,
        pools: np.ndarray | None = None,
    ) -> np.ndarray:
        """Check ``legal(decks, *, pools=None)`` (bool ``[n]``). Passing the pools first is deprecated."""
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
        """Legal cards with no copy limit, bool ``[cards]``."""
    @property
    def basics(self) -> np.ndarray:
        """Basic lands supported by the world, bool ``[cards]``."""
    @property
    def min_cards(self) -> int: ...
    @property
    def max_copies(self) -> int: ...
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
