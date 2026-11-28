"""Format construction rules (`managym/src/format/`), separate from the cards a
build draws from. A native submodule: reach it as ``managym.format``.

Array forms read and return NumPy arrays over the card axis: index ``i`` is
``card_def_id`` ``i``, with ``CARD_DEFINITION_COUNT`` entries."""

from collections.abc import Sequence

import numpy as np

from . import CardPool, Deck, DeckIssue

class Limited:
    """Limited rules: at least 40 cards, non-basics within pool counts, basics free."""
    def __init__(self) -> None: ...
    def build(self, pool: CardPool, max_cards: int = 60) -> LimitedBuild: ...
    def issues(
        self, pool: CardPool, deck: Deck | dict[str, int]
    ) -> list[DeckIssue]: ...
    def available(
        self, pools: np.ndarray, decks: np.ndarray, max_cards: int = 60
    ) -> tuple[np.ndarray, np.ndarray]:
        """Copies still addable (int32 ``[n, cards]``) and ``can_stop`` (bool ``[n]``).

        Raises ``ValueError`` naming the row for a deck no build could reach."""
    def legal(self, pools: np.ndarray, decks: np.ndarray) -> np.ndarray:
        """Whether each deck passes the rules, with no cap (bool ``[n]``)."""
    @property
    def min_cards(self) -> int: ...
    @property
    def basics(self) -> np.ndarray:
        """Cards a pool does not limit, bool ``[cards]``."""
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
    """Fixed card list with a minimum main-deck size and copy limits."""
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
    def max_copies(self) -> int | None: ...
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

class SetLimited:
    """Limited legality over a fixed card list when the pool is unknown."""
    def __init__(self, cards: Sequence[str]) -> None: ...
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
    def max_copies(self) -> int | None: ...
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
