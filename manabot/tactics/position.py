"""The authored facts of a tactics position and its one-decision choices."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from manabot.infra.identity import StrictModel

Side = Literal["hero", "villain"]
Category = Literal[
    "lethal",
    "race",
    "alpha_strike",
    "blocking",
    "combat_tricks",
    "holding_up",
    "threat_assessment",
    "sequencing",
    "mana",
    "stack",
    "playing_around",
]
Subset = Literal["all", "tla", "tla-launch"]


class CardChoice(StrictModel):
    kind: Literal[
        "cast", "play_land", "activate", "attack", "select", "discard", "trigger"
    ]
    card: str
    index: NonNegativeInt | None = None


class Target(StrictModel):
    kind: Literal["target"] = "target"
    side: Side
    card: str | None = None
    player: Literal[True] | None = None
    index: NonNegativeInt | None = None

    @model_validator(mode="after")
    def check_target(self) -> Self:
        if (self.card is None) == (self.player is None):
            raise ValueError("a target names either a card or a player")
        return self


class AbilityTarget(StrictModel):
    kind: Literal["target_ability"] = "target_ability"
    side: Side
    card: str
    index: NonNegativeInt | None = None


class Block(StrictModel):
    kind: Literal["block"] = "block"
    card: str
    attacker: str
    index: NonNegativeInt | None = None


class Decline(StrictModel):
    kind: Literal["decline"] = "decline"
    card: str | None = None


class Pass(StrictModel):
    kind: Literal["pass"] = "pass"


class Mode(StrictModel):
    kind: Literal["mode"] = "mode"
    mode: NonNegativeInt


class Pay(StrictModel):
    kind: Literal["pay"] = "pay"
    card: str | None = None
    index: NonNegativeInt | None = None


class Scry(StrictModel):
    kind: Literal["scry"] = "scry"
    to: Literal["keep", "bottom"]


Choice = Annotated[
    CardChoice | Target | AbilityTarget | Block | Decline | Pass | Mode | Pay | Scry,
    Field(discriminator="kind"),
]
Line = tuple[Choice, ...]
Hand = tuple[str, ...]


class AttachmentTarget(StrictModel):
    side: Side
    card: str
    index: NonNegativeInt = 0


class PermanentSetup(StrictModel):
    name: str
    tapped: bool = False
    ready: bool = True
    controller: Side | None = None
    attached_to: AttachmentTarget | None = None
    counters: dict[str, PositiveInt] = Field(default_factory=dict)
    damage: NonNegativeInt = 0


class TokenSetup(StrictModel):
    key: str
    tapped: bool = False
    ready: bool = True
    counters: dict[str, PositiveInt] = Field(default_factory=dict)
    damage: NonNegativeInt = 0


class SeatSetup(StrictModel):
    hand: tuple[str, ...] = ()
    battlefield: tuple[PermanentSetup, ...] = ()
    graveyard: tuple[str, ...] = ()
    exile: tuple[str, ...] = ()
    tokens: tuple[TokenSetup, ...] = ()
    life: PositiveInt = 20


class Setup(StrictModel):
    hero: SeatSetup
    villain: SeatSetup


class Decks(StrictModel):
    hero: dict[str, PositiveInt]
    villain: dict[str, PositiveInt]


def remaining_cards(deck: dict[str, int], setup: SeatSetup) -> Counter[str]:
    """Copies left after setup, with negative counts for missing setup cards."""
    counts = Counter(deck)
    counts.subtract(setup.hand)
    counts.subtract(perm.name for perm in setup.battlefield)
    counts.subtract(setup.graveyard)
    counts.subtract(setup.exile)
    return counts


def possible_hands(cards: list[tuple[str, int]], size: int) -> Iterator[Hand]:
    """Choose by card name and multiplicity, visiting each distinct hand once."""
    available = sum(count for _, count in cards)
    if not size:
        yield ()
    elif size <= available:
        for i, (name, count) in enumerate(cards):
            available -= count
            # Choose at least one copy here and leave a fillable remainder.
            minimum = max(1, size - available)
            for copies in range(min(count, size), minimum - 1, -1):
                for rest in possible_hands(cards[i + 1 :], size - copies):
                    yield (name,) * copies + rest


class Position(StrictModel):
    name: Annotated[str, Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")]
    category: Category
    note: Annotated[str, Field(min_length=1)]
    decks: Decks
    setup: Setup
    prelude: Line = ()
    tactic_steps: PositiveInt = 1
    allow_prefixes: tuple[Line, ...] = ()
    win: Annotated[Line, Field(min_length=1)]
    traps: Annotated[tuple[Line, ...], Field(min_length=1)]
    win_by: PositiveInt
    """The last turn on which the hero's game win counts; play stops after it."""
    villain_hidden_cards: PositiveInt | None = None
    """`playing_around` only: the number of hidden cards dealt at the tested root."""

    @property
    def key(self) -> str:
        return f"{self.category}/{self.name}"

    @model_validator(mode="after")
    def check_lines(self) -> Self:
        if self.tactic_steps > len(self.win):
            raise ValueError("win must cover the tested tactic steps")
        if any(not line for line in (*self.allow_prefixes, *self.traps)):
            raise ValueError("each prefix and trap needs at least one choice")
        if (self.villain_hidden_cards is not None) != (
            self.category == "playing_around"
        ):
            raise ValueError(
                "villain_hidden_cards is required on playing_around and only there"
            )
        return self

    @property
    def worlds(self) -> tuple[Hand, ...]:
        """The villain hand dealt in each world, empty in the single-world categories."""
        if self.villain_hidden_cards is None:
            return ((),)
        return tuple(
            possible_hands(
                list(self.villain_reserve().items()), self.villain_hidden_cards
            )
        )

    def villain_reserve(self) -> dict[str, int]:
        """Copies to reserve for any root hand, with the most plentiful card first."""
        if self.villain_hidden_cards is None:
            return {}
        remaining = remaining_cards(self.decks.villain, self.setup.villain)
        return {
            name: min(count, self.villain_hidden_cards)
            for name, count in sorted(
                remaining.items(), key=lambda item: (-item[1], item[0])
            )
            if count > 0
        }


def read_position(path: Path) -> Position:
    return Position.model_validate_json(path.read_bytes())
