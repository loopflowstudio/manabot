"""The authored facts of a tactics position and its one-decision choices."""

from collections import Counter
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


class PermanentSetup(StrictModel):
    name: str
    tapped: bool = False
    counters: dict[str, PositiveInt] = Field(default_factory=dict)
    damage: NonNegativeInt = 0


class SeatSetup(StrictModel):
    hand: tuple[str, ...] = ()
    battlefield: tuple[PermanentSetup, ...] = ()
    life: PositiveInt = 20


class Setup(StrictModel):
    hero: SeatSetup
    villain: SeatSetup


class Decks(StrictModel):
    hero: dict[str, PositiveInt]
    villain: dict[str, PositiveInt]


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
    villain_hands: tuple[Hand, ...] | None = None
    """`playing_around` only: the hidden villain hands, one world each.

    The hands have one size and differ as multisets, so the hero's view of
    the root is the same in every world.
    """

    @property
    def key(self) -> str:
        return f"{self.category}/{self.name}"

    @model_validator(mode="after")
    def check_lines(self) -> Self:
        if self.tactic_steps > len(self.win):
            raise ValueError("win must cover the tested tactic steps")
        if any(not line for line in (*self.allow_prefixes, *self.traps)):
            raise ValueError("each prefix and trap needs at least one choice")
        hands = self.villain_hands
        if (hands is not None) != (self.category == "playing_around"):
            raise ValueError(
                "villain_hands is required on playing_around and only there"
            )
        if hands is not None:
            if len(hands) < 2 or len({len(hand) for hand in hands}) != 1:
                raise ValueError("villain_hands needs two or more hands of one size")
            if not hands[0]:
                raise ValueError("villain_hands cannot be empty hands")
            if len({tuple(sorted(hand)) for hand in hands}) != len(hands):
                raise ValueError("villain_hands repeats a hand")
        return self

    @property
    def worlds(self) -> tuple[Hand, ...]:
        """The villain hand dealt in each world; public positions have one, empty."""
        return self.villain_hands if self.villain_hands is not None else ((),)

    def hand_union(self) -> Counter[str]:
        """Each card's largest count in one world's hand: the copies the deck needs."""
        union: Counter[str] = Counter()
        for hand in self.worlds:
            union |= Counter(hand)
        return union


def read_position(path: Path) -> Position:
    return Position.model_validate_json(path.read_bytes())
