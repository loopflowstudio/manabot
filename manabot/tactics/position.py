"""The authored facts of a tactics position and its one-decision choices."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from manabot.infra.identity import StrictModel

Side = Literal["hero", "villain"]
Continuation = Literal["pass", "heuristic"]
Family = Literal[
    "combat_math",
    "lethal",
    "holding_instants",
    "sequencing",
    "blocking",
    "resource_timing",
]


class CardChoice(StrictModel):
    kind: Literal["cast", "play_land", "activate", "attack", "select", "discard"]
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
    CardChoice | Target | Block | Decline | Pass | Mode | Pay | Scry,
    Field(discriminator="kind"),
]
Line = tuple[Choice, ...]


class TurnGoal(StrictModel):
    kind: Literal["win_by", "alive_at"]
    turn: PositiveInt


class Absent(StrictModel):
    kind: Literal["absent"] = "absent"
    card: str
    side: Side


class LifeAtLeast(StrictModel):
    kind: Literal["life_at_least"] = "life_at_least"
    life: PositiveInt


class And(StrictModel):
    kind: Literal["and"] = "and"
    goals: Annotated[tuple["Goal", ...], Field(min_length=2)]


Goal = Annotated[TurnGoal | Absent | LifeAtLeast | And, Field(discriminator="kind")]
And.model_rebuild()


class PermanentSetup(StrictModel):
    name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # Existing positions retain their serialized shape and admission digest.
    token: str | None = Field(default=None, exclude_if=lambda value: value is None)
    tapped: bool = False
    counters: dict[str, PositiveInt] = Field(default_factory=dict)
    damage: NonNegativeInt = 0

    @model_validator(mode="after")
    def check_definition(self) -> Self:
        if (self.name is None) == (self.token is None):
            raise ValueError("a permanent names either a card or a token key")
        return self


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


class Villain(StrictModel):
    script: Line = ()
    then: Continuation = "heuristic"


class Position(StrictModel):
    name: Annotated[str, Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")]
    family: Family
    note: Annotated[str, Field(min_length=1)]
    limited_set: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decks: Decks
    setup: Setup
    prelude: Line = ()
    villain: Villain = Villain()
    tactic_steps: PositiveInt = 1
    allow_prefixes: tuple[Line, ...] = ()
    win: Annotated[Line, Field(min_length=1)]
    win_then: Continuation = "pass"
    traps: Annotated[tuple[Line, ...], Field(min_length=1)]
    goal: Goal
    horizon_turns: PositiveInt

    @property
    def key(self) -> str:
        return f"{self.family}/{self.name}"

    @model_validator(mode="after")
    def check_lines_and_goal(self) -> Self:
        if self.tactic_steps > len(self.win):
            raise ValueError("win must cover the tested tactic steps")
        if any(not 1 <= len(line) <= self.tactic_steps for line in self.allow_prefixes):
            raise ValueError("allowed prefixes must fit within the tested tactic steps")
        if any(not line for line in self.traps):
            raise ValueError("each trap needs at least one hero choice")
        check_deadline(self.goal, self.horizon_turns)
        return self


def check_deadline(goal: Goal, horizon: int) -> None:
    if isinstance(goal, TurnGoal) and goal.turn > horizon:
        raise ValueError("goal turn exceeds horizon_turns")
    if isinstance(goal, And):
        for part in goal.goals:
            check_deadline(part, horizon)


def checks_board(goal: Goal) -> bool:
    if isinstance(goal, And):
        return any(checks_board(part) for part in goal.goals)
    return isinstance(goal, (Absent, LifeAtLeast))


def read_position(path: Path) -> Position:
    return Position.model_validate_json(path.read_bytes())
