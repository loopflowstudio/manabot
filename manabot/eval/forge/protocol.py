"""Typed NDJSON boundary between the Forge referee and a local policy seat."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter

MAX_LINE = 4 * 1024 * 1024
DEFAULT_GAME_SECONDS = 120  # The wire default for direct bridge callers.
MAX_GAME_SECONDS = 3600
SeatId = Literal[0, 1]
ForgeMC = Literal["off", "on", "max"]


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Hello(Wire):
    type: Literal["hello"]
    version: Literal[1]
    token: str


class DeckCard(Wire):
    name: str
    count: PositiveInt


class GameRequest(Wire):
    type: Literal["game"] = "game"
    seed: Annotated[int, Field(ge=-(2**63), lt=2**63)]
    seat: SeatId
    decks: tuple[list[DeckCard], list[DeckCard]]
    forge_mc: ForgeMC = "off"
    game_timeout_seconds: Annotated[int, Field(ge=1, le=MAX_GAME_SECONDS)] = (
        DEFAULT_GAME_SECONDS
    )


class Ref(Wire):
    kind: Literal["card", "player", "stack"]
    id: int


class Card(Wire):
    id: int
    name: str | None
    owner: SeatId
    controller: SeatId
    zone: Literal["Hand", "Battlefield", "Graveyard", "Exile", "Stack", "Command"]
    token: bool
    face_down: bool
    tapped: bool
    summoning_sick: bool
    damage: int
    counters: dict[str, int]
    attached_to: Ref | None
    power: int | None
    toughness: int | None
    color_mask: int
    types: str
    keywords: list[str]
    entered_this_turn: bool
    attacked_this_turn: bool
    dealt_damage_this_turn: bool
    dealt_combat_damage_this_turn: bool


class Seat(Wire):
    id: SeatId
    life: int
    poison: int
    hand_size: int
    library_size: int
    lands_played: int
    mana_pool: list[int]
    cards_drawn: int
    spells_cast: int
    life_gained: int
    life_lost: int


class StackItem(Wire):
    id: int
    kind: Literal["spell", "trigger", "ability"]
    controller: SeatId | None
    source: Ref | None
    targets: list[Ref]
    kicked: bool
    x: int | None
    chosen_mode_count: int


class Attack(Wire):
    attacker: Ref
    defender: Ref
    blockers: list[Ref]
    blocked: bool


class ExternalPosition(Wire):
    viewer: SeatId
    turn: int
    phase: str | None
    active_player: SeatId | None
    priority_player: SeatId | None
    seats: list[Seat]
    cards: list[Card]
    stack: list[StackItem]
    combat: list[Attack]


class Option(Wire):
    kind: Literal["land", "spell", "ability", "card", "assign", "first_player"]
    source: Ref | None
    target: Ref | None
    name: str | None
    targets: list[Ref]


class Decision(Wire):
    type: Literal["decision"]
    method: str
    position: ExternalPosition
    options: list[Option]
    min: int
    max: int


class Reply(Wire):
    type: Literal["reply"] = "reply"
    action: Literal["play", "pass", "fallback", "keep", "mulligan", "select"]
    choices: list[int] = Field(default_factory=list)
    targets: list[Ref] = Field(default_factory=list)
    reason: str | None = None


class Fallback(Wire):
    method: str
    card: str | None
    phase: str | None
    reason: str


class Result(Wire):
    type: Literal["result"]
    outcome: Literal["win", "loss", "draw", "timeout_draw"]
    turns: int
    bridged_decisions: int
    auto_pass_no_options: int
    fallbacks: list[Fallback]
    translation_errors: int
    opening_deal_mirrored: bool | None


EVENT = TypeAdapter(Annotated[Decision | Result, Field(discriminator="type")])
