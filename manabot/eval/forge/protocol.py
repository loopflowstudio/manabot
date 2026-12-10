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


class Announced(Wire):
    target_groups: list[list[Ref]] = Field(default_factory=list)
    kicked: bool = False
    x: int | None = None
    modes: list[int] = Field(default_factory=list)


class TargetGroup(Wire):
    min: int
    max: int
    candidates: list[Ref]


class ActivationCost(Wire):
    mana: str
    tap: bool
    crew: PositiveInt | None = None


class AbilityRef(Wire):
    kind: Literal["trigger", "ability"]
    printed: bool
    trigger_mode: str | None
    cost: ActivationCost | None
    target_group_count: int


class StackItem(Wire):
    id: int
    kind: Literal["spell", "trigger", "ability"]
    controller: SeatId | None
    source: Ref | None
    announced: Announced
    ability: AbilityRef | None = None


class PendingTrigger(Wire):
    source: Ref | None
    ability: AbilityRef
    target_groups: list[TargetGroup]
    mode_count: int | None


class TriggerPlay(Wire):
    index: int
    announced: Announced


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
    resolving: StackItem | None
    combat: list[Attack]
    pending_triggers: list[PendingTrigger] = Field(default_factory=list)


class Option(Wire):
    kind: Literal["land", "spell", "ability", "card", "assign", "first_player"]
    source: Ref | None
    target: Ref | None
    name: str | None
    target_groups: list[TargetGroup]
    ability: AbilityRef | None = None
    cast_route: Literal["hand", "flashback", "unsupported"] | None = None


class TriggerConfirmation(Wire):
    mana: str | None


class Decision(Wire):
    type: Literal["decision"]
    method: str
    position: ExternalPosition
    options: list[Option]
    min: int
    max: int
    trigger_confirmation: TriggerConfirmation | None = None


class Reply(Wire):
    type: Literal["reply"] = "reply"
    action: Literal[
        "play", "pass", "fallback", "keep", "mulligan", "select", "place_triggers"
    ]
    choices: list[int] = Field(default_factory=list)
    announced: Announced | None = None
    triggers: list[TriggerPlay] = Field(default_factory=list)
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
    delegated_payments: int
    opening_deal_mirrored: bool | None
    opening: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None


EVENT = TypeAdapter(Annotated[Decision | Result, Field(discriminator="type")])
