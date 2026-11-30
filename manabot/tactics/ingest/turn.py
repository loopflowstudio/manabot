"""Source evidence for one turn, retained even when a position cannot be built."""

from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from manabot.infra.identity import StrictModel
from manabot.tactics.position import Line, Position

GapKind = Literal[
    "missing_card", "missing_mechanic", "injection", "ambiguous", "source"
]


class Gap(StrictModel):
    kind: GapKind
    detail: str
    blocking: bool = False


class Provenance(StrictModel):
    source: Literal["17lands", "coverage"]
    locator: str
    retrieved: str
    extractor: str
    source_sha256: str
    model_id: str | None = None
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None


class Board(StrictModel):
    life: int | None = None
    hand: tuple[str, ...] = ()
    hand_count: NonNegativeInt | None = None
    lands: tuple[str, ...] = ()
    creatures: tuple[str, ...] = ()
    noncreatures: tuple[str, ...] = ()


class Ability(StrictModel):
    arena_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    text: str | None = None


class Recorded(StrictModel):
    lands: tuple[str, ...] = ()
    casts: tuple[str, ...] = ()
    abilities: tuple[Ability, ...] = ()
    attackers: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    opponent_casts: tuple[str, ...] = ()
    opponent_abilities: tuple[Ability, ...] = ()
    damage: int | None = None
    eot_life: int | None = None


class CoverageEvidence(StrictModel):
    game: PositiveInt
    hero: str
    villain: str
    excerpt: str
    decklists: str | None = None


class ExtractedTurn(StrictModel):
    key: str
    provenance: Provenance
    turn: int | None = None
    limited_set: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    hero: Board
    villain: Board
    hero_deck: dict[str, int]
    villain_deck: dict[str, int]
    recorded: Recorded
    previous_attacks: tuple[str, ...] = ()
    previous_mana_spent: NonNegativeInt | None = None
    coverage: CoverageEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    gaps: tuple[Gap, ...] = ()


class ResponseCheck(StrictModel):
    outcome: Literal["forced", "refuted", "incomplete"]
    terminal_branches: NonNegativeInt


class Diagnostics(StrictModel):
    responses: ResponseCheck | None = None
    random_wins: int | None = None
    random_trials: int | None = None
    random_rate: float | None = None
    heuristic_solved: bool | None = None


class Verification(StrictModel):
    key: str
    status: Literal["rejected", "replay_inconsistent", "replay_consistent", "verified"]
    reason: str | None = None
    message: str | None = None
    gaps: tuple[Gap, ...] = ()
    seed: int | None = None
    pro_line: Line | None = None
    tested_move: NonNegativeInt | None = None
    prelude_length: NonNegativeInt | None = None
    trap_lines: tuple[Line, ...] = ()
    position: Position | None = None
    diagnostics: Diagnostics = Diagnostics()
