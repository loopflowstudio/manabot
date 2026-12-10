"""Viewer-safe decision groups for selective search and attribution."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import managym
from managym.enums import (
    ActionEnum as Action,
    ActionSpaceEnum as Space,
    PhaseEnum as Phase,
    StepEnum as Step,
)

type TurnPhase = Literal["mulligan", "early", "mid", "late"]
type DecisionKind = Literal[
    "combat",
    "stack_response",
    "main_sequencing",
    "targeting_modes",
    "mana_payment",
    "mulligan_other",
]

# Viewer continuation codes from managym/src/agent/continuation.rs.
ANNOUNCEMENT, OBLIGATION, PLACING_TRIGGER, TRIGGER_PLACEMENT, OPENING = 4, 6, 8, 9, 15
MANA_UPFRONT, MANA_CHOICE, MANA_SPEND, ASSIGN_COMBAT_DAMAGE = 2, 3, 31, 32
OPENING_DECISIONS = (1, 4, 5)  # Keep or mulligan, bottom, entry.


@dataclass(frozen=True)
class DecisionBucket:
    turn_number: int
    full_turn: int
    turn_phase: TurnPhase
    decision_kind: DecisionKind
    phase: str
    step: str
    action_space_type: str
    stack_size: int
    retained_offers: int
    max_prior: float | None


def classify_decision(
    obs: managym.Observation,
    *,
    retained_offers: int | None = None,
    max_prior: float | None = None,
) -> DecisionBucket:
    turn = obs.turn.turn_number
    full_turn = (turn + 1) // 2
    turn_phase: TurnPhase = (
        "mulligan"
        if turn == 0
        else "early"
        if full_turn <= 3
        else "mid"
        if full_turn <= 6
        else "late"
    )
    phase = Phase(int(obs.turn.phase))
    step = Step(int(obs.turn.step))
    space = Space(int(obs.action_space.action_space_type))
    actions = obs.action_space.actions
    stack_size = len(obs.stack_objects)
    kind = decision_kind(obs, space, phase, actions, stack_size)
    return DecisionBucket(
        turn,
        full_turn,
        turn_phase,
        kind,
        phase.name.lower(),
        step.name.lower(),
        space.name.lower(),
        stack_size,
        len(actions) if retained_offers is None else retained_offers,
        max_prior,
    )


def decision_kind(
    obs: managym.Observation,
    space: Space,
    phase: Phase,
    actions: list[managym.Action],
    stack_size: int,
) -> DecisionKind:
    frames = obs.continuation
    if obs.turn.turn_number == 0 or any(
        f.kind == OPENING
        and f.controller == obs.agent.player_index
        and f.decision in OPENING_DECISIONS
        for f in frames
    ):
        return "mulligan_other"
    current = next(
        (
            f
            for f in reversed(frames)
            if f.kind in (ANNOUNCEMENT, OBLIGATION, TRIGGER_PLACEMENT, PLACING_TRIGGER)
        ),
        None,
    )
    obligation = (
        current.decision if current is not None and current.kind == OBLIGATION else None
    )
    if any(a.announces_x or a.division_amount is not None for a in actions):
        return "targeting_modes"
    if (
        space == Space.WATERBEND
        or any(
            a.pays_directly or int(a.action_type) == Action.TAP_FOR_COST
            for a in actions
        )
        or (actions and all(a.is_mana_ability for a in actions))
        or (space == Space.LOOK_AND_SELECT and obligation == MANA_UPFRONT)
        or obligation == MANA_SPEND
        or (
            obligation == MANA_CHOICE
            and (
                # An output selected during a payment has an announcement or
                # resumes an obligation. A deliberate priority float has neither.
                any(f.kind == ANNOUNCEMENT for f in frames)
                or (
                    current.parent is not None
                    and frames[current.parent].kind == OBLIGATION
                )
            )
        )
    ):
        return "mana_payment"
    if (
        space in (Space.DECLARE_ATTACKER, Space.DECLARE_BLOCKER)
        or obligation == ASSIGN_COMBAT_DAMAGE
    ):
        return "combat"
    if space in (Space.CHOOSE_TARGET, Space.MODAL, Space.ORDER_TRIGGERS):
        return "targeting_modes"
    if space == Space.PRIORITY:
        if stack_size:
            return "stack_response"
        if phase == Phase.COMBAT:
            return "combat"
        if phase in (Phase.PRECOMBAT_MAIN, Phase.POSTCOMBAT_MAIN):
            return "main_sequencing"
    return "mulligan_other"


type SearchGate = Callable[[DecisionBucket], bool]
SEARCH_GATES: dict[str, SearchGate] = {
    "all": lambda _: True,
    "combat_and_stack": lambda b: b.decision_kind in ("combat", "stack_response"),
    "t4_plus": lambda b: b.full_turn >= 4,
    "contested_or_wide": lambda b: (
        b.retained_offers >= 5 or (b.max_prior is not None and b.max_prior < 0.98)
    ),
    "no_mana_payment": lambda b: b.decision_kind != "mana_payment",
    "main_sequencing_only": lambda b: b.decision_kind == "main_sequencing",
}
