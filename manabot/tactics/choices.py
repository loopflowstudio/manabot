"""Resolve authored choices against the live native action list."""

from dataclasses import dataclass

from manabot.tactics.position import (
    AbilityTarget,
    Block,
    CardChoice,
    Choice,
    Decline,
    Mode,
    Pass,
    Pay,
    Scry,
    Side,
    Target,
)
import managym
from managym import ActionEnum as ActionType, ActionSpaceEnum as Space

HERO = 0
VILLAIN = 1

CARD_ACTIONS = {
    "cast": ActionType.PRIORITY_CAST_SPELL,
    "play_land": ActionType.PRIORITY_PLAY_LAND,
    "activate": ActionType.PRIORITY_ACTIVATE_ABILITY,
    "attack": ActionType.DECLARE_ATTACKER,
    "select": ActionType.SELECT_CARD,
    "trigger": ActionType.CHOOSE_TRIGGER,
}


class PositionError(ValueError):
    """An authored root or line cannot be played as specified."""


class ChoiceError(PositionError):
    def __init__(self, message: str, *, ambiguous: bool) -> None:
        super().__init__(message)
        self.ambiguous = ambiguous


@dataclass(frozen=True)
class Subject:
    side: Side
    name: str | None = None


@dataclass(frozen=True)
class PlayedAction:
    seat: int
    turn: int
    step: int
    index: int
    action_type: int
    subjects: tuple[str, ...]
    description: str | None
    declared: bool | None
    mode: int | None


def side(seat: int) -> Side:
    return "hero" if seat == HERO else "villain"


def subjects(obs: managym.Observation) -> dict[int, Subject]:
    owners = {p.id: side(p.player_index) for p in (obs.agent, obs.opponent)}
    by_id = {identity: Subject(owner) for identity, owner in owners.items()}
    for card in (*obs.agent_cards, *obs.opponent_cards):
        by_id[card.id] = Subject(owners[card.owner_id], card.characteristics.name)
    for perm in (*obs.agent_permanents, *obs.opponent_permanents):
        subject = Subject(owners[perm.controller_id], perm.characteristics.name)
        by_id[perm.id] = subject
        if perm.object_id is not None:
            by_id[perm.object_id] = subject
    for spell in obs.stack_objects:
        if spell.characteristics is None:
            continue
        subject = Subject(owners[spell.controller_id], spell.characteristics.name)
        by_id[spell.stack_object_id] = subject
        if spell.object_id is not None:
            by_id[spell.object_id] = subject
    return by_id


def matches(
    choice: Choice, action: managym.Action, focus: list[Subject | None], space: Space
) -> bool:
    kind = action.action_type
    first = focus[0] if focus else None
    card = first.name if first is not None else None
    if isinstance(choice, CardChoice):
        if choice.kind == "discard":
            return card == choice.card and (
                kind == ActionType.LEARN_DISCARD
                or (space == Space.DISCARD and kind == ActionType.SELECT_CARD)
            )
        return (
            kind == CARD_ACTIONS[choice.kind]
            and card == choice.card
            and (choice.kind != "attack" or action.declared is True)
        )
    if isinstance(choice, (Target, AbilityTarget)):
        return kind == ActionType.CHOOSE_TARGET and first == Subject(
            choice.side, choice.card
        )
    if isinstance(choice, Block):
        return (
            kind == ActionType.DECLARE_BLOCKER
            and action.declared is True
            and card == choice.card
            and len(focus) == 2
            and focus[1] is not None
            and focus[1].name == choice.attacker
        )
    if isinstance(choice, Decline):
        return (kind == ActionType.DECLINE_CHOICE or action.declared is False) and (
            choice.card is None or card == choice.card
        )
    if isinstance(choice, Pass):
        return kind == ActionType.PRIORITY_PASS_PRIORITY
    if isinstance(choice, Mode):
        return kind == ActionType.CHOOSE_MODE and action.mode_index == choice.mode
    if isinstance(choice, Pay):
        if choice.card is None:
            return kind == ActionType.PAY_COST
        return kind == ActionType.TAP_FOR_COST and card == choice.card
    assert isinstance(choice, Scry)
    return kind == (
        ActionType.SCRY_KEEP if choice.to == "keep" else ActionType.SCRY_BOTTOM
    )


def action_evidence(
    obs: managym.Observation,
    index: int,
    action: managym.Action,
    by_id: dict[int, Subject],
) -> PlayedAction:
    labels = tuple(
        f"{subject.side}/{subject.name}" if subject.name else subject.side
        for identity in action.focus
        if (subject := by_id.get(identity)) is not None
    )
    return PlayedAction(
        obs.agent.player_index,
        obs.turn.turn_number,
        int(obs.turn.step),
        index,
        int(action.action_type),
        labels,
        action.description,
        action.declared,
        action.mode_index,
    )


def ability_subjects(
    obs: managym.Observation, by_id: dict[int, Subject]
) -> dict[int, Subject]:
    """Name abilities that point to a visible source permanent."""
    controllers = {
        obs.agent.id: side(obs.agent.player_index),
        obs.opponent.id: side(obs.opponent.player_index),
    }
    abilities: dict[int, Subject] = {}
    for entry in obs.stack_objects:
        source_id = entry.source_permanent_id
        if (
            entry.kind != managym.StackObjectKindEnum.SPELL
            and source_id is not None
            and (source := by_id.get(source_id)) is not None
        ):
            abilities[entry.stack_object_id] = Subject(
                controllers[entry.controller_id], source.name
            )
    return abilities


def resolve_choice(obs: managym.Observation, choice: Choice) -> int:
    """Resolve to a unique offer, or report the offered actions in native order."""
    by_id = subjects(obs)
    space = obs.action_space
    actions = space.actions
    kind = space.action_space_type
    focus = ability_subjects(obs, by_id) if isinstance(choice, AbilityTarget) else by_id
    indexes = [
        i
        for i, action in enumerate(actions)
        if matches(
            choice,
            action,
            [focus.get(identity) for identity in action.focus],
            kind,
        )
    ]
    index = (
        choice.index
        if isinstance(choice, (CardChoice, Target, AbilityTarget, Block, Pay))
        else None
    )
    if index is not None and index < len(indexes):
        return indexes[index]
    if index is None and len(indexes) == 1:
        return indexes[0]
    offered = [
        action_evidence(obs, i, action, by_id) for i, action in enumerate(actions)
    ]
    raise ChoiceError(
        f"{choice.model_dump_json(exclude_none=True)} resolved to {indexes}; "
        f"offered actions: {offered}",
        ambiguous=index is None and len(indexes) > 1,
    )
