"""A heuristic control that reserves an Island and another basic for Quench."""

from collections.abc import Callable

import managym
from managym.enums import ActionEnum, ActionSpaceEnum, ZoneEnum

QUENCH = "It'll Quench Ya!"
BASICS = frozenset(("Plains", "Island", "Swamp", "Mountain", "Forest"))


def planted_choice(
    obs: managym.Observation, choose: Callable[[managym.Observation], int]
) -> int:
    """Conservatively skip other mana spends once the reserve is available."""
    choice = choose(obs)
    if int(obs.action_space.action_space_type) != ActionSpaceEnum.PRIORITY or not any(
        int(card.zone) == ZoneEnum.HAND and card.characteristics.name == QUENCH
        for card in obs.agent_cards
    ):
        return choice
    ready = [
        land.characteristics.name
        for land in obs.agent_permanents
        if not land.tapped
        and not land.abilities_lost
        and land.characteristics.name in BASICS
        and land.characteristics.card_types.is_land
    ]
    actions = obs.action_space.actions[:64]
    cards = {card.id: card.characteristics.name for card in obs.agent_cards}
    for index, action in enumerate(actions):
        if (
            int(action.action_type) == ActionEnum.PRIORITY_PLAY_LAND
            and action.focus
            and cards.get(action.focus[0]) == "Island"
            and "Island" not in ready
        ):
            return index
    if len(ready) < 2 or "Island" not in ready:
        return choice
    if int(actions[choice].action_type) == ActionEnum.PRIORITY_PLAY_LAND:
        return choice
    if obs.stack_objects and all(
        item.controller_id == obs.opponent.id for item in obs.stack_objects
    ):
        for index, action in enumerate(actions):
            if (
                int(action.action_type) == ActionEnum.PRIORITY_CAST_SPELL
                and action.focus
                and cards.get(action.focus[0]) == QUENCH
            ):
                return index
    return next(
        index
        for index, action in enumerate(actions)
        if int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
    )
