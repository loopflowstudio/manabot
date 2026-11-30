"""Inspect named actions and permanents in a native observation."""

import managym


def card_name(raw: managym.Observation, object_id: int) -> str | None:
    """Name of the card with observation ObjectId `object_id`, if visible."""

    for card in raw.agent_cards:
        if int(card.id) == object_id:
            return str(card.characteristics.name)
    for card in raw.opponent_cards:
        if int(card.id) == object_id:
            return str(card.characteristics.name)
    return None


def battlefield_permanents(
    raw: managym.Observation, side: str
) -> list[managym.Permanent]:
    """Each permanent owns its effective characteristics and current state."""
    return raw.agent_permanents if side == "agent" else raw.opponent_permanents


def action_casts(raw: managym.Observation, index: int) -> str | None:
    """If action `index` casts a spell, the spell's name (else None)."""

    action = raw.action_space.actions[index]
    if (
        int(action.action_type) != int(managym.ActionEnum.PRIORITY_CAST_SPELL)
        or not action.focus
    ):
        return None
    return card_name(raw, int(action.focus[0]))


def find_cast_action(raw: managym.Observation, name: str) -> int | None:
    for index in range(len(raw.action_space.actions)):
        if action_casts(raw, index) == name:
            return index
    return None


def pass_index(raw: managym.Observation) -> int:
    actions = raw.action_space.actions
    for index, action in enumerate(actions):
        if int(action.action_type) == int(managym.ActionEnum.PRIORITY_PASS_PRIORITY):
            return index
    return len(actions) - 1
