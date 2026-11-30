"""Read visible spell and pass offers for constructed learning controls and probes."""

import managym


def cast_offers(raw: managym.Observation) -> dict[int, str]:
    """Map legal cast action indices to their visible card names."""
    names = {
        card.id: card.characteristics.name
        for card in (*raw.agent_cards, *raw.opponent_cards)
    }
    return {
        i: names[action.focus[0]]
        for i, action in enumerate(raw.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
        and action.focus
        and action.focus[0] in names
    }


def pass_index(raw: managym.Observation) -> int:
    actions = raw.action_space.actions
    for index, action in enumerate(actions):
        if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY:
            return index
    return len(actions) - 1
