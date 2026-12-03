"""Match settings shared by seats whose policies may read different inputs."""

from manabot.env.observation import ObservationSpace, shared_space
from manabot.scene.rows import SceneSpace

type PolicySpace = ObservationSpace | SceneSpace


def require_search_space(space: PolicySpace) -> ObservationSpace:
    if isinstance(space, SceneSpace):
        raise ValueError("Search does not support Scene checkpoints")
    return space


def game_space(*spaces: PolicySpace, seat_mana: bool) -> ObservationSpace:
    """Select shared action settings and the row budgets required by v11 seats.

    The returned space also supplies the existing replay metadata. Scene's
    viewer projection uses its own layout and applies only the action budget.
    """
    if not spaces:
        return ObservationSpace()
    first = spaces[0].config
    fields = ("max_actions", "action_overflow", "decision_memory_include_own")
    if seat_mana:
        fields += ("mana_payment", "mana_floats")
    for space in spaces[1:]:
        for field in fields:
            if getattr(space.config, field) != getattr(first, field):
                raise ValueError(
                    f"players have different observation layouts ({field})"
                )
    v11 = [space for space in spaces if isinstance(space, ObservationSpace)]
    if v11:
        return shared_space(*v11, seat_mana=seat_mana)
    return ObservationSpace(first)
