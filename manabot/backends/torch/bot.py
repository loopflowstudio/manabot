"""One viewer observation through a loaded baseline, retaining all legal scores."""

import torch
from typing_extensions import deprecated

from manabot.backends.torch.policy import PolicyInference
from manabot.env.observation import ObservationSpace
from manabot.infra.config import V11_REMOVAL
import managym
from managym.policy import encode_policy_observations

__all__ = [
    "evaluate_observation",
]


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def evaluate_observation(
    scope: PolicyInference, space: ObservationSpace, observation: managym.Observation
) -> tuple[tuple[float, ...], float]:
    """Return legal-action probabilities and the acting viewer's value.

    The open scope caches the card-program table across observations.
    """
    obs_input = encode_policy_observations(
        [observation], space.layout, space.config.action_overflow
    )
    (count,) = obs_input.action_counts
    with torch.no_grad():
        logits, value = scope.agent(scope.prepare(obs_input))
        probabilities = tuple(torch.softmax(logits, dim=-1)[0, :count].tolist())
    return probabilities, float(value.item())
