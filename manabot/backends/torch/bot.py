"""One viewer observation through a loaded baseline, retaining all legal scores."""

import torch

from manabot.backends.torch.policy import PolicyInference
from manabot.env.observation import ObservationSpace
import managym

__all__ = [
    "evaluate_observation",
]


def evaluate_observation(
    scope: PolicyInference, space: ObservationSpace, observation: managym.Observation
) -> tuple[tuple[float, ...], float]:
    """Return legal-action probabilities and the acting viewer's value.

    The open scope caches the full card-program table once for its unchanged
    policy, so repeated evaluations (Search calls this per rollout ply)
    run only the observation forward instead of re-encoding the catalog.
    """
    count = len(observation.action_space.actions)
    layout = space.layout
    limits = layout.limits
    if count > limits.actions:
        capacities = limits.as_dict()
        capacities["actions"] = count
        layout = managym.ObservationLayout(
            limits=managym.ObservationLimits(**capacities),
            focus_objects=layout.focus_objects,
            policy_history=layout.policy_history,
        )
    obs_input = managym.encode_observation_batch(
        [observation], layout, space.config.action_overflow
    )
    with torch.no_grad():
        logits, value = scope.agent(scope.prepare(obs_input))
        probabilities = tuple(torch.softmax(logits, dim=-1)[0, :count].tolist())
    return probabilities, float(value.item())
