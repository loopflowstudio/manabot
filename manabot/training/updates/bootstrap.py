"""Ordered critic predictions with bounded bootstrap preparation lifetimes.

Both learning rules use this path; only small predictions survive each chunk.
The caller owns the no-gradient scope and the learner owns forward precision.
"""

from __future__ import annotations

import torch
from torch import Tensor

from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy


def bootstrap_predictions(
    learner: Learner[ActorCritic | ScenePolicy],
    admitted: AdmittedRollout,
    policy: ActorCritic | ScenePolicy,
) -> Tensor:
    """Preserve trajectory order; only raw critic predictions survive each chunk."""
    if not len(admitted.batch.next_done):
        width = 3 if policy.config.value_kind == "categorical_wdl" else 1
        return torch.empty((0, width), dtype=torch.float32, device=learner.device)
    outputs: list[Tensor] = []
    size = learner.bootstrap_rows or len(admitted.batch.next_done)
    for obs in admitted.next_observations(learner.device, size):
        with learner.forward_precision():
            _, values = policy.forward_distribution(obs)
        # Own the small critic output before the next forward can reuse its storage.
        outputs.append(values.detach().to(dtype=torch.float32, copy=True))
        del obs, values
    return torch.cat(outputs)
