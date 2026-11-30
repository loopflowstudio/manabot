"""Rao-Blackwellized random-prefix fitting from closed-game hand trajectories."""

from collections.abc import Sequence

import numpy as np
import torch

from manabot.backends.torch.arrays import device_of
from manabot.backends.torch.hand_prediction import OpponentHandPredictor
from manabot.belief.deck_hypothesis import sample_random_prefixes
from manabot.belief.hand_prediction import HandConditions
from manabot.belief.hand_trajectories import HandTrajectoryRoot, observation_rows


def train_steps(
    model: OpponentHandPredictor,
    optimizer: torch.optim.Optimizer,
    roots: Sequence[HandTrajectoryRoot],
    rng: np.random.Generator,
    *,
    steps: int,
    batch_size: int = 16,
    prefixes_per_row: int = 2,
) -> float:
    """Update predictor and optimizer in place. Return mean cross-entropy per draw."""
    if not roots or min(steps, batch_size, prefixes_per_row) < 1:
        raise ValueError("hand training needs roots and positive training sizes")
    device = device_of(model)
    model.train()
    losses = torch.zeros((), device=device)
    for _ in range(steps):
        sampled = [
            roots[i]
            for i in rng.choice(
                len(roots), size=min(batch_size, len(roots)), replace=False
            )
        ]
        rows = observation_rows(
            model.encoder.observation_space, [root.observation for root in sampled]
        )
        prepared = model.prepare(rows)
        labels = np.stack([root.target for root in sampled])
        row_idx, partial, unseen, _ = sample_random_prefixes(
            labels, rng, prefixes_per_row=prefixes_per_row
        )
        conditions = HandConditions.batch([root.conditions for root in sampled])
        counts = torch.as_tensor(
            conditions.features[row_idx], device=device, dtype=torch.float32
        )
        prefix = torch.as_tensor(partial, device=device, dtype=torch.float32)
        remaining = torch.as_tensor(unseen, device=device, dtype=torch.float32)
        indices = torch.as_tensor(row_idx, device=device)
        # Average the log score over every ground-truth next card conditional
        # on the sampled prefix. Gradients flow through both the viewer encoder
        # and the hand head, with no connection to any playing policy.
        optimizer.zero_grad(set_to_none=True)
        logp = model(prepared, counts, prefix, indices)
        safe_logp = torch.where(remaining > 0, logp, 0.0)
        loss = (-(remaining * safe_logp).sum(-1) / remaining.sum(-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses += loss.detach()
    return float(losses.item()) / steps
