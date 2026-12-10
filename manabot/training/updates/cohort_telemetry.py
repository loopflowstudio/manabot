"""Final-epoch loss means split by curriculum cohort.

Per-row losses are summed on the device across execution chunks and
minibatches and read back once. Nothing here touches gradients or generators.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from manabot.training.deck_schedule import COHORTS


@dataclass
class CohortSums:
    """Running sums over one update's rows, changed in place by `add_cohort_rows`.

    `cohorts` holds each batch row's `COHORTS` index (-1 for none);
    `normalized` is `batch_weights`' [rows,2] actor and critic coefficients.
    """

    cohorts: np.ndarray
    normalized: np.ndarray | None
    # [cohorts, 8]; see the column order in `add_cohort_rows`.
    totals: Tensor | None = None


@torch.no_grad()
def add_cohort_rows(
    sums: CohortSums,
    rows: np.ndarray,
    *,
    actor_mask: Tensor,
    policy: Tensor,
    value: Tensor,
    entropy: Tensor,
    collection_kl: Tensor,
) -> None:
    """Add one chunk's per-row losses [B], aligned with batch row indexes [B]."""
    # Sum on the collecting device. MPS has no float64, and the objective may
    # hand back host tensors there, so narrow before moving.
    device = entropy.device
    dtype = torch.float32 if device.type == "mps" else torch.float64

    def place(values: Tensor) -> Tensor:
        return values.to(dtype=dtype).to(device)

    value, entropy, collection_kl, policy, actor = map(
        place, (value, entropy, collection_kl, policy, actor_mask)
    )
    selected = actor
    critic = torch.ones_like(value)
    if sums.normalized is not None:
        coefficients = place(torch.from_numpy(sums.normalized[rows]))
        actor, critic = actor * coefficients[:, 0], coefficients[:, 1]
    columns = torch.stack(
        (
            value * critic,
            critic,
            entropy,
            collection_kl,
            torch.ones_like(value),
            policy * actor,
            actor,
            selected,
        )
    )
    codes = sums.cohorts[rows]
    members = place(
        torch.from_numpy(np.stack([codes == index for index in range(len(COHORTS))]))
    )
    added = members @ columns.T
    sums.totals = added if sums.totals is None else sums.totals + added


def cohort_diagnostics(sums: CohortSums) -> dict[str, dict[str, float | int]]:
    """Per-cohort means; empty cohorts and actorless policy losses stay absent."""
    if sums.totals is None:
        return {}
    result: dict[str, dict[str, float | int]] = {}
    for name, totals in zip(COHORTS, sums.totals.tolist(), strict=True):
        value, critic, entropy, kl, rows, policy, actor, actor_rows = totals
        if not rows:
            continue
        cohort: dict[str, float | int] = {
            "rows": int(rows),
            "actor_rows": int(actor_rows),
            "entropy": entropy / rows,
            "collection_kl": kl / rows,
        }
        if critic:
            cohort["value_loss"] = value / critic
        if actor:
            cohort["policy_loss"] = policy / actor
        result[name] = cohort
    return result
