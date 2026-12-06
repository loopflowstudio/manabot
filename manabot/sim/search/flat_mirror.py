"""One mirror update over batched physical-world continuations."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

import managym
from managym.search import (
    Evaluate,
    FloatArray,
    PhysicalSearchWorld,
    Root,
    regularized_update,
    restrict_prior,
    rollout_values,
    sample_search_target,
    worlds_for_rollouts,
)


@dataclass(frozen=True)
class SearchChoice:
    action: int
    reason: str
    root_branches: int = 0
    depth: int = 0
    commands: int = 0
    mean_leaf_ply: float = 0.0
    truncated_decisions: int = 0
    skipped: bool = False


def flat_mirror(
    prior: FloatArray,
    draw_worlds: Callable[[int], Sequence[PhysicalSearchWorld]],
    evaluate: Evaluate,
    layout: managym.ObservationLayout,
    *,
    gate: Literal["floor", "confidence", "none"],
    root_floor: float,
    budget: int,
    depth: int,
    seed: int,
    check: Callable[[], None],
    threads: int = 8,
    action_overflow: str = "error",
    beta: float = 1.0,
) -> SearchChoice:
    restricted, actions = restrict_prior(prior, root_floor)
    if gate == "floor" and np.count_nonzero(prior >= 0.01) <= 1:
        return SearchChoice(int(prior.argmax()), "floor-skip", skipped=True)
    if gate == "confidence" and prior.max() >= 0.98:
        return SearchChoice(int(prior.argmax()), "confidence-skip", skipped=True)
    if len(actions) == 1:
        return SearchChoice(actions[0], "single-retained", skipped=True)

    worlds = draw_worlds(worlds_for_rollouts(budget, len(actions)))
    root = Root.from_physical_worlds(worlds[0].snapshot.acting_player, worlds, actions)
    (result,) = rollout_values(
        [root],
        evaluate,
        layout,
        depth=depth,
        threads=threads,
        action_overflow=action_overflow,
        check=check,
    )
    q = np.full_like(prior, np.nan)
    q[actions] = result.pooled
    target = regularized_update(
        restricted, q, np.full_like(prior, 1 / len(prior)), alpha=0.02, beta=beta
    )
    return SearchChoice(
        sample_search_target(target, seed=seed),
        "search",
        result.commands.size,
        int(result.commands.max()),
        int(result.commands.sum()),
        float(result.commands.mean()),
        result.truncated_decisions,
    )
