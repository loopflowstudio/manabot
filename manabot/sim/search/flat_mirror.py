"""One mirror update over batched physical-world continuations."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from manabot.policy.spans import batch_layout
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

ROOT_FLOOR = 0.01


@dataclass(frozen=True)
class RootEvidence:
    """Full raw prior, split-world Q on retained actions, and live leaf turns."""

    actions: tuple[int, ...]
    prior: tuple[float, ...]
    q_even: tuple[float, ...]
    q_odd: tuple[float, ...] | None
    terminal_frac: float
    leaf_turns: float | None

    def pooled(self, worlds: int) -> FloatArray:
        even = np.asarray(self.q_even)
        if self.q_odd is None:
            return even
        odd_count = worlds // 2
        return (
            (worlds - odd_count) * even + odd_count * np.asarray(self.q_odd)
        ) / worlds

    def select(self, q: Sequence[float] | FloatArray, *, beta: float, seed: int) -> int:
        # The uniform reference contributes the same log term on every retained offer.
        base = np.asarray(self.prior)[list(self.actions)]
        base /= base.sum()
        target = regularized_update(
            base,
            np.asarray(q),
            np.full_like(base, 1 / len(base)),
            alpha=0.02,
            beta=beta,
        )
        return self.actions[sample_search_target(target, seed=seed)]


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
    evidence: RootEvidence | None = None


def flat_mirror(
    prior: FloatArray,
    draw_worlds: Callable[[int], Sequence[PhysicalSearchWorld]],
    evaluate: Evaluate,
    layout: managym.ObservationLayout,
    *,
    gate: Literal["floor", "confidence", "none"],
    root_floor: float,
    budget: int | None = None,
    worlds: int | None = None,
    depth: int,
    seed: int,
    check: Callable[[], None],
    threads: int = 8,
    action_overflow: str = "error",
    beta: float = 1.0,
) -> SearchChoice:
    if (budget is None) == (worlds is None):
        raise ValueError(
            "set exactly one of budget (total rollouts) or worlds (per offer)"
        )
    if (worlds if budget is None else budget) < 1:
        raise ValueError("search budget must be positive")
    _, actions = restrict_prior(prior, root_floor)
    if gate == "floor" and np.count_nonzero(prior >= ROOT_FLOOR) <= 1:
        return SearchChoice(int(prior.argmax()), "floor-skip", skipped=True)
    if gate == "confidence" and prior.max() >= 0.98:
        return SearchChoice(int(prior.argmax()), "confidence-skip", skipped=True)
    if len(actions) == 1:
        return SearchChoice(actions[0], "single-retained", skipped=True)

    count = worlds_for_rollouts(budget, len(actions)) if budget is not None else worlds
    samples = draw_worlds(count)
    root = Root.from_physical_worlds(
        samples[0].snapshot.acting_player, samples, actions
    )

    player = layout.arrays["agent_player"]
    turn = player["columns"]["turn"]
    records = batch_layout(layout).records["agent_player"]
    turns: deque[float] = deque(maxlen=len(samples) * len(actions))

    def evaluate_frontier(
        batch: managym.ObservationBatch,
    ) -> tuple[np.ndarray, np.ndarray]:
        _, _, data = batch.tables()["agent_player"]
        players = np.frombuffer(data, dtype=records.dtype)
        turns.extend(np.rint(players["turn"] * turn["scale"]).tolist())
        return evaluate(batch)

    (result,) = rollout_values(
        [root],
        evaluate_frontier,
        layout,
        depth=depth,
        threads=threads,
        action_overflow=action_overflow,
        check=check,
    )
    # The last forward rows are the live branches at depth, even if the
    # frontier was split into multiple inference batches.
    live = int(np.count_nonzero(~result.terminal))
    evidence = RootEvidence(
        tuple(actions),
        tuple(prior.tolist()),
        tuple(result.values[::2].mean(axis=0).tolist()),
        tuple(result.values[1::2].mean(axis=0).tolist()) if len(samples) > 1 else None,
        1 - live / result.terminal.size,
        float(np.mean(list(turns)[-live:])) if live else None,
    )
    return SearchChoice(
        evidence.select(evidence.pooled(len(samples)), beta=beta, seed=seed),
        "search",
        result.commands.size,
        int(result.commands.max()),
        int(result.commands.sum()),
        float(result.commands.mean()),
        result.truncated_decisions,
        evidence=evidence,
    )
