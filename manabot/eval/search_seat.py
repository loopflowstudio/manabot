"""Prepare viewer-safe local-update roots and evaluate a common rollout frontier."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from time import monotonic

from etude.errors import RetryRequested
import numpy as np

from manabot.eval.agents import ForwardError, ResidentPolicy, checked_logits
from manabot.policy.game_input import require_search_space
from manabot.sim.search.local_update import local_world_count
from manabot.sim.search.local_update_receipt import LocalSearchConfig
import managym
from managym.decision import DecisionFrame
from managym.search import (
    FloatArray,
    Root,
    physical_search_worlds,
    regularized_update,
    rollout_values,
    sample_search_target,
)


@dataclass(frozen=True)
class SearchRequest:
    config: LocalSearchConfig
    policy: ResidentPolicy
    checkpoint_key: str
    prior: FloatArray
    actions: list[int]
    seed: int
    started: float

    @property
    def deadline(self) -> float:
        return self.started + self.config.decision_seconds


def check_deadline(deadline: float) -> None:
    if monotonic() >= deadline:
        raise TimeoutError("local search deadline exceeded; target unavailable")


def prepare_search(request: SearchRequest, snapshot: managym.GameSnapshot) -> Root:
    """Draw physical worlds without a behavioral posterior or a live-game mutation."""

    def check() -> None:
        check_deadline(request.deadline)

    check()
    engine = snapshot.restore()
    frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
    viewer = frame.actor
    count = local_world_count(request.config, request.seed)
    samples = list(
        islice(
            physical_search_worlds(
                engine,
                frame,
                engine.semantic_viewer_state_hash(viewer),
                seed=request.seed,
                check=check,
            ),
            count,
        )
    )
    check()
    return Root.from_physical_worlds(viewer, samples, request.actions)


def search_actions(
    roots: Sequence[Root],
    requests: Sequence[SearchRequest],
    record_forward: Callable[[int, float], None] | None,
) -> list[int | TimeoutError]:
    """Evaluate each ply once for the group and apply each seat's own update."""
    first = requests[0]
    policy = first.policy
    space = require_search_space(policy.inputs.space)
    deadline = max(request.deadline for request in requests)

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        try:
            prepared = policy.prepare(batch)
            started = monotonic()
            logits, values = policy.evaluator().forward(prepared)
            logits = checked_logits(logits, prepared)
        except RetryRequested:
            raise
        except Exception as error:
            message = str(error)
        else:
            if record_forward is not None:
                record_forward(prepared.batch, monotonic() - started)
            return logits, values
        # Avoid retaining backend frames after cache eviction.
        raise ForwardError(first.checkpoint_key, message)

    results = rollout_values(
        roots,
        evaluate,
        space.layout,
        depth=first.config.depth,
        action_overflow=space.config.action_overflow,
        check=lambda: check_deadline(deadline),
    )
    chosen: list[int | TimeoutError] = []
    for request, result in zip(requests, results, strict=True):
        try:
            check_deadline(request.deadline)
        except TimeoutError as error:
            chosen.append(error)
            continue
        config = request.config
        values = np.full_like(request.prior, np.nan)
        values[request.actions] = result.pooled
        reference = np.full_like(request.prior, 1 / len(request.prior))
        target = regularized_update(
            request.prior, values, reference, alpha=config.alpha, beta=config.beta
        )
        chosen.append(sample_search_target(target, seed=request.seed))
    return chosen
