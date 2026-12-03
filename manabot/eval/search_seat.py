"""Prepare viewer-safe local-update roots and evaluate a common rollout frontier."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic

from etude.errors import RetryRequested
import numpy as np

from manabot.belief.state import ViewerHistory
from manabot.eval.agents import ForwardError, SearchSeat, checked_logits, prepare_batch
from manabot.policy.admission import Spec
from manabot.sim.search.local_update import local_world_count, sample_local_target
from manabot.sim.search.sampling import materialize_hand_world
import managym
from managym.decision import Observation
from managym.search import FloatArray, Root, regularized_update, rollout_values


@dataclass(frozen=True)
class SearchRequest:
    seat: SearchSeat
    spec: Spec
    checkpoint_key: str
    prior: FloatArray
    actions: list[int]
    seed: int
    started: float

    @property
    def deadline(self) -> float:
        return self.started + self.seat.config.decision_seconds


def check_deadline(deadline: float) -> None:
    if monotonic() >= deadline:
        raise TimeoutError("local search deadline exceeded; target unavailable")


def prepare_search(request: SearchRequest, snapshot: managym.GameSnapshot) -> Root:
    """Draw physical worlds without a behavioral posterior or a live-game mutation."""

    def check() -> None:
        check_deadline(request.deadline)

    check()
    engine = snapshot.restore()
    viewer = snapshot.acting_player
    assert viewer is not None
    observation = Observation.from_json(engine.semantic_observation_json(viewer))
    hands = request.seat.hands
    prepared = hands.prepare(engine, ViewerHistory.from_observation(observation))
    count = local_world_count(request.seat.config, request.seed)
    batch = hands.sample(prepared, count=count, seed=request.seed, check=check)
    rng = np.random.default_rng(request.seed ^ 0x345ABC)
    worlds: list[managym.GameSnapshot] = []
    branch_seeds: list[list[int]] = []
    for hand in batch.hands:
        check()
        seed = int(rng.integers(0, 2**63))
        world = materialize_hand_world(
            engine, observation, prepared.constraints_json, hand, seed
        )
        worlds.append(world.snapshot())
        # Reserve each offer's seed even if that offer falls below the floor.
        seeds = rng.integers(0, 2**63, size=len(request.prior))
        branch_seeds.append([int(seeds[action]) for action in request.actions])
    check()
    return Root(
        viewer, worlds, [1 / count] * count, request.actions, request.seed, branch_seeds
    )


def search_actions(
    roots: Sequence[Root],
    requests: Sequence[SearchRequest],
    record_forward: Callable[[int, float], None] | None,
) -> list[int | TimeoutError]:
    """Evaluate each ply once for the group and apply each seat's own update."""
    first = requests[0]
    spec = first.spec
    deadline = max(request.deadline for request in requests)

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        try:
            prepared = prepare_batch(batch, spec)
            started = monotonic()
            logits, values = first.seat.policy.evaluate(prepared)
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
        spec.space.layout,
        depth=first.seat.config.depth,
        action_overflow=spec.space.config.action_overflow,
        check=lambda: check_deadline(deadline),
    )
    chosen: list[int | TimeoutError] = []
    for request, result in zip(requests, results, strict=True):
        try:
            check_deadline(request.deadline)
        except TimeoutError as error:
            chosen.append(error)
            continue
        config = request.seat.config
        values = np.full_like(request.prior, np.nan)
        values[request.actions] = result.pooled
        reference = np.full_like(request.prior, 1 / len(request.prior))
        target = regularized_update(
            request.prior, values, reference, alpha=config.alpha, beta=config.beta
        )
        chosen.append(sample_local_target(target, request.seed))
    return chosen
