"""Numerical collection contract; native streams and stored rows stay on the host.

A session owns the private sampling RNG across frozen policy scopes. Its state
is opaque recovery data, serialized by the framework.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from manabot.infra.profiler import Profiler
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import ObservationSelection
from manabot.training.rollout.actions import ActionValidator


@dataclass(frozen=True)
class SampledRows:
    actions: np.ndarray
    logprobs: np.ndarray
    values: np.ndarray
    log_probabilities: np.ndarray
    outcomes: np.ndarray | None
    needs: np.ndarray | None


@dataclass(frozen=True)
class InferredChunk:
    seconds: float
    sampled: SampledRows | None  # Only the last chunk samples the group.


def prepared_chunks[T](
    observation: ObservationSelection,
    execution_rows: int | None,
    prepare: Callable[[ObservationSelection], T],
    profiler: Profiler,
) -> Iterator[T]:
    """Prepare borrowed rows in order. The caller samples once across all chunks."""
    count = len(observation.coordinates)
    width = count if execution_rows is None else execution_rows
    if width < 1:
        raise ValueError("execution rows must be positive")
    for start in range(0, count, width):
        with profiler.track("Observation preparation"):
            rows = (
                observation
                if width >= count
                else observation.select(slice(start, start + width))
            )
            prepared = prepare(rows)
        yield prepared
        # Release the generator's reference before preparing the next chunk.
        del prepared


class CollectionScope(Protocol):
    def sample(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        execution_rows: int | None = None,
    ) -> SampledRows: ...
    def opponent_actions(
        self,
        observation: ObservationSelection,
        *,
        execution_rows: int | None = None,
    ) -> np.ndarray: ...


@runtime_checkable
class PipelinedScope(CollectionScope, Protocol):
    def prepare_step(
        self,
        observation: ObservationSelection,
        profiler: Profiler,
        *,
        cohort: int,
        execution_rows: int | None,
    ) -> Iterator[Callable[[], InferredChunk]]: ...


class CollectionSession(ActionValidator, Protocol):
    @property
    def device_name(self) -> str: ...
    @property
    def supports_pipeline(self) -> bool: ...
    def scope(
        self, agent: BackendPolicy
    ) -> AbstractContextManager[CollectionScope]: ...
    def snapshot_rng(self) -> object: ...
    def restore_rng(self, state: object) -> None: ...
