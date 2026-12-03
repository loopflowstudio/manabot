"""Host-side exact odds and seeded draws over compatible physical cards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from manabot.belief.sampling_types import SamplerInput


@dataclass(frozen=True)
class PhysicalDeals:
    """Per-row unknown pool, guaranteed cards, and slots left to fill."""

    residual: np.ndarray
    minima: np.ndarray
    slots: np.ndarray
    log_factorials: np.ndarray

    @classmethod
    def from_inputs(cls, inputs: Sequence[SamplerInput]) -> PhysicalDeals:
        if not inputs or len({len(row.pool_counts) for row in inputs}) != 1:
            raise ValueError("a nonempty batch with one vocabulary width is required")
        if len({row.vocabulary_identity for row in inputs}) != 1:
            raise ValueError("batch mixes vocabulary identities")
        minima = np.array([row.known_minima for row in inputs], np.int32)
        residual = np.array([row.pool_counts for row in inputs], np.int32) - minima
        slots = np.array([row.hand_size for row in inputs]) - minima.sum(1)
        limit = residual.sum(1).max()
        factorials = np.r_[0.0, np.log(np.arange(1, limit + 1)).cumsum()]
        return cls(residual, minima, slots, factorials)

    def unknown(self, targets: np.ndarray) -> np.ndarray:
        if targets.shape != self.minima.shape or targets.dtype.kind not in "iu":
            raise ValueError("hand labels must be integer [batch, vocabulary] counts")
        unknown = targets.astype(np.int64) - self.minima
        if (
            np.any(unknown < 0)
            or np.any(unknown > self.residual)
            or not np.array_equal(unknown.sum(1), self.slots)
        ):
            raise ValueError(
                "hand label violates the public compatible-deal constraints"
            )
        return unknown

    def log_choose(self, n: np.ndarray, k: np.ndarray) -> np.ndarray:
        safe = np.clip(k, 0, n)
        f = self.log_factorials
        return np.where(k == safe, f[n] - f[safe] - f[n - safe], -np.inf)

    def log_prob(self, counts: np.ndarray) -> np.ndarray:
        return self.log_choose(self.residual, self.unknown(counts)).sum(
            1
        ) - self.log_choose(self.residual.sum(1), self.slots)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        counts = self.minima.copy()
        for i, slots in enumerate(self.slots):
            if slots:
                counts[i] += rng.multivariate_hypergeometric(
                    self.residual[i], slots, method="marginals"
                )
        return counts
