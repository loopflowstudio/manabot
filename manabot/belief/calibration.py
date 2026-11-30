"""Pooled Brier score and calibration bins for card-inclusion forecasts."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    count: int
    probability_sum: float
    truth_sum: float


class InclusionCalibration:
    """Accumulate one forecast per card, retaining only ten equal-width bins."""

    def __init__(self) -> None:
        self._counts = np.zeros(10, dtype=np.int64)
        self._probabilities = np.zeros(10)
        self._truths = np.zeros(10)
        self._squared_error = 0.0

    def add(self, probabilities: np.ndarray, truth: np.ndarray) -> None:
        """Pool a vector of presence probabilities and its observed indicators."""
        self._squared_error += float(np.square(probabilities - truth).sum())
        n = len(self._counts)
        # Probability one belongs in the final bin.
        indices = np.minimum((probabilities * n).astype(np.intp), n - 1)
        self._counts += np.bincount(indices, minlength=n)
        self._probabilities += np.bincount(indices, weights=probabilities, minlength=n)
        self._truths += np.bincount(indices, weights=truth, minlength=n)

    @property
    def brier(self) -> float:
        return self._squared_error / int(self._counts.sum())

    @property
    def bins(self) -> tuple[CalibrationBin, ...]:
        return tuple(
            CalibrationBin(int(count), float(probability), float(truth))
            for count, probability, truth in zip(
                self._counts, self._probabilities, self._truths, strict=True
            )
        )


def calibration_error(bins: Sequence[CalibrationBin]) -> float:
    """Recompute pooled ECE; averaging subgroup ECE is a different estimand."""
    total = sum(bin.count for bin in bins)
    if total == 0:
        raise ValueError("calibration needs forecasts")
    return sum(abs(bin.probability_sum - bin.truth_sum) for bin in bins) / total
