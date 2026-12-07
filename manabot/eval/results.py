"""Block-bootstrap mean intervals for paired evaluation scores."""

from collections.abc import Sequence
from math import sqrt

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict


class RateInterval(BaseModel):
    """A mean rate or rate difference with its uncertainty bounds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mean: float
    lower: float
    upper: float


def wilson_interval(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for wins, with a half point per terminal draw."""
    if total <= 0:
        return (0.0, 1.0)
    rate = wins / total
    denom = 1.0 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denom
    margin = z * sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_mean_interval(
    block_means: Sequence[float] | npt.NDArray[np.float64],
    indices: npt.NDArray[np.int64],
) -> RateInterval:
    """Estimate a mean's 95% interval from caller-defined independent blocks.

    Callers aggregate correlated legs and supply the resample indices. Reusing
    those indices across checkpoints preserves paired comparisons.
    """
    blocks = np.asarray(block_means, dtype=np.float64)
    lower, upper = np.quantile(blocks[indices].mean(axis=1), [0.025, 0.975])
    return RateInterval(
        mean=float(blocks.mean()), lower=float(lower), upper=float(upper)
    )
