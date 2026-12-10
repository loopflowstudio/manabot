"""Confidence intervals shared by simulation and evaluation."""

from math import sqrt


def wilson_interval(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for win points, including half points for terminal draws."""
    if total <= 0:
        return (0.0, 1.0)
    rate = wins / total
    denom = 1.0 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denom
    margin = z * sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)
