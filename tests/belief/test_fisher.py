"""Exact Fisher hand likelihoods and samples against brute-force enumeration."""

from collections import Counter
from itertools import product
import math

import numpy as np
import pytest

from manabot.belief.fisher import draw_multisets, log_partition, multiset_nll
from manabot.belief.hand_prediction import physical_hand_nll


def hands(available: np.ndarray, size: int) -> list[tuple[int, ...]]:
    return [
        hand
        for hand in product(*(range(int(a) + 1) for a in available))
        if sum(hand) == size
    ]


def brute_logp(
    available: np.ndarray, potentials: np.ndarray, size: int
) -> dict[tuple[int, ...], float]:
    scores = {
        hand: sum(
            math.log(math.comb(int(a), k)) + potentials[c, k]
            for c, (a, k) in enumerate(zip(available, hand, strict=True))
        )
        for hand in hands(available, size)
    }
    log_z = np.logaddexp.reduce(np.array(list(scores.values())))
    return {hand: float(score - log_z) for hand, score in scores.items()}


def deck() -> tuple[np.ndarray, np.ndarray, int]:
    """Four cards with one-copy and padded columns and random potentials."""
    available = np.array([3, 1, 0, 2, 4])
    size = 4
    rng = np.random.default_rng(7)
    potentials = rng.normal(size=(5, size + 1))
    potentials[:, 0] = 0.0
    return available, potentials, size


def test_zero_potentials_are_the_physical_deal() -> None:
    available, potentials, size = deck()
    zeros = np.zeros_like(potentials)
    for hand in hands(available, size):
        target = np.array(hand)
        nll = multiset_nll(available[None], zeros[None], np.array([size]), target[None])
        assert nll[0] == pytest.approx(physical_hand_nll(available, target), abs=1e-12)


def test_nll_and_partition_match_enumeration() -> None:
    available, potentials, size = deck()
    expected = brute_logp(available, potentials, size)
    rows = np.array([list(hand) for hand in expected])
    count = len(rows)
    nll = multiset_nll(
        np.repeat(available[None], count, 0),
        np.repeat(potentials[None], count, 0),
        np.full(count, size),
        rows,
    )
    np.testing.assert_allclose(-nll, [expected[h] for h in expected], atol=1e-12)
    assert np.isfinite(
        log_partition(available[None], potentials[None], np.array([size]))
    )


def test_samples_follow_enumerated_probabilities() -> None:
    available, potentials, size = deck()
    expected = brute_logp(available, potentials, size)
    draws = 20_000
    drawn = draw_multisets(
        np.repeat(available[None], draws, 0),
        np.repeat(potentials[None], draws, 0),
        np.full(draws, size),
        np.random.default_rng(0),
    )
    assert np.all(drawn <= available) and np.all(drawn.sum(1) == size)
    seen = Counter(map(tuple, drawn.tolist()))
    for hand, logp in expected.items():
        p = math.exp(logp)
        assert seen[hand] / draws == pytest.approx(
            p, abs=4 * math.sqrt(p / draws) + 1e-3
        )


def test_rows_of_different_sizes_batch_alone_or_together() -> None:
    available, potentials, _ = deck()
    sizes = np.array([0, 2, 4])
    together = log_partition(
        np.repeat(available[None], 3, 0), np.repeat(potentials[None], 3, 0), sizes
    )
    alone = [
        log_partition(available[None], potentials[None], sizes[i : i + 1])[0]
        for i in range(3)
    ]
    np.testing.assert_allclose(together, alone)
    assert together[0] == 0.0


def test_check_runs_during_a_draw() -> None:
    available, potentials, size = deck()
    calls = []

    def check() -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        draw_multisets(
            available[None],
            potentials[None],
            np.array([size]),
            np.random.default_rng(0),
            check=check,
        )


def test_infeasible_targets_raise() -> None:
    available, potentials, size = deck()
    with pytest.raises(ValueError, match="violates"):
        multiset_nll(
            available[None],
            potentials[None],
            np.array([size]),
            np.array([[0, 2, 0, 2, 0]]),
        )
