"""Exact Fisher multivariate noncentral hypergeometric hands, on the host.

A Fisher hand head scores whole hidden hands instead of next cards. For one
proposed deck with `available[c]` unseen copies of card `c` and `h` unknown
hand slots, it gives per-card potentials `φ_c(k)` with `φ_c(0) = 0` and

    P(H) ∝ ∏_c C(available[c], H[c]) · exp(φ_c(H[c])),   Σ_c H[c] = h.

With every potential zero this is the multivariate hypergeometric physical
deal, since Σ_H ∏_c C(a_c, H_c) = C(Σ a, h).

The normaliser is exact by dynamic programming over cards: `F[c, s]` is the
log mass of hands drawn from the first `c` cards with `s` copies, so
`log Z = F[C, h]` in O(C · h · k_max). Sampling runs the table backwards from
the last card, choosing each card's count conditional on the copies left.

Rows are proposed decks, padded on the card axis with zero available copies.
Potentials are `[rows, cards, slots]`, `slots = max size + 1`; counts above a
card's available copies or the row's size have zero mass whatever their
potential. Everything runs in float64 NumPy; the trainable twin of
`log_partition` lives with the Fisher head in each backend.
"""

from collections.abc import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Weights and the forward table


def log_weights(
    available: np.ndarray, potentials: np.ndarray, sizes: np.ndarray
) -> np.ndarray:
    """Return `log C(a_c, k) + φ_c(k)`, `-inf` where `k > a_c` or `k > size`.

    `available` is `[rows, cards]`, `potentials` `[rows, cards, slots]`,
    `sizes` `[rows]`; the result has the potentials' shape.
    """
    rows, cards, slots = potentials.shape
    if available.shape != (rows, cards) or sizes.shape != (rows,):
        raise ValueError("Fisher inputs disagree on rows or cards")
    if slots <= int(sizes.max(initial=0)):
        raise ValueError("Fisher potentials need a slot for every hand size")
    if np.any(available < 0) or np.any(sizes < 0):
        raise ValueError("available copies and hand sizes cannot be negative")
    copies = np.arange(slots)
    a = available.astype(np.int64)[..., None]
    feasible = (copies <= a) & (copies <= sizes[:, None, None])
    factorial = log_factorials(int(available.max(initial=0)) + slots)
    choose = factorial[a] - factorial[copies] - factorial[np.maximum(a - copies, 0)]
    weights = choose + potentials.astype(np.float64)
    return np.where(feasible, weights, -np.inf)


def log_factorials(n: int) -> np.ndarray:
    """Return `log k!` for `k` in `0..n`."""
    return np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n + 1)))))


def forward_table(weights: np.ndarray) -> np.ndarray:
    """Return `F [rows, cards + 1, slots]`: log mass by cards used and copies taken."""
    rows, cards, slots = weights.shape
    table = np.full((rows, cards + 1, slots), -np.inf)
    table[:, 0, 0] = 0.0
    with np.errstate(invalid="ignore"):
        for card in range(cards):
            previous = table[:, card]
            # terms[r, s, k] = F[c, s − k] + w_c(k), -inf where k > s.
            terms = np.full((rows, slots, slots), -np.inf)
            for k in range(slots):
                terms[:, k:, k] = previous[:, : slots - k] + weights[:, card, k, None]
            table[:, card + 1] = logsumexp_last(terms)
    return table


def logsumexp_last(values: np.ndarray) -> np.ndarray:
    """`logsumexp` over the last axis that returns `-inf` for all-`-inf` rows."""
    peak = values.max(axis=-1, keepdims=True)
    finite = np.isfinite(peak)
    safe = np.where(finite, peak, 0.0)
    with np.errstate(divide="ignore"):
        total = np.log(np.exp(values - safe).sum(axis=-1, keepdims=True)) + safe
    return np.where(finite, total, -np.inf)[..., 0]


def log_partition(
    available: np.ndarray, potentials: np.ndarray, sizes: np.ndarray
) -> np.ndarray:
    """Return `log Z [rows]`; `-inf` means the row cannot fill its slots."""
    table = forward_table(log_weights(available, potentials, sizes))
    return table[np.arange(len(sizes)), -1, sizes]


# ---------------------------------------------------------------------------
# Likelihood and sampling


def multiset_nll(
    available: np.ndarray,
    potentials: np.ndarray,
    sizes: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Return the exact negative log probability of each row's hidden hand."""
    if targets.shape != available.shape:
        raise ValueError("targets need the available counts' shape")
    if np.any((targets < 0) | (targets > available)) or np.any(
        targets.sum(axis=1) != sizes
    ):
        raise ValueError("target hand violates available counts or hand size")
    weights = log_weights(available, potentials, sizes)
    table = forward_table(weights)
    rows = np.arange(len(sizes))
    chosen = np.take_along_axis(weights, targets[..., None], axis=-1)[..., 0]
    return table[rows, -1, sizes] - chosen.sum(axis=1)


def draw_multisets(
    available: np.ndarray,
    potentials: np.ndarray,
    sizes: np.ndarray,
    rng: np.random.Generator,
    *,
    check: Callable[[], None] | None = None,
) -> np.ndarray:
    """Draw one exact hidden hand `[rows, cards]` per row.

    Cards are chosen from last to first: card `c` takes `k` copies with
    probability ∝ `F[c, s − k] · w_c(k)` where `s` is the slots still open.
    `check` runs once per card so search cancellation lands mid-draw.
    """
    weights = log_weights(available, potentials, sizes)
    table = forward_table(weights)
    rows, cards, slots = weights.shape
    index = np.arange(rows)
    if not np.isfinite(table[index, -1, sizes]).all():
        raise ValueError("Fisher potentials give a hand size no feasible hand")
    left = sizes.astype(np.int64).copy()
    hands = np.zeros((rows, cards), dtype=np.int32)
    copies = np.arange(slots)
    for card in reversed(range(cards)):
        if check is not None:
            check()
        before = left[:, None] - copies  # slots still open before card c
        reachable = before >= 0
        prior = np.where(
            reachable,
            np.take_along_axis(table[:, card], np.maximum(before, 0), axis=1),
            -np.inf,
        )
        logits = prior + weights[:, card]
        peak = logits.max(axis=1, keepdims=True)
        mass = np.exp(logits - peak)
        cumulative = np.cumsum(mass, axis=1)
        last = cumulative[:, -1:]
        threshold = np.minimum(rng.random((rows, 1)) * last, np.nextafter(last, 0))
        taken = (cumulative <= threshold).sum(axis=1)
        hands[:, card] = taken
        left -= taken
    if np.any(left != 0):
        raise AssertionError("Fisher backward sampling left slots unfilled")
    return hands
