"""MLX opponent-hand heads, mirroring `manabot.backends.torch.hand_heads`.

Parameter names match the Torch heads so one checkpoint loads in either
backend. Shapes and meanings are documented with the Torch heads.
"""

from typing import Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.policy.prepare import Prepared

HeadKind = Literal["additive", "film", "cross_attention", "fisher"]
COPY_BUCKETS = 8


# ---------------------------------------------------------------------------
# Board context


def zone_pools(
    prepared: Prepared[np.ndarray], objects: mx.array, valid: mx.array
) -> mx.array:
    """`[B, 6D]`: both player rows, then mean-pooled opponent cards, viewer
    permanents, opponent permanents and stack objects."""
    widths = (
        1,
        1,
        prepared.agent_cards.shape[1],
        prepared.opponent_cards.shape[1],
        prepared.permanents.shape[2],
        prepared.permanents.shape[2],
        prepared.stack.shape[1],
    )
    bounds = np.cumsum(widths).tolist()
    start = [0, *bounds[:-1]]
    live = valid[..., None].astype(objects.dtype)

    def pool(segment: int) -> mx.array:
        weights = live[:, start[segment] : bounds[segment]]
        rows = objects[:, start[segment] : bounds[segment]]
        return (rows * weights).sum(1) / mx.maximum(weights.sum(1), 1)

    return mx.concatenate(
        (objects[:, 0], objects[:, 1], pool(3), pool(4), pool(5), pool(6)), axis=-1
    )


def hand_scalars(partial: mx.array, hidden_sizes: mx.array) -> mx.array:
    slots_left = hidden_sizes - partial.sum(-1)
    return mx.log1p(mx.stack((hidden_sizes, slots_left), axis=-1))


def played(counts: mx.array) -> mx.array:
    return mx.maximum(counts[..., 0] - counts[..., 1], 0)


def masked_log_softmax(score: mx.array, available_left: mx.array) -> mx.array:
    logits = mx.where(
        available_left > 0,
        score + mx.log(mx.maximum(available_left, 1)),
        -mx.inf,
    )
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def pooled(weights: mx.array, cards: mx.array) -> mx.array:
    return (weights[:, None] @ cards).squeeze(1) / mx.maximum(
        weights.sum(1, keepdims=True), 1
    )


# ---------------------------------------------------------------------------
# Sequential heads


class HandHead(nn.Module):
    """The incumbent: a mean-pooled board added before a `tanh`."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.context = nn.Linear(4 * width, width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(5, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        self.score.weight = mx.zeros_like(self.score.weight)

    def root(
        self,
        prepared: Prepared[np.ndarray],
        objects: mx.array,
        valid: mx.array,
        queries: mx.array,
    ) -> tuple[mx.array, mx.array]:
        del prepared
        live = valid[..., None].astype(objects.dtype)
        board = (objects * live).sum(1) / mx.maximum(live.sum(1), 1)
        return mx.concatenate((board, objects[:, 1]), axis=-1), queries

    def __call__(
        self,
        board: mx.array,
        cards: mx.array,
        counts: mx.array,
        partial: mx.array,
        hidden_sizes: mx.array,
    ) -> mx.array:
        del hidden_sizes
        context = self.context(
            mx.concatenate(
                (board, pooled(counts[..., 0], cards), pooled(partial, cards)), axis=-1
            )
        )
        features = self.counts(
            mx.log1p(mx.concatenate((counts, partial[..., None]), axis=-1))
        )
        score = self.score(mx.tanh(context[:, None] + self.card(cards) + features))
        return masked_log_softmax(score[..., 0], counts[..., 3] - partial)


class FilmHead(nn.Module):
    """Board, deck, partial hand and hand size modulate each card row."""

    def __init__(self, width: int, heads: int, *, attend: bool) -> None:
        super().__init__()
        if attend:
            self.attend = CrossAttention(width, heads)
        self.context = nn.Linear(8 * width + 2, 2 * width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(6, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        self.score.weight = mx.zeros_like(self.score.weight)

    def root(
        self,
        prepared: Prepared[np.ndarray],
        objects: mx.array,
        valid: mx.array,
        queries: mx.array,
    ) -> tuple[mx.array, mx.array]:
        attend = getattr(self, "attend", None)
        cards = queries if attend is None else attend(queries, objects, valid)
        return zone_pools(prepared, objects, valid), cards

    def __call__(
        self,
        board: mx.array,
        cards: mx.array,
        counts: mx.array,
        partial: mx.array,
        hidden_sizes: mx.array,
    ) -> mx.array:
        context = self.context(
            mx.concatenate(
                (
                    board,
                    pooled(counts[..., 0], cards),
                    pooled(partial, cards),
                    hand_scalars(partial, hidden_sizes),
                ),
                axis=-1,
            )
        )
        scale, shift = mx.split(context, 2, axis=-1)
        features = self.counts(
            mx.log1p(
                mx.concatenate(
                    (counts, partial[..., None], played(counts)[..., None]), axis=-1
                )
            )
        )
        rows = mx.tanh(self.card(cards) + features)
        rows = rows * (1 + scale[:, None]) + shift[:, None]
        return masked_log_softmax(self.score(rows)[..., 0], counts[..., 3] - partial)


# ---------------------------------------------------------------------------
# Attention over card rows


class CrossAttention(nn.Module):
    """One pre-norm block: `queries` attend to `keys` where valid."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("attention width must divide into its heads")
        self.heads = heads
        self.query_norm = nn.LayerNorm(width, eps=1e-5)
        self.key_norm = nn.LayerNorm(width, eps=1e-5)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def __call__(self, queries: mx.array, keys: mx.array, valid: mx.array) -> mx.array:
        n, q_len, width = queries.shape
        head = width // self.heads

        def split(x: mx.array) -> mx.array:
            return x.reshape(n, -1, self.heads, head).transpose(0, 2, 1, 3)

        normed = self.key_norm(keys)
        q = split(self.q(self.query_norm(queries)))
        k = split(self.k(normed))
        v = split(self.v(normed))
        logits = (q @ k.transpose(0, 1, 3, 2)) * head**-0.5
        mask = valid.astype(mx.bool_)[:, None, None]
        logits = mx.where(mask, logits, -mx.inf)
        any_valid = mask.any(axis=-1, keepdims=True)
        weights = mx.where(
            any_valid, mx.softmax(mx.where(any_valid, logits, 0.0), axis=-1), 0.0
        )
        attended = (weights @ v).transpose(0, 2, 1, 3).reshape(n, q_len, width)
        return queries + self.out(attended)


# ---------------------------------------------------------------------------
# Fisher potentials


class FisherHead(nn.Module):
    """Per-card potentials `φ_c(k) = Σ_{j<k} δ_c(min(j, 7))`, `φ_c(0) = 0`."""

    def __init__(self, width: int, heads: int, *, deck_attention: bool) -> None:
        super().__init__()
        self.attend = CrossAttention(width, heads)
        if deck_attention:
            self.deck = CrossAttention(width, heads)
        self.hidden = nn.Linear(width + 6, width)
        self.delta = nn.Linear(width, COPY_BUCKETS)
        self.delta.weight = mx.zeros_like(self.delta.weight)
        self.delta.bias = mx.zeros_like(self.delta.bias)

    def root(
        self,
        prepared: Prepared[np.ndarray],
        objects: mx.array,
        valid: mx.array,
        queries: mx.array,
    ) -> tuple[mx.array, mx.array]:
        del prepared
        return mx.zeros((len(objects), 0)), self.attend(queries, objects, valid)

    def __call__(
        self,
        cards: mx.array,
        counts: mx.array,
        hidden_sizes: mx.array,
        valid: np.ndarray,
        slots: int,
    ) -> mx.array:
        deck = getattr(self, "deck", None)
        if deck is not None:
            cards = deck(cards, cards, mx.array(valid))
        sizes = mx.broadcast_to(hidden_sizes[:, None, None], (*counts.shape[:2], 1))
        features = mx.log1p(
            mx.concatenate((counts, played(counts)[..., None], sizes), axis=-1)
        )
        deltas = self.delta(
            mx.tanh(self.hidden(mx.concatenate((cards, features), axis=-1)))
        )
        copy = mx.minimum(mx.arange(slots - 1), COPY_BUCKETS - 1)
        steps = mx.cumsum(deltas[..., copy], axis=-1)
        return mx.concatenate((mx.zeros_like(steps[..., :1]), steps), axis=-1)
