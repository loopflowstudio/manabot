"""Torch opponent-hand heads compared by the hand head bake-off.

Every head reads one root's encoded board (`ObjectEncoder.encode_objects`)
and the candidate definitions a proposed deck may hold, and starts as the
exact physical deal: its final scorer is zero-initialised.

- `HandHead` (`additive`): a mean-pooled board added before a `tanh`.
- `FilmHead` (`film`): six typed zone pools, deck and partial-hand pools and
  the hand-size scalars set a per-channel scale and shift on each card row.
- `CrossAttention` (`cross_attention`): once per root, candidate definitions
  attend to the encoded board objects; `FilmHead` then scores the rows.
- `FisherHead` (`fisher`): per-card potentials `φ_c(k)` over whole hands from
  the cross-attended rows (`manabot.belief.fisher` for the exact law), with
  optional self-attention across one proposed deck's cards.

Shapes: `B` roots, `Q` candidate slots per root, `R` deck rows (each names
its root), `C` cards per deck row, `D` encoder width, `S` slots of hand size.
The count features are `[R, C, 4]`: deck, pool, known hand, available.
"""

from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from manabot.policy.prepare import Prepared

HeadKind = Literal["additive", "film", "cross_attention", "fisher"]
HEADS: tuple[HeadKind, ...] = ("additive", "film", "cross_attention", "fisher")
# Copies past the eighth share one learned per-copy increment.
COPY_BUCKETS = 8


# ---------------------------------------------------------------------------
# Board context


def zone_pools(prepared: Prepared[Tensor], objects: Tensor, valid: Tensor) -> Tensor:
    """Return `[B, 6D]`: both player rows, then mean-pooled opponent cards,
    viewer permanents, opponent permanents and stack objects.

    Segment widths come from the live `Prepared` buffers, so padded and
    bucketed batches slice alike. Empty zones pool to zero.
    """
    cards = prepared.agent_cards.shape[1]
    opponent_cards = prepared.opponent_cards.shape[1]
    permanents = prepared.permanents.shape[2]
    stack = prepared.stack.shape[1]
    bounds = (
        torch.tensor((1, 1, cards, opponent_cards, permanents, permanents, stack))
        .cumsum(0)
        .tolist()
    )
    start = [0, *bounds[:-1]]
    live = valid.unsqueeze(-1).to(objects.dtype)

    def pool(segment: int) -> Tensor:
        rows = slice(start[segment], bounds[segment])
        weights = live[:, rows]
        return (objects[:, rows] * weights).sum(1) / weights.sum(1).clamp_min(1)

    return torch.cat(
        (objects[:, 0], objects[:, 1], pool(3), pool(4), pool(5), pool(6)), dim=-1
    )


def hand_scalars(counts: Tensor, partial: Tensor, hidden_sizes: Tensor) -> Tensor:
    """Return `[R, 2]`: log1p of the hidden size and of the slots still open."""
    slots_left = hidden_sizes - partial.sum(-1)
    return torch.stack((hidden_sizes, slots_left), dim=-1).log1p()


def played(counts: Tensor) -> Tensor:
    """Copies of each card the opponent's deck holds beyond its public pool."""
    return (counts[..., 0] - counts[..., 1]).clamp_min(0)


def masked_log_softmax(score: Tensor, available_left: Tensor) -> Tensor:
    """Use the remaining copies as base measure; empty cards have no mass."""
    logits = score + available_left.clamp_min(1).log()
    return logits.masked_fill(available_left <= 0, -torch.inf).log_softmax(dim=-1)


# ---------------------------------------------------------------------------
# Sequential heads: log probabilities of the next card given a partial hand


class HandHead(nn.Module):
    """The incumbent: a mean-pooled board added before a `tanh`."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.context = nn.Linear(4 * width, width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(5, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def root(
        self,
        prepared: Prepared[Tensor],
        objects: Tensor,
        valid: Tensor,
        queries: Tensor,
        query_valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Mean-pool every live object beside the opponent's player row."""
        del prepared, query_valid
        live = valid.unsqueeze(-1).to(objects.dtype)
        pooled = (objects * live).sum(1) / live.sum(1).clamp_min(1)
        return torch.cat((pooled, objects[:, 1]), dim=-1), queries

    def forward(
        self,
        board: Tensor,
        cards: Tensor,
        counts: Tensor,
        partial: Tensor,
        hidden_sizes: Tensor,
    ) -> Tensor:
        del hidden_sizes  # The incumbent sees no hand size.
        deck = counts[..., 0]
        pooled_deck = (deck[:, None] @ cards).squeeze(1) / deck.sum(
            1, keepdim=True
        ).clamp_min(1)
        pooled_hand = (partial[:, None] @ cards).squeeze(1) / partial.sum(
            1, keepdim=True
        ).clamp_min(1)
        context = self.context(torch.cat((board, pooled_deck, pooled_hand), dim=-1))
        features = self.counts(
            torch.cat((counts, partial.unsqueeze(-1)), dim=-1).log1p()
        )
        score = self.score(torch.tanh(context[:, None] + self.card(cards) + features))
        return masked_log_softmax(score.squeeze(-1), counts[..., 3] - partial)


class FilmHead(nn.Module):
    """Board, deck, partial hand and hand size modulate each card row.

    With `attend`, candidates first cross-attend to the board once per root.
    """

    def __init__(self, width: int, heads: int, *, attend: bool) -> None:
        super().__init__()
        self.attend = CrossAttention(width, heads) if attend else None
        self.context = nn.Linear(8 * width + 2, 2 * width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(6, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def root(
        self,
        prepared: Prepared[Tensor],
        objects: Tensor,
        valid: Tensor,
        queries: Tensor,
        query_valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        del query_valid
        cards = queries if self.attend is None else self.attend(queries, objects, valid)
        return zone_pools(prepared, objects, valid), cards

    def forward(
        self,
        board: Tensor,
        cards: Tensor,
        counts: Tensor,
        partial: Tensor,
        hidden_sizes: Tensor,
    ) -> Tensor:
        deck = counts[..., 0]
        pooled_deck = (deck[:, None] @ cards).squeeze(1) / deck.sum(
            1, keepdim=True
        ).clamp_min(1)
        pooled_hand = (partial[:, None] @ cards).squeeze(1) / partial.sum(
            1, keepdim=True
        ).clamp_min(1)
        scale, shift = self.context(
            torch.cat(
                (
                    board,
                    pooled_deck,
                    pooled_hand,
                    hand_scalars(counts, partial, hidden_sizes),
                ),
                dim=-1,
            )
        ).chunk(2, dim=-1)
        features = self.counts(
            torch.cat(
                (counts, partial.unsqueeze(-1), played(counts).unsqueeze(-1)), dim=-1
            ).log1p()
        )
        rows = torch.tanh(self.card(cards) + features)
        rows = rows * (1 + scale[:, None]) + shift[:, None]
        score = self.score(rows).squeeze(-1)
        return masked_log_softmax(score, counts[..., 3] - partial)


# ---------------------------------------------------------------------------
# Attention over card rows


class CrossAttention(nn.Module):
    """One pre-norm attention block: `queries` attend to `keys` where valid.

    Flat `q`/`k`/`v`/`out` projections keep parameter names shared with MLX.
    Used for candidate-to-board attention and for deck-set self-attention.
    """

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

    def forward(self, queries: Tensor, keys: Tensor, valid: Tensor) -> Tensor:
        """`queries [N, Q, D]`, `keys [N, K, D]`, `valid [N, K]` → `[N, Q, D]`."""
        n, q_len, width = queries.shape
        head = width // self.heads

        def split(x: Tensor) -> Tensor:
            return x.view(n, -1, self.heads, head).transpose(1, 2)

        normed = self.key_norm(keys)
        q = split(self.q(self.query_norm(queries)))
        k = split(self.k(normed))
        v = split(self.v(normed))
        logits = (q @ k.transpose(-1, -2)) * head**-0.5
        logits = logits.masked_fill(~valid.bool()[:, None, None], -torch.inf)
        # A row with no valid key attends to nothing rather than to NaN.
        weights = torch.nan_to_num(logits.softmax(-1), nan=0.0)
        attended = (weights @ v).transpose(1, 2).reshape(n, q_len, width)
        return queries + self.out(attended)


# ---------------------------------------------------------------------------
# Fisher: potentials over whole hands


class FisherHead(nn.Module):
    """Per-card potentials `φ_c(k) = Σ_{j<k} δ_c(min(j, 7))`, `φ_c(0) = 0`."""

    def __init__(self, width: int, heads: int, *, deck_attention: bool) -> None:
        super().__init__()
        self.attend = CrossAttention(width, heads)
        self.deck = CrossAttention(width, heads) if deck_attention else None
        self.hidden = nn.Linear(width + 6, width)
        self.delta = nn.Linear(width, COPY_BUCKETS)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def root(
        self,
        prepared: Prepared[Tensor],
        objects: Tensor,
        valid: Tensor,
        queries: Tensor,
        query_valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Cross-attended candidate rows; the board reaches φ only through them."""
        del prepared, query_valid
        return objects.new_zeros((len(objects), 0)), self.attend(
            queries, objects, valid
        )

    def forward(
        self,
        cards: Tensor,
        counts: Tensor,
        hidden_sizes: Tensor,
        valid: np.ndarray,
        slots: int,
    ) -> Tensor:
        """Return potentials `[R, C, slots]` for `cards [R, C, D]`.

        Deck-set attention runs within each deck row over its real cards.
        """
        if self.deck is not None:
            cards = self.deck(cards, cards, torch.as_tensor(valid, device=cards.device))
        features = torch.cat(
            (
                counts,
                played(counts).unsqueeze(-1),
                hidden_sizes[:, None, None].expand(*counts.shape[:2], 1),
            ),
            dim=-1,
        ).log1p()
        deltas = self.delta(torch.tanh(self.hidden(torch.cat((cards, features), -1))))
        copy = torch.arange(slots - 1, device=cards.device).clamp_max(COPY_BUCKETS - 1)
        steps = deltas[..., copy].cumsum(-1)
        return torch.cat((torch.zeros_like(steps[..., :1]), steps), dim=-1)


def fisher_log_weights(
    available: Tensor, potentials: Tensor, hidden_sizes: Tensor
) -> Tensor:
    """`log C(a, k) + φ(k)`, `-inf` where `k` exceeds the copies or the size."""
    slots = potentials.shape[-1]
    copies = torch.arange(slots, device=potentials.device, dtype=potentials.dtype)
    a = available.unsqueeze(-1)
    feasible = (copies <= a) & (copies <= hidden_sizes[:, None, None])
    choose = (
        torch.lgamma(a + 1)
        - torch.lgamma(copies + 1)
        - torch.lgamma((a - copies).clamp_min(0) + 1)
    )
    return torch.where(feasible, choose + potentials, -torch.inf)


def fisher_log_partition(weights: Tensor, hidden_sizes: Tensor) -> Tensor:
    """Differentiable twin of `manabot.belief.fisher.log_partition`, `[R]`.

    Unreachable states (every predecessor `-inf`, as after a one-copy card)
    take a finite dummy before `logsumexp` and get `-inf` back through
    `torch.where`, so backward never produces NaN.
    """
    rows, cards, slots = weights.shape
    table = torch.full((rows, slots), -torch.inf, device=weights.device)
    table = torch.where(torch.arange(slots, device=weights.device) == 0, 0.0, table).to(
        weights.dtype
    )
    pad = torch.full((rows, slots), -torch.inf, device=weights.device).to(weights.dtype)
    for card in range(cards):
        # terms[r, s, k] = F[s − k] + w_c(k)
        shifted = torch.stack(
            [
                torch.cat((pad[:, :k], table[:, : slots - k]), dim=1)
                for k in range(slots)
            ],
            dim=-1,
        )
        terms = shifted + weights[:, card, None, :]
        dead = torch.isneginf(terms).all(-1, keepdim=True)
        total = torch.logsumexp(torch.where(dead, 0.0, terms), dim=-1)
        table = torch.where(dead.squeeze(-1), -torch.inf, total)
    return table.gather(1, hidden_sizes.long()[:, None]).squeeze(1)


def fisher_nll(
    available: Tensor, potentials: Tensor, hidden_sizes: Tensor, targets: Tensor
) -> Tensor:
    """Exact negative log probability of each row's hidden hand, `[R]`."""
    weights = fisher_log_weights(available, potentials, hidden_sizes)
    chosen = weights.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return fisher_log_partition(weights, hidden_sizes) - chosen.sum(-1)
