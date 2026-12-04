"""Pure-tensor card embedding re-exports and permutation-invariant set encoders for `jace.belief`.

Re-exports `CardVectors`, `CardTable`, and `own_parameters` from `jace.cards` so
`BeliefNet`, `SetTransformerPrior`, `MatchupPredictor` (`V_0`), and `PolicyBeliefAuxHead`
all read card vectors through one canonical interface (whether backed by a live
`PackedProgramEncoder` or a frozen `CardTable` buffer). `CardSetEncoder` encodes a
deck or multiset of cards as a permutation-invariant set of tokens with `log1p`
copy-count features.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import override

from torch import Tensor, nn

from jace.cards import CardTable, CardVectors, own_parameters
from jace.modules import DROPOUT, FEEDFORWARD_EXPANSION

__all__ = (
    "CardSetEncoder",
    "CardTable",
    "CardVectors",
    "EmptyCardSetError",
    "Scorer",
    "own_parameters",
)

type Scorer = Callable[[Tensor], Tensor]


class EmptyCardSetError(ValueError):
    def __init__(self, row: int) -> None:
        super().__init__(f"row {row} holds no cards, so there is nothing to encode")


class CardSetEncoder(nn.Module):
    def __init__(self, embedding: CardVectors, *, amounts: int, width: int, layers: int, heads: int) -> None:
        super().__init__()
        self.embedding: CardVectors = embedding
        self.project: nn.Linear = nn.Linear(embedding.width, width)
        self.amount: nn.Sequential = nn.Sequential(nn.Linear(amounts, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=FEEDFORWARD_EXPANSION * width,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
        )
        self.encoder: nn.TransformerEncoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def encode(self, amounts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        present = amounts.gt(0).any(dim=-1)
        sizes = present.sum(dim=1)
        if not bool(sizes.gt(0).all()):
            raise EmptyCardSetError(int(sizes.argmin()))
        longest = int(sizes.max())
        cards = present.int().argsort(dim=1, descending=True, stable=True)[:, :longest]
        real = present.gather(1, cards)
        kept = amounts.gather(1, cards.unsqueeze(-1).expand(-1, -1, amounts.shape[-1]))
        tokens = self.project(self.embedding(cards)) + self.amount(kept.log1p())
        encoded = self.encoder.forward(tokens, src_key_padding_mask=~real)
        return encoded, cards, real

    @override
    def forward(self, amounts: Tensor) -> Tensor:
        encoded, _, real = self.encode(amounts)
        weights = real.unsqueeze(-1).to(encoded.dtype)
        return (encoded * weights).sum(dim=1) / weights.sum(dim=1)
