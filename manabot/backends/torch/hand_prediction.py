"""Torch object encoder and conditional, without-replacement hand scorer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import device_of, on_device, to_numpy
from manabot.backends.torch.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.torch.policy import ActorCritic
from manabot.belief.deck_belief import Format, FormatCards, format_cards
from manabot.belief.hand_checkpoint import (
    EXCLUDED_MODULES,
    HandPredictorMetadata,
    read_hand_checkpoint,
    write_hand_checkpoint,
)
from manabot.belief.hand_prediction import HandConditions
from manabot.env.observation import ObservationSpace
from manabot.policy.prepare import Prepared
from manabot.policy.spans import PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    context: Tensor  # [B, 2D], pooled board and opponent player
    definitions: Tensor  # [C, D], format card order


class HandHead(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.context = nn.Linear(4 * width, width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(5, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(
        self,
        board: Tensor,
        definitions: Tensor,
        counts: Tensor,
        partial: Tensor,
    ) -> Tensor:
        """Return log probabilities for a draw from each row's remaining copies."""
        deck = counts[..., 0]
        remaining = counts[..., 3] - partial
        pooled_deck = (deck @ definitions) / deck.sum(1, keepdim=True).clamp_min(1)
        pooled_hand = (partial @ definitions) / partial.sum(1, keepdim=True).clamp_min(
            1
        )
        context = self.context(torch.cat((board, pooled_deck, pooled_hand), dim=-1))
        per_card = self.card(definitions)
        features = self.counts(
            torch.cat((counts, partial.unsqueeze(-1)), dim=-1).log1p()
        )
        score = self.score(torch.tanh(context[:, None] + per_card + features)).squeeze(
            -1
        )
        # The available count is a base measure. Starting with zero learned
        # scores makes the whole distribution the physical, uniform-copy deal.
        logits = score + remaining.clamp_min(1).log()
        return logits.masked_fill(remaining <= 0, -torch.inf).log_softmax(dim=-1)


class OpponentHandPredictor(nn.Module):
    """Learns with its own encoder, card-scoring head and optimizer."""

    def __init__(self, encoder: ActorCritic, cards: FormatCards) -> None:
        super().__init__()
        if encoder.semantic_cards is None:
            raise ValueError("hand prediction requires semantic card programs")
        self.encoder = encoder
        self.cards = cards
        self.hand = HandHead(encoder.config.hidden_dim)
        self.register_buffer(
            "format_columns", torch.from_numpy(cards.columns.copy()), persistent=False
        )
        for name, module in encoder.named_children():
            if name in EXCLUDED_MODULES:
                module.requires_grad_(False)

    @property
    def observation_space(self) -> ObservationSpace:
        return self.encoder.observation_space

    def prepare(self, rows: PolicyObservation) -> Prepared[Tensor]:
        """Prepare the viewer rows and their union with format programs once."""
        prepared = self.encoder.prepare(
            rows, inference=True, program_definitions=self.cards.columns + 1
        )
        return on_device(prepared, device_of(self))

    def encode(self, prepared: Prepared[Tensor]) -> HandEncoding:
        objects, valid, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None and self.encoder.semantic_cards is not None
        live = valid.unsqueeze(-1)
        pooled = (objects * live).sum(1) / live.sum(1).clamp_min(1)
        context = torch.cat((pooled, objects[:, 1]), dim=-1)
        rows = self.encoder.semantic_cards.definition_rows[self.format_columns + 1]
        return HandEncoding(context, definitions.index_select(0, rows))

    @torch.no_grad()
    def encode_for_sampling(self, observation: PolicyObservation) -> HandEncoding:
        return self.encode(self.prepare(observation))

    def forward(
        self,
        prepared: Prepared[Tensor],
        counts: Tensor,
        partial: Tensor,
        row_indices: Tensor,
    ) -> Tensor:
        encoded = self.encode(prepared)
        return self.hand(
            encoded.context[row_indices], encoded.definitions, counts, partial
        )

    @torch.no_grad()
    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        conditions: HandConditions,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Score candidate prefixes using an already encoded observation batch."""
        device = encoded.context.device
        counts = torch.as_tensor(
            conditions.features, device=device, dtype=torch.float32
        )
        if counts.ndim == 2:
            counts = counts.expand(len(partial), -1, -1)
        sampled = torch.as_tensor(partial, device=device, dtype=torch.float32)
        indices = torch.as_tensor(row_indices, device=device)
        return to_numpy(
            self.hand(encoded.context[indices], encoded.definitions, counts, sampled)
        )


def save_hand_predictor(
    model: OpponentHandPredictor, path: Path
) -> HandPredictorMetadata:
    encoder = model.encoder
    return write_hand_checkpoint(
        path,
        model.cards,
        encoder.config,
        encoder.observation_space,
        encoder.readings,
        policy_arrays(encoder),
        policy_buffers(encoder),
        {name: to_numpy(value) for name, value in model.hand.state_dict().items()},
    )


def load_hand_predictor(
    path: Path, fmt: Format, *, device: str = "cpu"
) -> OpponentHandPredictor:
    cards = format_cards(fmt)
    checkpoint = read_hand_checkpoint(path, cards)
    model = OpponentHandPredictor(
        assemble(checkpoint.encoder, excluded_modules=EXCLUDED_MODULES), cards
    )
    model.hand.load_state_dict(
        {
            name: torch.from_numpy(value.copy())
            for name, value in checkpoint.head.items()
        },
        strict=True,
    )
    return model.to(device).eval()
