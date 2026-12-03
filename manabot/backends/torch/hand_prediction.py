"""Torch object encoder and conditional, without-replacement hand scorer."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import device_of, on_device, to_numpy
from manabot.backends.torch.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.hand_checkpoint import (
    HandCheckpoint,
    read_hand_checkpoint,
    write_hand_checkpoint,
)
from manabot.belief.hand_prediction import HandInputs
from manabot.env.observation import ObservationSpace
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection, PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    context: Tensor  # [B, 2D], pooled board and opponent player
    definitions: Tensor  # [catalog rows + 1, D]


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
        counts = counts.expand(len(partial), -1, -1)
        deck = counts[..., 0]
        pooled_deck = (deck[:, None] @ definitions).squeeze(1) / deck.sum(
            1, keepdim=True
        ).clamp_min(1)
        pooled_hand = (partial[:, None] @ definitions).squeeze(1) / partial.sum(
            1, keepdim=True
        ).clamp_min(1)
        context = self.context(torch.cat((board, pooled_deck, pooled_hand), dim=-1))
        per_card = self.card(definitions)
        features = self.counts(
            torch.cat((counts, partial.unsqueeze(-1)), dim=-1).log1p()
        )
        score = self.score(torch.tanh(context[:, None] + per_card + features)).squeeze(
            -1
        )
        return conditional_hand_logp(score, counts, partial)


def conditional_hand_logp(score: Tensor, counts: Tensor, partial: Tensor) -> Tensor:
    """Use the remaining physical copies as the score's base measure."""
    remaining = counts[..., 3] - partial
    logits = score + remaining.clamp_min(1).log()
    return logits.masked_fill(remaining <= 0, -torch.inf).log_softmax(dim=-1)


class HandKeyframeEncoder(nn.Module):
    """Pool each viewer board with its opponent player and admit scoring cards."""

    def __init__(self, encoder: ObjectEncoder) -> None:
        super().__init__()
        if not isinstance(encoder, ObjectEncoder):
            raise TypeError("hand prediction requires an ObjectEncoder")
        if encoder.semantic_cards is None:
            raise ValueError("hand prediction requires semantic card programs")
        self.encoder = encoder

    @property
    def observation_space(self) -> ObservationSpace:
        return self.encoder.observation_space

    def prepare(
        self, rows: PolicyObservation, definition_ids: np.ndarray
    ) -> Prepared[Tensor]:
        """Admit the viewer rows and the candidate deck programs together."""
        prepared = self.encoder.prepare(
            rows, inference=not self.training, program_definitions=definition_ids
        )
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self.encoder._program_cache is not None
        ):
            prepared = replace(prepared, programs=None)
        return on_device(prepared, device_of(self))

    def encode(self, prepared: Prepared[Tensor]) -> HandEncoding:
        objects, valid, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None
        live = valid.unsqueeze(-1)
        pooled = (objects * live).sum(1) / live.sum(1).clamp_min(1)
        context = torch.cat((pooled, objects[:, 1]), dim=-1)
        return HandEncoding(context, definitions)

    def encode_keyframes(
        self, frames: Iterable[ObservationSelection], definition_ids: np.ndarray
    ) -> HandEncoding:
        contexts = []
        definitions = None
        for chunk in batched(frames, 16):
            rows = ObservationSelection.concatenate(chunk)
            encoded = self.encode(self.prepare(rows, definition_ids))
            contexts.append(encoded.context)
            # All chunks admit the same scoring cards. Keep one catalog for the head.
            if definitions is None:
                definitions = encoded.definitions
        if definitions is None:
            raise ValueError("hand scoring needs at least one keyframe")
        return HandEncoding(torch.cat(contexts), definitions)


class OpponentHandPredictor(HandKeyframeEncoder):
    """Learns with its own encoder, card-scoring head and optimizer."""

    def __init__(self, encoder: ObjectEncoder, *, identity: str | None = None) -> None:
        super().__init__(encoder)
        self.identity = identity
        self.hand = HandHead(encoder.config.hidden_dim)

    @torch.no_grad()
    def encode_for_sampling(
        self, observation: PolicyObservation, definition_ids: np.ndarray
    ) -> HandEncoding:
        return self.encode(self.prepare(observation, definition_ids))

    def forward(
        self,
        prepared: Prepared[Tensor],
        definition_ids: Tensor,
        counts: Tensor,
        partial: Tensor,
        row_indices: Tensor,
    ) -> Tensor:
        return self.score(
            self.encode(prepared),
            definition_ids[row_indices],
            counts[row_indices],
            partial,
            row_indices,
        )

    def score(
        self,
        encoded: HandEncoding,
        definition_ids: Tensor,
        counts: Tensor,
        partial: Tensor,
        row_indices: Tensor,
    ) -> Tensor:
        assert self.encoder.semantic_cards is not None
        program_rows = self.encoder.semantic_cards.definition_rows[definition_ids]
        return self.hand(
            encoded.context[row_indices],
            encoded.definitions[program_rows],
            counts,
            partial,
        )

    @torch.no_grad()
    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Score prefixes against a single deck or a batch of candidate decks."""
        device = encoded.context.device
        return to_numpy(
            self.score(
                encoded,
                torch.as_tensor(inputs.definition_ids, device=device),
                torch.as_tensor(inputs.features, device=device, dtype=torch.float32),
                torch.as_tensor(partial, device=device, dtype=torch.float32),
                torch.as_tensor(row_indices, device=device),
            )
        )


def save_hand_predictor(model: OpponentHandPredictor, path: Path) -> None:
    encoder = model.encoder
    write_hand_checkpoint(
        path,
        encoder.config,
        encoder.observation_space,
        encoder.readings,
        policy_arrays(encoder),
        policy_buffers(encoder),
        {name: to_numpy(value) for name, value in model.hand.state_dict().items()},
    )


def load_hand_predictor(path: Path, *, device: str = "cpu") -> OpponentHandPredictor:
    model = assemble_hand_predictor(read_hand_checkpoint(path)).to(device).eval()
    model.encoder.cache_programs()
    return model


def assemble_hand_predictor(checkpoint: HandCheckpoint) -> OpponentHandPredictor:
    encoder = cast(ObjectEncoder, assemble(checkpoint.encoder, object_encoder=True))
    model = OpponentHandPredictor(encoder, identity=checkpoint.identity)
    model.hand.load_state_dict(
        {
            name: torch.from_numpy(value.copy())
            for name, value in checkpoint.head.items()
        },
        strict=True,
    )
    return model
