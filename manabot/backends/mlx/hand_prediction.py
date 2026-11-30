"""MLX object encoder and conditional, without-replacement hand scorer."""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.backends.mlx.arrays import flat_numpy, mlx_device, to_numpy
from manabot.backends.mlx.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.mlx.policy import MLXActorCritic
from manabot.belief.deck_belief import Format, FormatCards, format_cards
from manabot.belief.hand_checkpoint import (
    EXCLUDED_MODULES,
    HandPredictorMetadata,
    read_hand_checkpoint,
    write_hand_checkpoint,
)
from manabot.belief.hand_prediction import HandConditions
from manabot.env.observation import ObservationSpace
from manabot.policy.prepare import Prepared, Tables
from manabot.policy.spans import PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    context: mx.array  # [B, 2D], pooled board and opponent player
    definitions: mx.array  # [C, D], format card order


class HandHead(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.context = nn.Linear(4 * width, width)
        self.card = nn.Linear(width, width, bias=False)
        self.counts = nn.Linear(5, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        self.score.weight = mx.zeros_like(self.score.weight)

    def __call__(
        self,
        board: mx.array,
        definitions: mx.array,
        counts: mx.array,
        partial: mx.array,
    ) -> mx.array:
        """Return log probabilities for a draw from each row's remaining copies."""
        deck = counts[..., 0]
        remaining = counts[..., 3] - partial
        pooled_deck = (deck @ definitions) / mx.maximum(deck.sum(1, keepdims=True), 1)
        pooled_hand = (partial @ definitions) / mx.maximum(
            partial.sum(1, keepdims=True), 1
        )
        context = self.context(
            mx.concatenate((board, pooled_deck, pooled_hand), axis=-1)
        )
        features = self.counts(
            mx.log1p(mx.concatenate((counts, partial[..., None]), axis=-1))
        )
        score = self.score(
            mx.tanh(context[:, None] + self.card(definitions) + features)
        )
        # Remaining copies are the base measure, including at zero learned score.
        logits = mx.where(
            remaining > 0, score[..., 0] + mx.log(mx.maximum(remaining, 1)), -mx.inf
        )
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


class OpponentHandPredictor(nn.Module):
    """Learns with its own encoder, card-scoring head and optimizer."""

    def __init__(self, encoder: MLXActorCritic, cards: FormatCards) -> None:
        super().__init__()
        if not encoder.has_programs:
            raise ValueError("hand prediction requires semantic card programs")
        self.encoder = encoder
        self.cards = cards
        self.hand = HandHead(encoder.config.hidden_dim)
        for name, module in encoder.children().items():
            if name in EXCLUDED_MODULES:
                module.freeze()
        definition_rows = encoder.buffers()[Tables.BUFFERS["definition_rows"]]
        self._format_rows = mx.array(definition_rows[cards.columns + 1])

    @property
    def observation_space(self) -> ObservationSpace:
        return self.encoder.observation_space

    def prepare(self, rows: PolicyObservation) -> Prepared[np.ndarray]:
        """Prepare the viewer rows and their union with format programs once."""
        return self.encoder.prepare(
            rows, inference=True, program_definitions=self.cards.columns + 1
        )

    def encode(self, prepared: Prepared[np.ndarray]) -> HandEncoding:
        objects, validity, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None
        live = validity[..., None]
        pooled = (objects * live).sum(1) / mx.maximum(live.sum(1), 1)
        context = mx.concatenate((pooled, objects[:, 1]), axis=-1)
        return HandEncoding(context, definitions[self._format_rows])

    def encode_for_sampling(self, observation: PolicyObservation) -> HandEncoding:
        with mx.stream(self.encoder.inference_device):
            encoded = self.encode(self.prepare(observation))
            mx.eval(encoded.context, encoded.definitions)
        return encoded

    def __call__(
        self,
        prepared: Prepared[np.ndarray],
        counts: mx.array,
        partial: mx.array,
        row_indices: mx.array,
    ) -> mx.array:
        encoded = self.encode(prepared)
        return self.hand(
            encoded.context[row_indices], encoded.definitions, counts, partial
        )

    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        conditions: HandConditions,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Score candidate prefixes using an already encoded observation batch."""
        with mx.stream(self.encoder.inference_device):
            counts = mx.array(conditions.features, dtype=mx.float32)
            if counts.ndim == 2:
                counts = mx.broadcast_to(counts, (len(partial), *counts.shape))
            return to_numpy(
                self.hand(
                    encoded.context[mx.array(row_indices)],
                    encoded.definitions,
                    counts,
                    mx.array(partial, dtype=mx.float32),
                )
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
        flat_numpy(model.hand.parameters()),
    )


def load_hand_predictor(
    path: Path, fmt: Format, *, device: str = "cpu"
) -> OpponentHandPredictor:
    cards = format_cards(fmt)
    checkpoint = read_hand_checkpoint(path, cards)
    with mx.stream(mlx_device(device)):
        encoder = assemble(
            checkpoint.encoder, precision="float32", excluded_modules=EXCLUDED_MODULES
        ).to(device)
        model = OpponentHandPredictor(encoder, cards)
        model.hand.load_weights(
            [(name, mx.array(value)) for name, value in checkpoint.head.items()]
        )
        mx.eval(model.parameters())
    return model.eval()
