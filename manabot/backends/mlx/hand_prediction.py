"""MLX object encoder and conditional, without-replacement hand scorer."""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.backends.mlx.arrays import flat_numpy, mlx_device, to_numpy
from manabot.backends.mlx.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.mlx.policy import MLXActorCritic
from manabot.belief.hand_checkpoint import (
    EXCLUDED_MODULES,
    HandCheckpoint,
    hand_encoder_exclusions,
    read_hand_checkpoint,
    write_hand_checkpoint,
)
from manabot.belief.hand_prediction import HandInputs
from manabot.env.observation import ObservationSpace
from manabot.policy.prepare import Prepared, Tables
from manabot.policy.spans import PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    context: mx.array  # [B, 2D], pooled board and opponent player
    definitions: mx.array  # [catalog rows + 1, D]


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
        counts = mx.broadcast_to(counts, (len(partial), *counts.shape[1:]))
        deck = counts[..., 0]
        remaining = counts[..., 3] - partial
        pooled_deck = (deck[:, None] @ definitions).squeeze(1) / mx.maximum(
            deck.sum(1, keepdims=True), 1
        )
        pooled_hand = (partial[:, None] @ definitions).squeeze(1) / mx.maximum(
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

    def __init__(self, encoder: MLXActorCritic, *, identity: str | None = None) -> None:
        super().__init__()
        if not encoder.has_programs:
            raise ValueError("hand prediction requires semantic card programs")
        self.encoder = encoder
        self.identity = identity
        self.hand = HandHead(encoder.config.hidden_dim)
        for name, module in encoder.children().items():
            if name in EXCLUDED_MODULES:
                module.freeze()
        definition_rows = encoder.buffers()[Tables.BUFFERS["definition_rows"]]
        self._definition_rows = mx.array(definition_rows)

    @property
    def observation_space(self) -> ObservationSpace:
        return self.encoder.observation_space

    def prepare(
        self, rows: PolicyObservation, definition_ids: np.ndarray
    ) -> Prepared[np.ndarray]:
        """Admit the viewer rows and the candidate deck programs together."""
        return self.encoder.prepare(
            rows, inference=not self.training, program_definitions=definition_ids
        )

    def encode(self, prepared: Prepared[np.ndarray]) -> HandEncoding:
        objects, validity, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None
        live = validity[..., None]
        pooled = (objects * live).sum(1) / mx.maximum(live.sum(1), 1)
        context = mx.concatenate((pooled, objects[:, 1]), axis=-1)
        return HandEncoding(context, definitions)

    def encode_for_sampling(
        self, observation: PolicyObservation, definition_ids: np.ndarray
    ) -> HandEncoding:
        with mx.stream(self.encoder.inference_device):
            encoded = self.encode(self.prepare(observation, definition_ids))
            mx.eval(encoded.context, encoded.definitions)
        return encoded

    def __call__(
        self,
        prepared: Prepared[np.ndarray],
        definition_ids: mx.array,
        counts: mx.array,
        partial: mx.array,
        row_indices: mx.array,
    ) -> mx.array:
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
        definition_ids: mx.array,
        counts: mx.array,
        partial: mx.array,
        row_indices: mx.array,
    ) -> mx.array:
        program_rows = self._definition_rows[definition_ids]
        return self.hand(
            encoded.context[row_indices],
            encoded.definitions[program_rows],
            counts,
            partial,
        )

    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Score prefixes against a single deck or a batch of candidate decks."""
        with mx.stream(self.encoder.inference_device):
            return to_numpy(
                self.score(
                    encoded,
                    mx.array(inputs.definition_ids),
                    mx.array(inputs.features, dtype=mx.float32),
                    mx.array(partial, dtype=mx.float32),
                    mx.array(row_indices),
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
        flat_numpy(model.hand.parameters()),
    )


def load_hand_predictor(path: Path, *, device: str = "cpu") -> OpponentHandPredictor:
    model = assemble_hand_predictor(read_hand_checkpoint(path), device=device).eval()
    model.encoder.cache_programs()
    return model


def assemble_hand_predictor(
    checkpoint: HandCheckpoint, *, device: str
) -> OpponentHandPredictor:
    with mx.stream(mlx_device(device)):
        encoder = assemble(
            checkpoint.encoder,
            precision="float32",
            excluded_modules=hand_encoder_exclusions(checkpoint.encoder.model),
            object_encoder=True,
        ).to(device)
        model = OpponentHandPredictor(encoder, identity=checkpoint.identity)
        model.hand.load_weights(
            [(name, mx.array(value)) for name, value in checkpoint.head.items()]
        )
        mx.eval(model.parameters())
    return model
