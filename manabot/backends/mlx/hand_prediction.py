"""MLX opponent-hand predictor: an object encoder and one hand head.

Mirrors `manabot.backends.torch.hand_prediction` with the same parameter names.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.backends.mlx.arrays import flat_numpy, mlx_device, to_numpy
from manabot.backends.mlx.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.mlx.policy import ObjectEncoder
from manabot.belief.hand_checkpoint import (
    HandCheckpoint,
    read_hand_checkpoint,
    write_hand_checkpoint,
)
from manabot.belief.hand_prediction import (
    HandInputs,
    HandLikelihood,
    candidate_queries,
    candidate_slots,
    hand_likelihood,
    sequential_draw,
)
from manabot.belief.hand_training import HandTrainingBatch
from manabot.env.observation import ObservationSpace
from manabot.policy.prepare import Prepared, Tables
from manabot.policy.spans import PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    """One or more encoded roots; only this backend reads the fields."""

    board: mx.array  # [B, context width]
    cards: mx.array  # [B, Q, D] candidate rows per root
    queries: np.ndarray  # [B, Q] sorted candidate ids, zero-padded at the end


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
        self, objects: mx.array, validity: mx.array, queries: mx.array
    ) -> tuple[mx.array, mx.array]:
        live = validity[..., None]
        pooled = (objects * live).sum(1) / mx.maximum(live.sum(1), 1)
        return mx.concatenate((pooled, objects[:, 1]), axis=-1), queries

    def __call__(
        self,
        board: mx.array,
        cards: mx.array,
        counts: mx.array,
        partial: mx.array,
    ) -> mx.array:
        """Return log probabilities for a draw from each row's remaining copies."""
        deck = counts[..., 0]
        available_left = counts[..., 3] - partial
        pooled_deck = (deck[:, None] @ cards).squeeze(1) / mx.maximum(
            deck.sum(1, keepdims=True), 1
        )
        pooled_hand = (partial[:, None] @ cards).squeeze(1) / mx.maximum(
            partial.sum(1, keepdims=True), 1
        )
        context = self.context(
            mx.concatenate((board, pooled_deck, pooled_hand), axis=-1)
        )
        features = self.counts(
            mx.log1p(mx.concatenate((counts, partial[..., None]), axis=-1))
        )
        score = self.score(mx.tanh(context[:, None] + self.card(cards) + features))
        # Remaining copies are the base measure, including at zero learned score.
        logits = mx.where(
            available_left > 0,
            score[..., 0] + mx.log(mx.maximum(available_left, 1)),
            -mx.inf,
        )
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


class OpponentHandPredictor(nn.Module):
    """Learns with its own encoder, hand head and optimizer."""

    def __init__(
        self,
        encoder: ObjectEncoder,
        *,
        head: str = "additive",
        deck_attention: bool = False,
        identity: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, ObjectEncoder):
            raise TypeError("hand prediction requires an ObjectEncoder")
        if not encoder.has_programs:
            raise ValueError("hand prediction requires semantic card programs")
        if head != "additive" or deck_attention:
            raise ValueError(f"the MLX hand predictor has no {head!r} head")
        self.encoder = encoder
        self.identity = identity
        self.head = head
        self.deck_attention = deck_attention
        self.hand = HandHead(encoder.config.hidden_dim)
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

    def encode(
        self, prepared: Prepared[np.ndarray], definition_ids: np.ndarray
    ) -> HandEncoding:
        """Encode each root and its candidates (`candidate_queries` rows)."""
        objects, validity, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None
        queries = candidate_queries(definition_ids, len(objects))
        rows = definitions[self._definition_rows[mx.array(queries)]]
        board, cards = self.hand.root(objects, validity, rows)
        return HandEncoding(board, cards, queries)

    def encode_for_sampling(
        self, observation: PolicyObservation, definition_ids: np.ndarray
    ) -> HandEncoding:
        with mx.stream(self.encoder.inference_device):
            encoded = self.encode(
                self.prepare(observation, definition_ids), definition_ids
            )
            mx.eval(encoded.board, encoded.cards)
        return encoded

    def score_next(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: mx.array,
    ) -> mx.array:
        """Log probabilities `[R, C]` of each deck row's next hidden card."""
        slots = candidate_slots(encoded.queries, row_indices, inputs.definition_ids)
        roots = mx.array(row_indices)
        return self.hand(
            encoded.board[roots],
            encoded.cards[roots[:, None], mx.array(slots)],
            mx.array(inputs.features, dtype=mx.float32),
            partial,
        )

    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Host log probabilities of the next card for a sequential head."""
        with mx.stream(self.encoder.inference_device):
            return to_numpy(
                self.score_next(
                    encoded, row_indices, inputs, mx.array(partial, dtype=mx.float32)
                )
            )

    def draw(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        rng: np.random.Generator,
        *,
        check: Callable[[], None] | None = None,
    ) -> np.ndarray:
        return sequential_draw(
            lambda indices, partial: self.next_card(
                encoded, row_indices[indices], inputs.select(indices), partial
            ),
            inputs,
            rng,
            check=check,
        )

    def nll(
        self,
        encoded: HandEncoding,
        row: int,
        inputs: HandInputs,
        target: np.ndarray,
        rng: np.random.Generator,
    ) -> HandLikelihood:
        return hand_likelihood(
            inputs.available[0],
            target,
            lambda partial: self.next_card(
                encoded,
                np.full(len(partial), row),
                inputs.select(np.zeros(len(partial), dtype=np.int64)),
                partial,
            ),
            rng=rng,
        )

    def loss(self, batch: HandTrainingBatch) -> mx.array:
        """Mean nats per hidden card: next-card log scores over each prefix's
        unseen target copies, weighted by the root's hidden size."""
        prepared = self.prepare(batch.observation, batch.inputs.definition_ids)
        encoded = self.encode(prepared, batch.inputs.definition_ids)
        logp = self.score_next(
            encoded,
            batch.row_indices,
            batch.inputs.select(batch.row_indices),
            mx.array(batch.partial, dtype=mx.float32),
        )
        target_unseen = mx.array(batch.unseen, dtype=mx.float32)
        safe_logp = mx.where(target_unseen > 0, logp, 0.0)
        prefix_loss = -(target_unseen * safe_logp).sum(-1) / target_unseen.sum(-1)
        weights = mx.array(batch.hidden_sizes)
        return (prefix_loss * weights).sum() / weights.sum()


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
        head_kind=model.head,
        deck_attention=model.deck_attention,
    )


def load_hand_predictor(path: Path, *, device: str = "cpu") -> OpponentHandPredictor:
    model = assemble_hand_predictor(read_hand_checkpoint(path), device=device).eval()
    model.encoder.cache_programs()
    return model


def assemble_hand_predictor(
    checkpoint: HandCheckpoint, *, device: str
) -> OpponentHandPredictor:
    with mx.stream(mlx_device(device)):
        encoder = cast(
            ObjectEncoder,
            assemble(checkpoint.encoder, precision="float32", object_encoder=True),
        )
        encoder.to(device)
        model = OpponentHandPredictor(
            encoder,
            head=checkpoint.head_kind,
            deck_attention=checkpoint.deck_attention,
            identity=checkpoint.identity,
        )
        model.hand.load_weights(
            [(name, mx.array(value)) for name, value in checkpoint.head.items()]
        )
        mx.eval(model.parameters())
    return model
