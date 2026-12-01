"""Torch opponent-hand predictor: an object encoder and one hand head.

`OpponentHandPredictor` encodes roots once (`encode`), then draws or scores
whole hidden hands for proposed decks (`draw`, `nll`) and owns its training
loss (`loss`). The heads are in `hand_heads.py`.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import device_of, on_device, to_numpy
from manabot.backends.torch.checkpoint import assemble, policy_arrays, policy_buffers
from manabot.backends.torch.hand_heads import (
    FilmHead,
    FisherHead,
    HandHead,
    HeadKind,
    fisher_nll,
)
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.fisher import draw_multisets, multiset_nll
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
from manabot.policy.prepare import Prepared
from manabot.policy.spans import PolicyObservation


@dataclass(frozen=True)
class HandEncoding:
    """One or more encoded roots; only this backend reads the fields."""

    board: Tensor  # [B, context width]; empty for heads that read no board pool
    cards: Tensor  # [B, Q, D] candidate rows per root
    queries: np.ndarray  # [B, Q] sorted candidate ids, zero-padded at the end


class OpponentHandPredictor(nn.Module):
    """Learns with its own encoder, hand head and optimizer."""

    def __init__(
        self,
        encoder: ObjectEncoder,
        *,
        head: HeadKind = "additive",
        deck_attention: bool = False,
        identity: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, ObjectEncoder):
            raise TypeError("hand prediction requires an ObjectEncoder")
        if encoder.semantic_cards is None:
            raise ValueError("hand prediction requires semantic card programs")
        if deck_attention and head != "fisher":
            raise ValueError("deck attention belongs to the Fisher head")
        self.encoder = encoder
        self.identity = identity
        self.head = head
        self.deck_attention = deck_attention
        width = encoder.config.hidden_dim
        heads = encoder.config.num_attention_heads
        self.hand: HandHead | FilmHead | FisherHead
        if head == "additive":
            self.hand = HandHead(width)
        elif head in ("film", "cross_attention"):
            self.hand = FilmHead(width, heads, attend=head == "cross_attention")
        elif head == "fisher":
            self.hand = FisherHead(width, heads, deck_attention=deck_attention)
        else:
            raise ValueError(f"unknown hand head {head!r}")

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

    def encode(
        self, prepared: Prepared[Tensor], definition_ids: np.ndarray
    ) -> HandEncoding:
        """Encode each root and its candidates (`candidate_queries` rows)."""
        assert self.encoder.semantic_cards is not None
        objects, valid, definitions = self.encoder.encode_objects(prepared)
        assert definitions is not None
        queries = candidate_queries(definition_ids, len(objects))
        ids = torch.as_tensor(queries, device=objects.device)
        rows = definitions[self.encoder.semantic_cards.definition_rows[ids]]
        board, cards = self.hand.root(prepared, objects, valid, rows, ids > 0)
        return HandEncoding(board, cards, queries)

    @torch.no_grad()
    def encode_for_sampling(
        self, observation: PolicyObservation, definition_ids: np.ndarray
    ) -> HandEncoding:
        return self.encode(self.prepare(observation, definition_ids), definition_ids)

    def deck_rows(
        self, encoded: HandEncoding, row_indices: np.ndarray, inputs: HandInputs
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Gather `(board [R, *], cards [R, C, D], counts [R, C, 4], sizes [R])`."""
        device = encoded.cards.device
        slots = candidate_slots(encoded.queries, row_indices, inputs.definition_ids)
        roots = torch.as_tensor(row_indices, device=device)
        cards = encoded.cards[roots[:, None], torch.as_tensor(slots, device=device)]
        counts = torch.as_tensor(inputs.features, device=device, dtype=torch.float32)
        sizes = torch.as_tensor(inputs.hidden_sizes, device=device, dtype=torch.float32)
        return encoded.board[roots], cards, counts, sizes

    def score_next(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: Tensor,
    ) -> Tensor:
        """Log probabilities `[R, C]` of each deck row's next hidden card."""
        if isinstance(self.hand, FisherHead):
            raise TypeError("the Fisher head scores whole hands, not next cards")
        board, cards, counts, sizes = self.deck_rows(encoded, row_indices, inputs)
        return self.hand(board, cards, counts, partial, sizes)

    @torch.no_grad()
    def next_card(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        partial: np.ndarray,
    ) -> np.ndarray:
        """Host log probabilities of the next card for a sequential head."""
        device = encoded.cards.device
        return to_numpy(
            self.score_next(
                encoded,
                row_indices,
                inputs,
                torch.as_tensor(partial, device=device, dtype=torch.float32),
            )
        )

    def potentials(
        self, encoded: HandEncoding, row_indices: np.ndarray, inputs: HandInputs
    ) -> Tensor:
        """Fisher potentials `[R, C, max size + 1]`."""
        if not isinstance(self.hand, FisherHead):
            raise TypeError("only the Fisher head has hand potentials")
        _, cards, counts, sizes = self.deck_rows(encoded, row_indices, inputs)
        slots = int(inputs.hidden_sizes.max(initial=0)) + 1
        return self.hand(cards, counts, sizes, inputs.definition_ids > 0, slots)

    @torch.no_grad()
    def draw(
        self,
        encoded: HandEncoding,
        row_indices: np.ndarray,
        inputs: HandInputs,
        rng: np.random.Generator,
        *,
        check: Callable[[], None] | None = None,
    ) -> np.ndarray:
        if isinstance(self.hand, FisherHead):
            if check is not None:
                check()
            potentials = to_numpy(self.potentials(encoded, row_indices, inputs))
            return draw_multisets(
                inputs.available, potentials, inputs.hidden_sizes, rng, check=check
            )
        return sequential_draw(
            lambda indices, partial: self.next_card(
                encoded, row_indices[indices], inputs.select(indices), partial
            ),
            inputs,
            rng,
            check=check,
        )

    @torch.no_grad()
    def nll(
        self,
        encoded: HandEncoding,
        row: int,
        inputs: HandInputs,
        target: np.ndarray,
        rng: np.random.Generator,
    ) -> HandLikelihood:
        roots = np.array([row])
        if isinstance(self.hand, FisherHead):
            potentials = to_numpy(self.potentials(encoded, roots, inputs))
            nll = multiset_nll(
                inputs.available, potentials, inputs.hidden_sizes, target[None]
            )
            return HandLikelihood(float(nll[0]), True)
        return hand_likelihood(
            inputs.available[0],
            target,
            lambda partial: self.next_card(
                encoded,
                np.repeat(roots, len(partial)),
                inputs.select(np.zeros(len(partial), dtype=np.int64)),
                partial,
            ),
            rng=rng,
        )

    def loss(self, batch: HandTrainingBatch) -> Tensor:
        """Mean nats per hidden card over the batch; gradients reach the encoder.

        Sequential heads average the log score over every ground-truth next
        card given each sampled prefix, weighting a prefix by its root's hidden
        size. Fisher scores each root's whole hand exactly, once per root, so
        dividing the summed hand NLL by the hidden cards gives the same unit.
        """
        prepared = self.prepare(batch.observation, batch.inputs.definition_ids)
        encoded = self.encode(prepared, batch.inputs.definition_ids)
        device = encoded.cards.device
        sizes = torch.as_tensor(batch.inputs.hidden_sizes, device=device)
        if isinstance(self.hand, FisherHead):
            roots = np.arange(len(batch.labels))
            potentials = self.potentials(encoded, roots, batch.inputs)
            nll = fisher_nll(
                torch.as_tensor(batch.inputs.available, device=device),
                potentials,
                sizes,
                torch.as_tensor(batch.labels, device=device),
            )
            return nll.sum() / sizes.sum()
        prefix = torch.as_tensor(batch.partial, device=device, dtype=torch.float32)
        logp = self.score_next(
            encoded, batch.row_indices, batch.inputs.select(batch.row_indices), prefix
        )
        target_unseen = torch.as_tensor(
            batch.unseen, device=device, dtype=torch.float32
        )
        safe_logp = torch.where(target_unseen > 0, logp, 0.0)
        prefix_loss = -(target_unseen * safe_logp).sum(-1) / target_unseen.sum(-1)
        weights = torch.as_tensor(batch.hidden_sizes, device=device)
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
        {name: to_numpy(value) for name, value in model.hand.state_dict().items()},
        head_kind=model.head,
        deck_attention=model.deck_attention,
    )


def load_hand_predictor(path: Path, *, device: str = "cpu") -> OpponentHandPredictor:
    model = assemble_hand_predictor(read_hand_checkpoint(path)).to(device).eval()
    model.encoder.cache_programs()
    return model


def assemble_hand_predictor(checkpoint: HandCheckpoint) -> OpponentHandPredictor:
    encoder = cast(ObjectEncoder, assemble(checkpoint.encoder, object_encoder=True))
    model = OpponentHandPredictor(
        encoder,
        head=cast(HeadKind, checkpoint.head_kind),
        deck_attention=checkpoint.deck_attention,
        identity=checkpoint.identity,
    )
    model.hand.load_state_dict(
        {
            name: torch.from_numpy(value.copy())
            for name, value in checkpoint.head.items()
        },
        strict=True,
    )
    return model
