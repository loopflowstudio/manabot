"""MLX implementation of `OpponentDeckHypothesizer` with full Torch checkpoint parity.

Uses the exact same `opponent-deck-hypothesizer/v1` safetensors format,
definition-key rebinding, program-token rebinding, online `CardFrequency`
statistics, two-channel revealed/sampled deck counts, copy-count modulation, and
viewer-safe `GameplayContextEncoder` as `manabot.backends.torch.deck_hypothesis`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import re

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from manabot.backends.mlx import arrays
from manabot.backends.mlx.gru import PackedGRU
from manabot.backends.mlx.policy import padding_embedding
from manabot.belief.deck_belief import Format, format_cards
from manabot.belief.deck_gameplay import (
    BOARD_SCALAR_DIM,
    NUM_EVENT_KINDS,
    DeckGameplayContext,
)
from manabot.belief.deck_hypothesis import (
    FORMAT,
    KEYED_TENSORS,
    OpponentDeckHypothesizerMetadata,
    hypothesis_catalog,
    parse_deck_hypothesizer_metadata,
    rebind_keyed_array,
    token_joins,
)
from manabot.infra.files import atomic_output
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.binding import rebind_program_tokens
from manabot.policy.catalog import CatalogTables
from manabot.policy.checkpoint import decode_safetensors, encode_safetensors
from manabot.policy.prepare import catalog_programs

_SEQUENCES = r"(^|\.)(sem_to_in|sem_to_out|sem_freq_head|board_mlp)"
_CANONICAL_SEQ = re.compile(_SEQUENCES + r"\.(\d+)\.")
_MLX_SEQ = re.compile(_SEQUENCES + r"\.layers\.(\d+)\.")
_GRU_PREFIXES = ("card_encoder.encoder.", "gameplay_encoder.event_gru.")
_TORCH_TO_MLX_GRU = {
    "weight_ih_l0": "Wx",
    "weight_hh_l0": "Wh",
    "bias_ih_l0": "input_bias",
    "bias_hh_l0": "hidden_bias",
}
_MLX_TO_TORCH_GRU = {v: k for k, v in _TORCH_TO_MLX_GRU.items()}
_BUFFER_NAMES = (
    "seen_copies",
    "seen_decks_with_card",
    "seen_total_copies",
    "seen_total_decks",
)


def canonical_to_mlx_name(name: str) -> str:
    for prefix in _GRU_PREFIXES:
        if name.startswith(prefix):
            leaf = name[len(prefix) :]
            if leaf in _TORCH_TO_MLX_GRU:
                return prefix + _TORCH_TO_MLX_GRU[leaf]
    return _CANONICAL_SEQ.sub(r"\1\2.layers.\3.", name)


def mlx_to_canonical_name(name: str) -> str:
    for prefix in _GRU_PREFIXES:
        if name.startswith(prefix):
            leaf = name[len(prefix) :]
            if leaf in _MLX_TO_TORCH_GRU:
                return prefix + _MLX_TO_TORCH_GRU[leaf]
    return _MLX_SEQ.sub(r"\1\2.\3.", name)


class _SemanticCardEncoder(nn.Module):
    """Minimal catalog-program GRU matching Torch `SemanticCardEncoder` weights."""

    def __init__(self, token_rows: int, sem_dim: int) -> None:
        super().__init__()
        self.token_embedding = padding_embedding(token_rows, sem_dim)
        self.encoder = PackedGRU(sem_dim, sem_dim)


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-5)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.fc1(nn.gelu(self.norm(x)))
        h = self.drop(nn.gelu(h))
        return x + self.fc2(h)


class GameplayContextEncoder(nn.Module):
    """Encodes viewer-safe board scalars, opponent public zones, and event history."""

    def __init__(self, card_dim: int, context_dim: int) -> None:
        super().__init__()
        self.card_dim = card_dim
        self.context_dim = context_dim
        self.board_mlp = nn.Sequential(
            nn.Linear(BOARD_SCALAR_DIM + 2 * card_dim, context_dim),
            nn.LayerNorm(context_dim, eps=1e-5),
            nn.GELU(),
            nn.Linear(context_dim, context_dim),
        )
        self.kind_emb = padding_embedding(NUM_EVENT_KINDS, context_dim)
        self.actor_emb = nn.Embedding(2, context_dim)
        self.card_proj = nn.Linear(card_dim, context_dim)
        self.scalar_proj = nn.Linear(3, context_dim)
        self.event_in_norm = nn.LayerNorm(context_dim, eps=1e-5)
        self.event_gru = PackedGRU(context_dim, context_dim)
        self.out_norm = nn.LayerNorm(context_dim, eps=1e-5)
        self.null_context = mx.zeros((context_dim,), dtype=mx.float32)

    def __call__(
        self,
        contexts: Sequence[DeckGameplayContext | None] | None,
        batch_size: int,
        card_in: mx.array,
        *,
        context_dropout: float = 0.0,
    ) -> mx.array:
        null = self.null_context.astype(card_in.dtype)
        if contexts is None:
            return mx.broadcast_to(null[None, :], (batch_size, self.context_dim))
        if len(contexts) != batch_size:
            raise ValueError(
                f"gameplay contexts length {len(contexts)} != batch size {batch_size}"
            )
        present_indices = [i for i, ctx in enumerate(contexts) if ctx is not None]
        if not present_indices:
            return mx.broadcast_to(null[None, :], (batch_size, self.context_dim))

        if self.training and context_dropout > 0.0:
            keep = (
                np.asarray(mx.random.uniform(shape=(len(present_indices),)))
                >= context_dropout
            )
            present_indices = [
                idx
                for idx, flag in zip(present_indices, keep.tolist(), strict=True)
                if flag
            ]
            if not present_indices:
                return mx.broadcast_to(null[None, :], (batch_size, self.context_dim))

        active_ctx = [contexts[i] for i in present_indices]
        scalars = mx.array(
            np.stack([ctx.board_scalars for ctx in active_ctx]),
            dtype=card_in.dtype,  # type: ignore[union-attr]
        )
        opp_bf = mx.array(
            np.stack([ctx.opp_battlefield_counts for ctx in active_ctx]),  # type: ignore[union-attr]
            dtype=card_in.dtype,
        )
        opp_gy = mx.array(
            np.stack([ctx.opp_graveyard_counts for ctx in active_ctx]),  # type: ignore[union-attr]
            dtype=card_in.dtype,
        )
        bf_feat = (opp_bf @ card_in) / 10.0
        gy_feat = (opp_gy @ card_in) / 10.0
        board_h = self.board_mlp(mx.concatenate([scalars, bf_feat, gy_feat], axis=-1))

        nonempty = [
            j
            for j, ctx in enumerate(active_ctx)
            if len(ctx.event_kinds) > 0  # type: ignore[union-attr]
        ]
        event_h = mx.zeros_like(board_h)
        if nonempty:
            # Pack variable-length event timelines sorted by descending length for PackedGRU.
            lengths = np.array(
                [len(active_ctx[j].event_kinds) for j in nonempty],
                dtype=np.int32,  # type: ignore[union-attr]
            )
            order = np.argsort(-lengths, kind="stable")
            restore = np.argsort(order)
            sorted_lengths = lengths[order]
            max_len = int(sorted_lengths[0])
            sizes = [int((sorted_lengths > t).sum()) for t in range(max_len)]

            packed_kinds: list[int] = []
            packed_actors: list[int] = []
            packed_cards: list[int] = []
            packed_scalars: list[np.ndarray] = []
            for t, live in enumerate(sizes):
                for s_idx in range(live):
                    ctx = active_ctx[nonempty[int(order[s_idx])]]
                    assert ctx is not None
                    packed_kinds.append(int(ctx.event_kinds[t]))
                    packed_actors.append(int(ctx.event_actors[t]))
                    packed_cards.append(int(ctx.event_cards[t]))
                    packed_scalars.append(ctx.event_scalars[t])

            kinds_a = mx.array(np.asarray(packed_kinds, dtype=np.int32))
            actors_a = mx.array(np.asarray(packed_actors, dtype=np.int32))
            cards_np = np.asarray(packed_cards, dtype=np.int32)
            has_card = mx.array((cards_np >= 0).astype(np.float32), dtype=card_in.dtype)
            safe_cards = mx.array(np.maximum(cards_np, 0))
            card_vecs = mx.take(card_in, safe_cards, axis=0) * has_card[:, None]
            ev_scalars_a = mx.array(np.stack(packed_scalars), dtype=card_in.dtype)

            step_in = self.event_in_norm(
                self.kind_emb(kinds_a)
                + self.actor_emb(actors_a)
                + self.card_proj(card_vecs)
                + self.scalar_proj(ev_scalars_a)
            )
            row_ids = mx.arange(len(packed_kinds), dtype=mx.int32)
            _, finished = self.event_gru.run(step_in, row_ids, sizes)
            final_states = mx.take(finished, mx.array(restore, dtype=mx.int32), axis=0)
            event_h = event_h.at[mx.array(nonempty, dtype=mx.int32)].add(final_states)

        encoded = self.out_norm(board_h + event_h)
        if len(present_indices) == batch_size:
            return encoded
        out = mx.broadcast_to(null[None, :], (batch_size, self.context_dim))
        # Scatter encoded rows into a clean writable tensor.
        mask = np.zeros(batch_size, dtype=bool)
        mask[present_indices] = True
        full = mx.zeros((batch_size, self.context_dim), dtype=card_in.dtype)
        full = full.at[mx.array(present_indices, dtype=mx.int32)].add(encoded)
        return mx.where(mx.array(mask)[:, None], full, out)


class OpponentDeckHypothesizer(nn.Module):
    """MLX sequential opponent deck hypothesizer implementing `DeckHypothesisModel`."""

    def __init__(
        self,
        fmt: Format,
        *,
        sem_dim: int = 64,
        card_dim: int = 128,
        hidden_dim: int = 512,
        context_dim: int = 64,
        dropout: float = 0.1,
        card_dropout: float = 0.15,
        context_dropout: float = 0.25,
        freq_prior_alpha: float = 20.0,
        catalog: CatalogTables | None = None,
    ) -> None:
        super().__init__()
        cards = format_cards(fmt)
        self._format_identity = cards.format_identity
        self._keys = cards.keys
        self._basics = cards.basics
        self._num_cards = len(cards.keys)
        self._sem_dim = sem_dim
        self._card_dim = card_dim
        self._hidden_dim = hidden_dim
        self._context_dim = context_dim
        self._card_dropout = card_dropout
        self._context_dropout = context_dropout
        self._freq_prior_alpha = freq_prior_alpha

        self._catalog = hypothesis_catalog() if catalog is None else catalog
        definition_rows = self._catalog.buffers["definition_rows"][cards.columns + 1]
        if (definition_rows <= 0).any():
            raise ValueError("the catalog has no program for a card in the deck format")
        self._programs = catalog_programs(
            self._catalog.buffers["tokens"],
            self._catalog.buffers["lengths"],
            definition_rows,
        )
        self._is_basic = mx.array(cards.basics.astype(np.float32))

        # Non-trainable online empirical frequency buffers (kept outside MLX parameter tree).
        self._seen_copies = np.zeros(self._num_cards, dtype=np.float32)
        self._seen_decks_with_card = np.zeros(self._num_cards, dtype=np.float32)
        self._seen_total_copies = np.float32(0.0)
        self._seen_total_decks = np.float32(0.0)
        self._semantic_cache: mx.array | None = None
        self._cached_identity: str | None = None

        self.card_encoder = _SemanticCardEncoder(self._catalog.embedding_rows, sem_dim)
        self.sem_to_in = nn.Sequential(
            nn.Linear(sem_dim, card_dim), nn.GELU(), nn.Linear(card_dim, card_dim)
        )
        self.sem_to_out = nn.Sequential(
            nn.Linear(sem_dim, card_dim), nn.GELU(), nn.Linear(card_dim, card_dim)
        )
        self.sem_freq_head = nn.Sequential(
            nn.Linear(sem_dim, 64), nn.GELU(), nn.Linear(64, 1)
        )

        self.id_in = mx.zeros((self._num_cards, card_dim), dtype=mx.float32)
        self.id_out = mx.zeros((self._num_cards, card_dim), dtype=mx.float32)
        self.id_bias = mx.zeros((self._num_cards,), dtype=mx.float32)

        self.copy_sem = nn.Linear(sem_dim, 4)
        self.copy_id = mx.zeros((self._num_cards, 4), dtype=mx.float32)
        self.copy_context = nn.Linear(hidden_dim, 4)
        self.copy_context.weight = mx.zeros_like(self.copy_context.weight)
        self.copy_context.bias = mx.zeros_like(self.copy_context.bias)

        self.gameplay_encoder = GameplayContextEncoder(card_dim, context_dim)
        self.context_to_trunk = nn.Linear(context_dim, hidden_dim)
        self.context_to_trunk.weight = mx.zeros_like(self.context_to_trunk.weight)
        self.context_to_trunk.bias = mx.zeros_like(self.context_to_trunk.bias)

        self.input_proj = nn.Linear(4 * card_dim + 8, hidden_dim)
        self.block1 = _ResBlock(hidden_dim, dropout=dropout)
        self.block2 = _ResBlock(hidden_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.out_proj = nn.Linear(hidden_dim, card_dim)

    @property
    def format_identity(self) -> str:
        return self._format_identity

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    @property
    def basics(self) -> np.ndarray:
        return self._basics

    @property
    def num_cards(self) -> int:
        return self._num_cards

    @property
    def sem_dim(self) -> int:
        return self._sem_dim

    @property
    def card_dim(self) -> int:
        return self._card_dim

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def context_dim(self) -> int:
        return self._context_dim

    @property
    def catalog(self) -> CatalogTables:
        return self._catalog

    def clear_caches(self) -> None:
        self._semantic_cache = None
        self._cached_identity = None

    def record_decks(self, decks: np.ndarray, *, decay: float = 1.0) -> None:
        """Update online empirical `CardFrequency` statistics from realized decks `[N, C]`."""
        if len(decks) == 0:
            return
        if not 0.0 < decay <= 1.0:
            raise ValueError("frequency decay must be in (0, 1]")
        copies = decks.sum(axis=0).astype(np.float32)
        presence = (decks > 0).sum(axis=0).astype(np.float32)
        if decay < 1.0:
            factor = np.float32(decay ** len(decks))
            self._seen_copies *= factor
            self._seen_decks_with_card *= factor
            self._seen_total_copies = np.float32(self._seen_total_copies * factor)
            self._seen_total_decks = np.float32(self._seen_total_decks * factor)
        self._seen_copies += copies
        self._seen_decks_with_card += presence
        self._seen_total_copies = np.float32(
            self._seen_total_copies + float(copies.sum())
        )
        self._seen_total_decks = np.float32(self._seen_total_decks + float(len(decks)))
        self._cached_identity = None

    def empirical_distribution(self) -> mx.array:
        eps = 1e-3
        num = self._seen_copies + eps
        return mx.array(num / max(float(num.sum()), 1e-6), dtype=mx.float32)

    @property
    def identity(self) -> str:
        data = encode_safetensors(
            {
                **hypothesizer_parameters(self),
                "program_tokens": self._programs.tokens,
                "program_lengths": np.asarray(
                    self._programs.schedule.lengths, dtype=np.int64
                ),
            },
            {
                "format": self._format_identity,
                "dtype": "torch.float32",
            },
        )
        return sha256(data).hexdigest()

    def semantic_embeddings(self) -> mx.array:
        if not self.training and self._semantic_cache is not None:
            return self._semantic_cache
        weights = self.card_encoder.token_embedding.weight
        _, finished = self.card_encoder.encoder.run(
            weights,
            mx.array(self._programs.tokens, dtype=mx.int32),
            self._programs.schedule.sizes,
        )
        embedded = mx.take(
            finished, mx.array(self._programs.schedule.restore, dtype=mx.int32), axis=0
        )
        if not self.training:
            mx.eval(embedded)
            self._semantic_cache = embedded
        return embedded

    def card_tables(
        self,
        *,
        drop_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        sem = self.semantic_embeddings()
        freq_logits = self.sem_freq_head(sem).squeeze(-1)
        sem_freq_logp = freq_logits - mx.logsumexp(freq_logits, axis=0, keepdims=True)
        sem_freq_p = mx.exp(sem_freq_logp)

        if drop_mask is None and self.training and self._card_dropout > 0.0:
            drop_mask = mx.random.uniform(shape=(self._num_cards,)) < self._card_dropout
        keep = (
            (~drop_mask).astype(sem.dtype)
            if drop_mask is not None
            else mx.ones((self._num_cards,), dtype=sem.dtype)
        )

        seen_copies = mx.array(self._seen_copies, dtype=sem.dtype)
        seen_total = mx.array(float(self._seen_total_copies), dtype=sem.dtype)
        eff_copies = seen_copies * keep
        eff_total = seen_total * mx.maximum(
            mx.mean(keep), mx.array(1e-6, dtype=sem.dtype)
        )
        alpha = self._freq_prior_alpha
        prior_p = (eff_copies + alpha * sem_freq_p) / mx.maximum(
            eff_total + alpha, mx.array(1e-6, dtype=sem.dtype)
        )
        beta = mx.log(mx.maximum(prior_p, mx.array(1e-8, dtype=sem.dtype)))

        card_in = self.sem_to_in(sem) + keep[:, None] * self.id_in
        card_out = self.sem_to_out(sem) + keep[:, None] * self.id_out
        bias = beta + keep * self.id_bias
        copy_table = self.copy_sem(sem) + keep[:, None] * self.copy_id
        return card_in, card_out, bias, copy_table, sem_freq_logp

    def encode_gameplay(
        self,
        gameplay: Sequence[DeckGameplayContext | None] | None,
        batch_size: int,
        card_in: mx.array,
    ) -> mx.array:
        return self.gameplay_encoder(
            gameplay,
            batch_size,
            card_in,
            context_dropout=self._context_dropout if self.training else 0.0,
        )

    def forward_logits(
        self,
        revealed: mx.array,
        sampled: mx.array,
        remaining: mx.array,
        capacities: mx.array,
        *,
        gameplay_vec: mx.array | None = None,
        tables: tuple[mx.array, mx.array, mx.array, mx.array, mx.array] | None = None,
    ) -> mx.array:
        if tables is None:
            tables = self.card_tables()
        card_in, card_out, bias, copy_table, _ = tables

        total = revealed + sampled
        present = (total >= 1).astype(revealed.dtype)
        multi = (total >= 2).astype(revealed.dtype)

        deck_size = mx.maximum(
            mx.sum(total, axis=-1, keepdims=True) + remaining[:, None],
            mx.array(1.0, dtype=revealed.dtype),
        )
        rev_feat = (revealed @ card_in) / 10.0
        samp_feat = (sampled @ card_in) / 10.0
        pres_feat = (present @ card_in) / 10.0
        mult_feat = (multi @ card_in) / 10.0

        is_b = self._is_basic.astype(revealed.dtype)
        rev_basics = mx.sum(revealed * is_b, axis=-1, keepdims=True)
        tot_basics = mx.sum(total * is_b, axis=-1, keepdims=True)
        tot_nonbasics = mx.sum(total, axis=-1, keepdims=True) - tot_basics
        scalars = mx.concatenate(
            [
                mx.sum(revealed, axis=-1, keepdims=True) / deck_size,
                mx.sum(sampled, axis=-1, keepdims=True) / deck_size,
                remaining[:, None] / deck_size,
                rev_basics / deck_size,
                tot_basics / deck_size,
                tot_nonbasics / deck_size,
                tot_basics / 20.0,
                (deck_size - 40.0) / 20.0,
            ],
            axis=-1,
        )

        h = self.input_proj(
            mx.concatenate(
                [rev_feat, samp_feat, pres_feat, mult_feat, scalars], axis=-1
            )
        )
        if gameplay_vec is None:
            gameplay_vec = mx.broadcast_to(
                self.gameplay_encoder.null_context.astype(revealed.dtype)[None, :],
                (revealed.shape[0], self._context_dim),
            )
        h = h + self.context_to_trunk(gameplay_vec)
        h = self.out_norm(self.block2(self.block1(h)))

        query = self.out_proj(h)
        logits = query @ card_out.T + bias[None, :]

        buckets = mx.clip(total.astype(mx.int32), 0, 3)  # [B, C]
        # Gather copy_table[c, buckets[b, c]] via flattened indexing.
        card_ar = mx.arange(self._num_cards, dtype=mx.int32)[None, :]
        flat_idx = card_ar * 4 + buckets
        card_copy_mod = mx.take(copy_table.reshape(-1), flat_idx, axis=0)
        ctx_copy_mod = mx.take_along_axis(self.copy_context(h), buckets, axis=1)
        logits = logits + card_copy_mod + ctx_copy_mod

        legal = capacities > 0
        any_legal = mx.any(legal, axis=-1, keepdims=True)
        fallback = (~any_legal) & (card_ar == 0)
        safe_legal = legal | fallback
        return mx.where(safe_legal, logits, mx.array(-math.inf, dtype=logits.dtype))

    @contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was_training = self.training
        self.eval()
        try:
            yield
        finally:
            if was_training:
                self.train()
                self.clear_caches()

    def next_card(
        self,
        known: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
    ) -> np.ndarray:
        with self._eval_mode():
            tables = self.card_tables()
            rev_a = mx.array(known.astype(np.float32))
            samp_a = mx.zeros_like(rev_a)
            cap_a = mx.array(capacities.astype(np.float32))
            rem_a = mx.ones((len(known),), dtype=mx.float32)
            ctx_vec = self.encode_gameplay(gameplay, len(known), tables[0])
            logits = self.forward_logits(
                rev_a, samp_a, rem_a, cap_a, gameplay_vec=ctx_vec, tables=tables
            )
            probs = mx.softmax(logits, axis=-1)
            mx.eval(probs)
            return arrays.to_numpy(probs)

    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        seed: int,
    ) -> np.ndarray:
        with self._eval_mode():
            batch = len(known)
            max_rem = int(remaining.max()) if batch else 0
            if batch == 0 or max_rem == 0:
                return np.zeros((batch, self._num_cards), dtype=np.int64)
            tables = self.card_tables()
            rev_a = mx.array(known.astype(np.float32))
            samp_np = np.zeros((batch, self._num_cards), dtype=np.int64)
            cap_np = capacities.astype(np.float32).copy()
            rem_np = remaining.astype(np.int64).copy()
            ctx_vec = self.encode_gameplay(gameplay, batch, tables[0])
            rng = np.random.default_rng(int(seed) & 0x7FFFFFFFFFFFFFFF)

            for _ in range(max_rem):
                active = rem_np > 0
                if not active.any():
                    break
                logits = self.forward_logits(
                    rev_a,
                    mx.array(samp_np.astype(np.float32)),
                    mx.array(np.maximum(rem_np, 1).astype(np.float32)),
                    mx.array(cap_np),
                    gameplay_vec=ctx_vec,
                    tables=tables,
                )
                probs = mx.softmax(logits, axis=-1)
                mx.eval(probs)
                probs_np = np.asarray(probs, dtype=np.float64)
                for row in np.flatnonzero(active):
                    p = probs_np[row]
                    p = p / p.sum()
                    pick = int(rng.choice(self._num_cards, p=p))
                    samp_np[row, pick] += 1
                    cap_np[row, pick] -= 1.0
                    rem_np[row] -= 1
            return samp_np

    def order_bound_losses(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        perms: int = 8,
        seed: int = 0,
        drop_mask: mx.array | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if perms < 1:
            raise ValueError("perms must be positive")
        with self._eval_mode():
            tables = self.card_tables(drop_mask=drop_mask)
            rng = np.random.default_rng(seed)
            n = len(known)
            rb_out = np.zeros(n, dtype=np.float64)
            iwae_out = np.zeros(n, dtype=np.float64)
            sizes = residual.sum(axis=1).astype(np.int64)

            chunk = 64
            for start in range(0, n, chunk):
                stop = min(n, start + chunk)
                b = stop - start
                b_known = known[start:stop]
                b_res = residual[start:stop]
                b_cap = capacities[start:stop]
                b_rem = sizes[start:stop]
                max_r = int(b_rem.max()) if b else 0
                if max_r == 0:
                    continue

                bp = b * perms
                seq = np.full((bp, max_r), -1, dtype=np.int64)
                for i in range(b):
                    r = int(b_rem[i])
                    if r == 0:
                        continue
                    nz = np.flatnonzero(b_res[i])
                    expanded = np.repeat(nz, b_res[i, nz])
                    for p in range(perms):
                        seq[i * perms + p, :r] = rng.permutation(expanded)

                b_ctx = (
                    None
                    if gameplay is None
                    else [gameplay[start + i] for i in range(b)]
                )
                ctx_b = self.encode_gameplay(b_ctx, b, tables[0])
                ctx_bp = mx.repeat(ctx_b, perms, axis=0)

                rev_a = mx.array(np.repeat(b_known, perms, axis=0).astype(np.float32))
                samp_np = np.zeros((bp, self._num_cards), dtype=np.float32)
                unseen_np = np.repeat(b_res, perms, axis=0).astype(np.float32)
                cap_np = np.repeat(b_cap, perms, axis=0).astype(np.float32)

                perm_logp = np.zeros(bp, dtype=np.float64)
                rb_loss = np.zeros(bp, dtype=np.float64)
                row_ar = np.arange(bp)

                for t in range(max_r):
                    rem_np = unseen_np.sum(axis=-1)
                    active = rem_np > 0
                    if not active.any():
                        break
                    logits = self.forward_logits(
                        rev_a,
                        mx.array(samp_np),
                        mx.array(np.maximum(rem_np, 1.0)),
                        mx.array(cap_np),
                        gameplay_vec=ctx_bp,
                        tables=tables,
                    )
                    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    mx.eval(log_probs)
                    lp_np = np.asarray(log_probs, dtype=np.float64)

                    safe_lp = np.where(unseen_np > 0, lp_np, 0.0)
                    target = unseen_np / np.maximum(rem_np, 1.0)[:, None]
                    step_rb = -(target * safe_lp).sum(axis=-1)
                    rb_loss += np.where(active, step_rb, 0.0)

                    next_c = np.maximum(seq[:, t], 0)
                    step_lp = lp_np[row_ar, next_c]
                    perm_logp += np.where(active, step_lp, 0.0)

                    act_rows = row_ar[active]
                    act_cards = next_c[active]
                    samp_np[act_rows, act_cards] += 1.0
                    unseen_np[act_rows, act_cards] -= 1.0
                    cap_np[act_rows, act_cards] -= 1.0

                rb_out[start:stop] = rb_loss.reshape(b, perms).mean(axis=1)
                lp_b = perm_logp.reshape(b, perms)
                max_lp = lp_b.max(axis=1, keepdims=True)
                lse = max_lp.squeeze(1) + np.log(np.exp(lp_b - max_lp).sum(axis=1))
                iwae_out[start:stop] = -(lse - math.log(perms))

            return rb_out, iwae_out


# ---------------------------------------------------------------------------
# Checkpoint serialization with canonical Torch-compatible parameter names


def hypothesizer_parameters(model: OpponentDeckHypothesizer) -> dict[str, np.ndarray]:
    saved: dict[str, np.ndarray] = {}
    for mlx_name, value in tree_flatten(model.parameters()):
        canonical = mlx_to_canonical_name(mlx_name)
        saved[canonical] = np.asarray(
            arrays.to_numpy(value), dtype=np.float32, order="C"
        )
    saved["seen_copies"] = model._seen_copies.astype(np.float32, copy=True)
    saved["seen_decks_with_card"] = model._seen_decks_with_card.astype(
        np.float32, copy=True
    )
    saved["seen_total_copies"] = np.asarray(model._seen_total_copies, dtype=np.float32)
    saved["seen_total_decks"] = np.asarray(model._seen_total_decks, dtype=np.float32)
    return saved


def hypothesizer_metadata(
    model: OpponentDeckHypothesizer,
    *,
    seen_games: int = 0,
    seed: int = 0,
    fit_metrics: Mapping[str, float] | None = None,
) -> OpponentDeckHypothesizerMetadata:
    return OpponentDeckHypothesizerMetadata(
        keys=model.keys,
        basics=tuple(bool(flag) for flag in model.basics),
        format_identity=model.format_identity,
        sem_dim=model.sem_dim,
        card_dim=model.card_dim,
        hidden_dim=model.hidden_dim,
        context_dim=model.context_dim,
        seen_games=seen_games,
        seen_decks=int(round(float(model._seen_total_decks))),
        seed=seed,
        fit_metrics={} if fit_metrics is None else dict(fit_metrics),
        definition_keys=tuple(writer_catalog()["definition_keys"]),
    )


def save_deck_hypothesizer(
    model: OpponentDeckHypothesizer,
    path: Path,
    *,
    seen_games: int = 0,
    seed: int = 0,
    fit_metrics: Mapping[str, float] | None = None,
) -> OpponentDeckHypothesizerMetadata:
    metadata = hypothesizer_metadata(
        model, seen_games=seen_games, seed=seed, fit_metrics=fit_metrics
    )
    payload = encode_safetensors(
        {
            **hypothesizer_parameters(model),
            "tokens": model.catalog.buffers["tokens"],
            "lengths": model.catalog.buffers["lengths"],
            **token_joins(model.catalog),
        },
        {
            "format": FORMAT,
            "hypothesizer": metadata.model_dump_json(),
        },
    )
    with atomic_output(path) as output:
        output.write(payload)
    return metadata


def load_deck_hypothesizer(
    path: Path,
    fmt: Format,
    *,
    device: str = "mps",
    catalog: CatalogTables | None = None,
) -> OpponentDeckHypothesizer:
    raw = path.read_bytes()
    loaded_arrays, header = decode_safetensors(raw)
    metadata = parse_deck_hypothesizer_metadata(header)
    base_catalog = hypothesis_catalog() if catalog is None else catalog
    joins = token_joins(base_catalog)
    token_param = "card_encoder.token_embedding.weight"

    bound_catalog = base_catalog
    if all(k in loaded_arrays for k in ("tokens", "lengths", *joins)):
        old = {k: loaded_arrays.pop(k) for k in ("tokens", "lengths", *joins)}
        buffers = {**base_catalog.buffers, **joins}
        definitions = metadata.definition_keys
        now = writer_catalog()["definition_keys"]
        if len(definitions) != len(old["tokens"]):
            raise ValueError("writer catalog does not identify each stored program")
        current_rows = {key: i for i, key in enumerate(now)}

        def reference(value: int) -> int:
            if value >= len(definitions) or definitions[value] not in current_rows:
                raise ValueError(
                    f"missing referenced definition for writer row {value}"
                )
            return current_rows[definitions[value]]

        programs = [
            (i, current_rows[key])
            for i, key in enumerate(definitions)
            if key in current_rows
        ]
        weights, _ = rebind_program_tokens(
            loaded_arrays[token_param],
            old,
            buffers,
            base_catalog.embedding_rows,
            programs,
            reference,
        )
        loaded_arrays[token_param] = weights
        bound_catalog = replace(
            base_catalog,
            buffers={key: buffers[key] for key in base_catalog.buffers},
            embedding_rows=len(weights),
        )

    with mx.stream(arrays.mlx_device(device)):
        model = OpponentDeckHypothesizer(
            fmt,
            sem_dim=metadata.sem_dim,
            card_dim=metadata.card_dim,
            hidden_dim=metadata.hidden_dim,
            context_dim=metadata.context_dim,
            catalog=bound_catalog,
        )
        # Rebind buffers first.
        model._seen_copies = rebind_keyed_array(
            loaded_arrays["seen_copies"], metadata.keys, model.keys
        ).astype(np.float32)
        model._seen_decks_with_card = rebind_keyed_array(
            loaded_arrays["seen_decks_with_card"], metadata.keys, model.keys
        ).astype(np.float32)
        model._seen_total_copies = np.float32(float(loaded_arrays["seen_total_copies"]))
        model._seen_total_decks = np.float32(float(loaded_arrays["seen_total_decks"]))

        # Rebind MLX parameters by canonical name.
        mlx_updates: list[tuple[str, mx.array]] = []
        for mlx_name, current in tree_flatten(model.parameters()):
            canonical = mlx_to_canonical_name(mlx_name)
            if canonical not in loaded_arrays:
                raise ValueError(
                    f"missing parameter {canonical!r} in deck hypothesizer checkpoint"
                )
            arr = loaded_arrays[canonical]
            if canonical in KEYED_TENSORS:
                arr = rebind_keyed_array(arr, metadata.keys, model.keys)
            mlx_updates.append((mlx_name, mx.array(arr, dtype=current.dtype)))
        model.update(tree_unflatten(mlx_updates))
        mx.eval(model.parameters())
    model.eval()
    model.clear_caches()
    return model
