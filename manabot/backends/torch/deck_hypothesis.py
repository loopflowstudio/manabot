"""Order-agnostic sequential opponent deck hypothesizer with gameplay context.

`OpponentDeckHypothesizer` generates complete opponent main decks one card at a
time over arbitrary draw orders with zero parametric distributional assumptions
(learning sharp land totals, curves, synergies, and copy-count structure directly
from data).

Per-card parameters (`id_in`, `id_out`, `id_bias`, `copy_id`) and online empirical
frequency buffers (`seen_copies`, `seen_decks_with_card`) are bound strictly by
definition key and regularized with whole-card dropout so unseen or rare cards
fall back smoothly to `SemanticCardEncoder` and its semantic frequency prior.

An optional self-contained `GameplayContextEncoder` summarizes strictly
viewer-safe board state and public commitment history, trained with context
dropout so the same weights operate cleanly in both live games and counts-only
mode.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch import arrays
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.belief.deck_belief import Format, format_cards
from manabot.belief.deck_gameplay import (
    BOARD_SCALAR_DIM,
    NUM_EVENT_KINDS,
    DeckGameplayContext,
)
from manabot.belief.deck_hypothesis import (
    FORMAT,
    OpponentDeckHypothesizerMetadata,
    parse_deck_hypothesizer_metadata,
)
from manabot.infra.files import atomic_output
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.binding import packed, rebind_program_tokens
from manabot.policy.catalog import CatalogTables, catalog_tables
from manabot.policy.checkpoint import (
    decode_safetensors,
    encode_safetensors,
)
from manabot.policy.prepare import catalog_programs
import managym


def hypothesis_catalog() -> CatalogTables:
    return catalog_tables(managym.WORLD_SETUP, records=False, decision_memory=False)


def token_joins(catalog: CatalogTables) -> dict[str, np.ndarray]:
    return {
        "record_token_keys": np.asarray(
            [packed(kind, value) for kind, value in catalog.vocabulary],
            dtype=np.int64,
        ),
        "record_token_rows": np.arange(1, len(catalog.vocabulary) + 1),
    }


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.fc1(F.gelu(self.norm(x)))
        h = self.drop(F.gelu(h))
        return x + self.fc2(h)


class GameplayContextEncoder(nn.Module):
    """Encodes viewer-safe board scalars, opponent public zones, and event history."""

    def __init__(self, card_dim: int, context_dim: int) -> None:
        super().__init__()
        self.card_dim = card_dim
        self.context_dim = context_dim
        self.board_mlp = nn.Sequential(
            nn.Linear(BOARD_SCALAR_DIM + 2 * card_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.GELU(),
            nn.Linear(context_dim, context_dim),
        )
        self.kind_emb = nn.Embedding(NUM_EVENT_KINDS, context_dim, padding_idx=0)
        self.actor_emb = nn.Embedding(2, context_dim)
        self.card_proj = nn.Linear(card_dim, context_dim)
        self.scalar_proj = nn.Linear(3, context_dim)
        self.event_in_norm = nn.LayerNorm(context_dim)
        self.event_gru = nn.GRU(context_dim, context_dim, batch_first=True)
        self.out_norm = nn.LayerNorm(context_dim)
        self.null_context = nn.Parameter(torch.zeros(context_dim))

    def forward(
        self,
        contexts: Sequence[DeckGameplayContext | None] | None,
        batch_size: int,
        card_in: Tensor,
        *,
        context_dropout: float = 0.0,
    ) -> Tensor:
        device = card_in.device
        dtype = card_in.dtype
        null = self.null_context.to(device=device, dtype=dtype)
        if contexts is None:
            return null.unsqueeze(0).expand(batch_size, -1)

        if len(contexts) != batch_size:
            raise ValueError(
                f"gameplay contexts length {len(contexts)} != batch size {batch_size}"
            )

        present_indices = [i for i, ctx in enumerate(contexts) if ctx is not None]
        if not present_indices:
            return null.unsqueeze(0).expand(batch_size, -1)

        if self.training and context_dropout > 0.0:
            keep = torch.rand(len(present_indices), device="cpu") >= context_dropout
            present_indices = [
                idx
                for idx, flag in zip(present_indices, keep.tolist(), strict=True)
                if flag
            ]
            if not present_indices:
                return null.unsqueeze(0).expand(batch_size, -1)

        active_ctx = [contexts[i] for i in present_indices]
        assert all(ctx is not None for ctx in active_ctx)
        scalars = torch.from_numpy(
            np.stack([ctx.board_scalars for ctx in active_ctx])  # type: ignore[union-attr]
        ).to(device=device, dtype=dtype)
        opp_bf = torch.from_numpy(
            np.stack([ctx.opp_battlefield_counts for ctx in active_ctx])  # type: ignore[union-attr]
        ).to(device=device, dtype=dtype)
        opp_gy = torch.from_numpy(
            np.stack([ctx.opp_graveyard_counts for ctx in active_ctx])  # type: ignore[union-attr]
        ).to(device=device, dtype=dtype)

        bf_feat = (opp_bf @ card_in) / 10.0
        gy_feat = (opp_gy @ card_in) / 10.0
        board_h = self.board_mlp(torch.cat((scalars, bf_feat, gy_feat), dim=-1))

        # Encode non-empty event timelines with GRU.
        nonempty = [
            j
            for j, ctx in enumerate(active_ctx)
            if len(ctx.event_kinds) > 0  # type: ignore[union-attr]
        ]
        event_h = torch.zeros_like(board_h)
        if nonempty:
            max_len = max(len(active_ctx[j].event_kinds) for j in nonempty)  # type: ignore[union-attr]
            m = len(nonempty)
            kinds_np = np.zeros((m, max_len), dtype=np.int64)
            actors_np = np.zeros((m, max_len), dtype=np.int64)
            cards_np = np.full((m, max_len), -1, dtype=np.int64)
            ev_scalars_np = np.zeros((m, max_len, 3), dtype=np.float32)
            lengths = np.empty(m, dtype=np.int64)
            for row, j in enumerate(nonempty):
                ctx = active_ctx[j]
                assert ctx is not None
                t = len(ctx.event_kinds)
                lengths[row] = t
                kinds_np[row, :t] = ctx.event_kinds
                actors_np[row, :t] = ctx.event_actors
                cards_np[row, :t] = ctx.event_cards
                ev_scalars_np[row, :t] = ctx.event_scalars

            kinds_t = torch.from_numpy(kinds_np).to(device=device)
            actors_t = torch.from_numpy(actors_np).to(device=device)
            cards_t = torch.from_numpy(cards_np).to(device=device)
            ev_scalars_t = torch.from_numpy(ev_scalars_np).to(
                device=device, dtype=dtype
            )

            has_card = cards_t >= 0
            safe_cards = cards_t.clamp_min(0)
            card_vecs = card_in[safe_cards] * has_card.unsqueeze(-1).to(dtype)

            step_in = self.event_in_norm(
                self.kind_emb(kinds_t)
                + self.actor_emb(actors_t)
                + self.card_proj(card_vecs)
                + self.scalar_proj(ev_scalars_t)
            )
            outputs, _ = self.event_gru(step_in)
            last_idx = torch.from_numpy(lengths - 1).to(device=device)
            final_states = outputs[torch.arange(m, device=device), last_idx]
            event_h[torch.as_tensor(nonempty, device=device, dtype=torch.long)] = (
                final_states
            )

        encoded = self.out_norm(board_h + event_h)
        if len(present_indices) == batch_size:
            return encoded
        out = null.unsqueeze(0).expand(batch_size, -1).clone()
        out[torch.as_tensor(present_indices, device=device, dtype=torch.long)] = encoded
        return out


class OpponentDeckHypothesizer(nn.Module):
    """Order-agnostic sequential opponent deck hypothesizer implementing `DeckHypothesisModel`."""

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
        self.format_identity = cards.format_identity
        self.keys = cards.keys
        self.basics = cards.basics
        self.num_cards = len(cards.keys)
        self.sem_dim = sem_dim
        self.card_dim = card_dim
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.card_dropout = card_dropout
        self.context_dropout = context_dropout
        self.freq_prior_alpha = freq_prior_alpha

        self.catalog = hypothesis_catalog() if catalog is None else catalog
        self.card_encoder = SemanticCardEncoder(self.catalog, sem_dim)
        definition_rows = self.catalog.buffers["definition_rows"][cards.columns + 1]
        if (definition_rows <= 0).any():
            raise ValueError("the catalog has no program for a card in the deck format")
        self.programs = catalog_programs(
            self.catalog.buffers["tokens"],
            self.catalog.buffers["lengths"],
            definition_rows,
        )
        self.register_buffer(
            "is_basic", torch.as_tensor(cards.basics.copy(), dtype=torch.float32)
        )

        # Online empirical CardFrequency statistics (key-bound on checkpoint save/load).
        self.register_buffer(
            "seen_copies", torch.zeros(self.num_cards, dtype=torch.float32)
        )
        self.register_buffer(
            "seen_decks_with_card", torch.zeros(self.num_cards, dtype=torch.float32)
        )
        self.register_buffer(
            "seen_total_copies", torch.tensor(0.0, dtype=torch.float32)
        )
        self.register_buffer("seen_total_decks", torch.tensor(0.0, dtype=torch.float32))

        # Semantic -> card_in / card_out / frequency prior projections.
        self.sem_to_in = nn.Sequential(
            nn.Linear(sem_dim, card_dim), nn.GELU(), nn.Linear(card_dim, card_dim)
        )
        self.sem_to_out = nn.Sequential(
            nn.Linear(sem_dim, card_dim), nn.GELU(), nn.Linear(card_dim, card_dim)
        )
        self.sem_freq_head = nn.Sequential(
            nn.Linear(sem_dim, 64), nn.GELU(), nn.Linear(64, 1)
        )

        # Definition-keyed per-card residuals (zero-initialized so semantic path works from step 0).
        self.id_in = nn.Parameter(torch.zeros(self.num_cards, card_dim))
        self.id_out = nn.Parameter(torch.zeros(self.num_cards, card_dim))
        self.id_bias = nn.Parameter(torch.zeros(self.num_cards))

        # Copy-count modulation (0, 1, 2, 3+ copies already in deck).
        self.copy_sem = nn.Linear(sem_dim, 4)
        self.copy_id = nn.Parameter(torch.zeros(self.num_cards, 4))
        self.copy_context = nn.Linear(hidden_dim, 4)
        nn.init.zeros_(self.copy_context.weight)
        nn.init.zeros_(self.copy_context.bias)

        # Self-contained viewer-safe gameplay context encoder (zero-init trunk residual).
        self.gameplay_encoder = GameplayContextEncoder(card_dim, context_dim)
        self.context_to_trunk = nn.Linear(context_dim, hidden_dim)
        nn.init.zeros_(self.context_to_trunk.weight)
        nn.init.zeros_(self.context_to_trunk.bias)

        # Two-channel count summary trunk: revealed, sampled, present>=1, multi>=2 + 8 scalars.
        self.input_proj = nn.Linear(4 * card_dim + 8, hidden_dim)
        self.block1 = _ResBlock(hidden_dim, dropout=dropout)
        self.block2 = _ResBlock(hidden_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, card_dim)

        self.register_buffer("semantic_cache", None, persistent=False)
        self._cached_identity: str | None = None
        self._cache_versions: tuple[tuple[int, int, torch.dtype], ...] = ()
        self.register_load_state_dict_post_hook(self.clear_loaded_caches)

    def clear_loaded_caches(self, _module: nn.Module, _keys: object) -> None:
        self.semantic_cache = None
        self._cached_identity = None

    def refresh_caches(self) -> bool:
        """Invalidate cached inference state after weight or frequency updates."""
        tensors = (*self.parameters(), self.seen_copies, self.seen_total_copies)
        cacheable = not any(t.is_inference() for t in tensors)
        versions = (
            tuple((id(t), t._version, t.dtype) for t in tensors) if cacheable else ()
        )
        if not cacheable or versions != self._cache_versions:
            self.semantic_cache = None
            self._cached_identity = None
            self._cache_versions = versions
        return cacheable

    def train(self, mode: bool = True) -> "OpponentDeckHypothesizer":
        self.semantic_cache = None
        super().train(mode)
        return self

    @torch.no_grad()
    def record_decks(self, decks: np.ndarray, *, decay: float = 1.0) -> None:
        """Update online empirical `CardFrequency` statistics from realized decks `[N, C]`."""
        if len(decks) == 0:
            return
        if not 0.0 < decay <= 1.0:
            raise ValueError("frequency decay must be in (0, 1]")
        device = self.seen_copies.device
        copies = torch.as_tensor(decks.sum(axis=0), device=device, dtype=torch.float32)
        presence = torch.as_tensor(
            (decks > 0).sum(axis=0), device=device, dtype=torch.float32
        )
        if decay < 1.0:
            factor = decay ** len(decks)
            self.seen_copies.mul_(factor)
            self.seen_decks_with_card.mul_(factor)
            self.seen_total_copies.mul_(factor)
            self.seen_total_decks.mul_(factor)
        self.seen_copies.add_(copies)
        self.seen_decks_with_card.add_(presence)
        self.seen_total_copies.add_(float(copies.sum().item()))
        self.seen_total_decks.add_(float(len(decks)))
        self._cached_identity = None

    def empirical_distribution(self) -> Tensor:
        """Smoothed empirical card distribution over training decks seen so far."""
        eps = 1e-3
        num = self.seen_copies + eps
        return num / num.sum().clamp_min(1e-6)

    @property
    def identity(self) -> str:
        cacheable = self.refresh_caches()
        if self._cached_identity is not None:
            return self._cached_identity
        data = encode_safetensors(
            {
                **hypothesizer_parameters(self),
                "program_tokens": self.programs.tokens,
                "program_lengths": np.asarray(
                    self.programs.schedule.lengths, dtype=np.int64
                ),
            },
            {
                "format": self.format_identity,
                "dtype": str(self.card_encoder.token_embedding.weight.dtype),
            },
        )
        digest = sha256(data).hexdigest()
        if cacheable:
            self._cached_identity = digest
        return digest

    def semantic_embeddings(self) -> Tensor:
        cacheable = (
            not self.training and self.refresh_caches() and not torch.is_grad_enabled()
        )
        if self.semantic_cache is not None and (
            not torch.is_grad_enabled()
            or not self.card_encoder.token_embedding.weight.requires_grad
        ):
            return self.semantic_cache
        device = arrays.device_of(self)
        programs = arrays.on_device(self.programs, device)
        table = self.card_encoder.definitions(programs)
        embedded = table[programs.rows]
        if cacheable:
            self.semantic_cache = embedded
        return embedded

    def card_tables(
        self,
        *,
        drop_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return `(card_in, card_out, bias, copy_table, sem_freq_logp)`."""
        sem = self.semantic_embeddings()
        device = sem.device
        dtype = sem.dtype
        sem_freq_logp = F.log_softmax(self.sem_freq_head(sem).squeeze(-1), dim=0)
        sem_freq_p = sem_freq_logp.exp()

        if drop_mask is None and self.training and self.card_dropout > 0.0:
            drop_mask = torch.rand(self.num_cards, device=device) < self.card_dropout
        keep = (
            (~drop_mask).to(dtype)
            if drop_mask is not None
            else torch.ones(self.num_cards, device=device, dtype=dtype)
        )

        eff_copies = self.seen_copies.to(dtype) * keep
        eff_total = self.seen_total_copies.to(dtype) * keep.mean().clamp_min(1e-6)
        alpha = self.freq_prior_alpha
        prior_p = (eff_copies + alpha * sem_freq_p) / (eff_total + alpha).clamp_min(
            1e-6
        )
        beta = prior_p.clamp_min(1e-8).log()

        card_in = self.sem_to_in(sem) + keep[:, None] * self.id_in
        card_out = self.sem_to_out(sem) + keep[:, None] * self.id_out
        bias = beta + keep * self.id_bias
        copy_table = self.copy_sem(sem) + keep[:, None] * self.copy_id
        return card_in, card_out, bias, copy_table, sem_freq_logp

    def encode_gameplay(
        self,
        gameplay: Sequence[DeckGameplayContext | None] | None,
        batch_size: int,
        card_in: Tensor,
    ) -> Tensor:
        return self.gameplay_encoder(
            gameplay,
            batch_size,
            card_in,
            context_dropout=self.context_dropout if self.training else 0.0,
        )

    def forward_logits(
        self,
        revealed: Tensor,
        sampled: Tensor,
        remaining: Tensor,
        capacities: Tensor,
        *,
        gameplay_vec: Tensor | None = None,
        tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        device = revealed.device
        if tables is None:
            tables = self.card_tables()
        card_in, card_out, bias, copy_table, _ = tables

        total = revealed + sampled
        present = (total >= 1).to(revealed.dtype)
        multi = (total >= 2).to(revealed.dtype)

        deck_size = (total.sum(dim=-1, keepdim=True) + remaining[:, None]).clamp_min(
            1.0
        )
        rev_feat = (revealed @ card_in) / 10.0
        samp_feat = (sampled @ card_in) / 10.0
        pres_feat = (present @ card_in) / 10.0
        mult_feat = (multi @ card_in) / 10.0

        is_b = self.is_basic.to(revealed.dtype)
        rev_basics = (revealed * is_b).sum(dim=-1, keepdim=True)
        tot_basics = (total * is_b).sum(dim=-1, keepdim=True)
        tot_nonbasics = total.sum(dim=-1, keepdim=True) - tot_basics
        scalars = torch.cat(
            (
                revealed.sum(dim=-1, keepdim=True) / deck_size,
                sampled.sum(dim=-1, keepdim=True) / deck_size,
                remaining[:, None] / deck_size,
                rev_basics / deck_size,
                tot_basics / deck_size,
                tot_nonbasics / deck_size,
                tot_basics / 20.0,
                (deck_size - 40.0) / 20.0,
            ),
            dim=-1,
        )

        h = self.input_proj(
            torch.cat((rev_feat, samp_feat, pres_feat, mult_feat, scalars), dim=-1)
        )
        if gameplay_vec is None:
            gameplay_vec = (
                self.gameplay_encoder.null_context.to(
                    device=device, dtype=revealed.dtype
                )
                .unsqueeze(0)
                .expand(len(revealed), -1)
            )
        h = h + self.context_to_trunk(gameplay_vec)
        h = self.out_norm(self.block2(self.block1(h)))

        query = self.out_proj(h)
        logits = query @ card_out.T + bias[None, :]

        buckets = total.long().clamp(0, 3)
        card_copy_mod = copy_table.T[
            buckets, torch.arange(self.num_cards, device=device)[None, :]
        ]
        ctx_copy_mod = self.copy_context(h).gather(1, buckets)
        logits = logits + card_copy_mod + ctx_copy_mod

        legal = capacities > 0
        # Keep a dummy index finite if a row has no remaining legal slots.
        safe_legal = legal | (
            ~legal.any(dim=-1, keepdim=True)
            & (torch.arange(self.num_cards, device=device)[None, :] == 0)
        )
        return logits.masked_fill(~safe_legal, -torch.inf)

    @torch.inference_mode()
    def next_card(
        self,
        known: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
    ) -> np.ndarray:
        """Next-card probabilities `[batch, cards]` for Foretold / hidden-slot sightings."""
        was_training = self.training
        self.eval()
        try:
            device = arrays.device_of(self)
            tables = self.card_tables()
            rev_t = arrays.from_numpy(known.astype(np.float32), device)
            samp_t = torch.zeros_like(rev_t)
            cap_t = arrays.from_numpy(capacities.astype(np.float32), device)
            rem_t = torch.ones(len(known), device=device, dtype=torch.float32)
            ctx_vec = self.encode_gameplay(gameplay, len(known), tables[0])
            logits = self.forward_logits(
                rev_t, samp_t, rem_t, cap_t, gameplay_vec=ctx_vec, tables=tables
            )
            return arrays.to_numpy(F.softmax(logits, dim=-1))
        finally:
            if was_training:
                self.train()

    @torch.inference_mode()
    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        seed: int,
    ) -> np.ndarray:
        """Sample residual main-deck counts `[batch, cards]` sequentially."""
        was_training = self.training
        self.eval()
        try:
            batch = len(known)
            max_rem = int(remaining.max()) if batch else 0
            if batch == 0 or max_rem == 0:
                return np.zeros((batch, self.num_cards), dtype=np.int64)
            device = arrays.device_of(self)
            tables = self.card_tables()
            rev_t = arrays.from_numpy(known.astype(np.float32), device)
            samp_t = torch.zeros_like(rev_t)
            cap_t = arrays.from_numpy(capacities.astype(np.float32), device)
            rem_t = arrays.from_numpy(remaining.astype(np.float32), device)
            ctx_vec = self.encode_gameplay(gameplay, batch, tables[0])
            generator = torch.Generator(device="cpu").manual_seed(
                int(seed) & 0x7FFFFFFFFFFFFFFF
            )
            row_ar = torch.arange(batch, device=device)

            for _ in range(max_rem):
                active = rem_t > 0
                if not active.any():
                    break
                logits = self.forward_logits(
                    rev_t,
                    samp_t,
                    rem_t.clamp_min(1.0),
                    cap_t,
                    gameplay_vec=ctx_vec,
                    tables=tables,
                )
                probs = F.softmax(logits, dim=-1).cpu()
                picks = (
                    torch.multinomial(probs, 1, generator=generator)
                    .squeeze(-1)
                    .to(device)
                )
                inc = active.to(samp_t.dtype)
                samp_t[row_ar, picks] += inc
                cap_t[row_ar, picks] -= inc
                rem_t = (rem_t - inc).clamp_min(0.0)

            return arrays.to_numpy(samp_t).astype(np.int64)
        finally:
            if was_training:
                self.train()

    @torch.inference_mode()
    def order_bound_losses(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        perms: int = 8,
        seed: int = 0,
        drop_mask: Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-row `(rb_ordered_nll, iwae_ordered_nll)` upper bounds.

        Both values (divided by `R`) upper-bound exact multiset ordered-draw NLL.
        """
        if perms < 1:
            raise ValueError("perms must be positive")
        was_training = self.training
        self.eval()
        try:
            device = arrays.device_of(self)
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
                ctx_bp = ctx_b.repeat_interleave(perms, dim=0)

                rev_t = arrays.from_numpy(
                    np.repeat(b_known, perms, axis=0).astype(np.float32), device
                )
                samp_t = torch.zeros_like(rev_t)
                unseen_t = arrays.from_numpy(
                    np.repeat(b_res, perms, axis=0).astype(np.float32), device
                )
                cap_t = arrays.from_numpy(
                    np.repeat(b_cap, perms, axis=0).astype(np.float32), device
                )
                seq_t = arrays.from_numpy(seq, device)

                perm_logp = torch.zeros(bp, device=device, dtype=torch.float32)
                rb_loss = torch.zeros(bp, device=device, dtype=torch.float32)
                row_ar = torch.arange(bp, device=device)

                for t in range(max_r):
                    rem_t = unseen_t.sum(dim=-1)
                    active = rem_t > 0
                    if not active.any():
                        break
                    logits = self.forward_logits(
                        rev_t,
                        samp_t,
                        rem_t.clamp_min(1.0),
                        cap_t,
                        gameplay_vec=ctx_bp,
                        tables=tables,
                    )
                    log_probs = F.log_softmax(logits, dim=-1)
                    safe_lp = torch.where(unseen_t > 0, log_probs, 0.0)
                    target = unseen_t / rem_t.clamp_min(1.0)[:, None]
                    step_rb = -(target * safe_lp).sum(dim=-1)
                    rb_loss = rb_loss + torch.where(active, step_rb, 0.0)

                    next_c = seq_t[:, t].clamp_min(0)
                    step_lp = log_probs[row_ar, next_c]
                    perm_logp = perm_logp + torch.where(active, step_lp, 0.0)

                    inc = torch.zeros_like(samp_t)
                    inc[row_ar[active], next_c[active]] = 1.0
                    samp_t = samp_t + inc
                    unseen_t = unseen_t - inc
                    cap_t = cap_t - inc

                # Accumulate logsumexp in float64 on CPU for MPS compatibility.
                rb_out[start:stop] = (
                    rb_loss.cpu().double().view(b, perms).mean(dim=1).numpy()
                )
                lp_b = perm_logp.cpu().double().view(b, perms)
                iwae_out[start:stop] = -(
                    torch.logsumexp(lp_b, dim=1) - math.log(perms)
                ).numpy()

            return rb_out, iwae_out
        finally:
            if was_training:
                self.train()


# ---------------------------------------------------------------------------
# Checkpoint serialization with definition-key and token rebinding

_KEYED_TENSORS = (
    "id_in",
    "id_out",
    "id_bias",
    "copy_id",
    "seen_copies",
    "seen_decks_with_card",
)


def hypothesizer_parameters(model: OpponentDeckHypothesizer) -> dict[str, np.ndarray]:
    saved: dict[str, np.ndarray] = {}
    for name, value in model.state_dict().items():
        if name in ("semantic_cache", "is_basic") or name.startswith(
            "card_encoder.definition_"
        ):
            continue
        saved[name] = arrays.to_numpy(value)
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
        seen_decks=int(round(float(model.seen_total_decks.item()))),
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


def _rebind_keyed_array(
    saved: np.ndarray,
    saved_keys: Sequence[str],
    target_keys: Sequence[str],
) -> np.ndarray:
    """Project a saved `[C_saved, ...]` tensor into `target_keys` order; new keys zero."""
    out = np.zeros((len(target_keys), *saved.shape[1:]), dtype=saved.dtype)
    index = {key: i for i, key in enumerate(saved_keys)}
    for dest, key in enumerate(target_keys):
        src = index.get(key)
        if src is not None:
            out[dest] = saved[src]
    return out


def load_deck_hypothesizer(
    path: Path,
    fmt: Format,
    *,
    device: str = "cpu",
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

    model = OpponentDeckHypothesizer(
        fmt,
        sem_dim=metadata.sem_dim,
        card_dim=metadata.card_dim,
        hidden_dim=metadata.hidden_dim,
        context_dim=metadata.context_dim,
        catalog=bound_catalog,
    )

    state = model.state_dict()
    rebound: dict[str, Tensor] = {}
    for name, current in state.items():
        if name in ("semantic_cache", "is_basic") or name.startswith(
            "card_encoder.definition_"
        ):
            rebound[name] = current
            continue
        if name not in loaded_arrays:
            raise ValueError(
                f"missing parameter {name!r} in deck hypothesizer checkpoint"
            )
        arr = loaded_arrays[name]
        if name in _KEYED_TENSORS:
            arr = _rebind_keyed_array(arr, metadata.keys, model.keys)
        rebound[name] = torch.as_tensor(arr, dtype=current.dtype)

    model.load_state_dict(rebound, strict=True)
    model.to(device)
    model.eval()
    return model
