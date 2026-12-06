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

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch import arrays
from manabot.backends.torch.deck_hypothesis_archetype import (
    ArchetypeHead,
    ArchetypeLabels,
    ArchetypeReadout,
)
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.belief.deck_belief import Format, format_cards
from manabot.belief.deck_gameplay import (
    BOARD_SCALAR_DIM,
    NUM_EVENT_KINDS,
    DeckGameplayContext,
)
from manabot.belief.deck_hypothesis import (
    FORMAT,
    KEYED_TENSORS,
    ArchetypeSettings,
    MemberFormat,
    OpponentDeckHypothesizerMetadata,
    bind_hypothesis_catalog,
    hypothesis_catalog,
    member_card_masks,
    parse_deck_hypothesizer_metadata,
    rebind_keyed_array,
    token_joins,
)
from manabot.belief.deck_stats import COLOR_DIM, card_slots, deck_stats
from manabot.infra.files import atomic_output
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.catalog import CatalogTables
from manabot.policy.checkpoint import (
    encode_safetensors,
    read_safetensors,
)
from manabot.policy.prepare import catalog_programs

MEMBER_DROPOUT = 0.2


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


@dataclass(frozen=True, slots=True)
class CardTables:
    """Card features and priors, with a leading member axis when configured."""

    card_in: Tensor
    card_out: Tensor
    bias: Tensor
    copy_table: Tensor
    sem_freq_logp: Tensor
    format_vec: Tensor | None = None


@dataclass(frozen=True, slots=True)
class DrawLossSplit:
    """Per-deck loss contributions, in nats before normalization by draw counts."""

    basic: np.ndarray
    nonbasic: np.ndarray


@dataclass(frozen=True, slots=True)
class OrderedDeckScores:
    rb_nll: np.ndarray
    iwae_nll: np.ndarray
    iwae_draws: DrawLossSplit
    order_kl: np.ndarray
    first_draw: DrawLossSplit


class OpponentDeckHypothesizer(nn.Module):
    """Order-agnostic sequential opponent deck hypothesizer implementing `DeckHypothesisModel`."""

    def __init__(
        self,
        fmt: Format,
        *,
        members: Sequence[MemberFormat] = (),
        member_dropout: float = MEMBER_DROPOUT,
        archetypes: ArchetypeSettings | None = None,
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
        self.members = tuple(members)
        self.archetypes = archetypes
        if not 0.0 <= member_dropout <= 1.0:
            raise ValueError("member dropout must be in [0, 1]")
        self.member_dropout = member_dropout
        self.register_buffer(
            "member_mask",
            torch.from_numpy(member_card_masks(self.keys, self.members))
            if self.members
            else None,
        )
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
        member_shape = (len(self.members),) if self.members else ()
        card_shape = (*member_shape, self.num_cards)
        self.register_buffer(
            "seen_copies", torch.zeros(card_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "seen_decks_with_card", torch.zeros(card_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "seen_total_copies", torch.zeros(member_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "seen_total_decks", torch.zeros(member_shape, dtype=torch.float32)
        )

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

        # Install after the legacy layers so the shared initial weights match.
        self.format_to_trunk = nn.Linear(card_dim, hidden_dim) if self.members else None
        if self.format_to_trunk is not None:
            nn.init.zeros_(self.format_to_trunk.weight)
            nn.init.zeros_(self.format_to_trunk.bias)

        self.archetype_head = (
            ArchetypeHead(archetypes, hidden_dim) if archetypes is not None else None
        )
        self.register_buffer(
            "deck_stats_table",
            torch.from_numpy(deck_stats(cards).table.copy())
            if archetypes is not None
            else None,
        )
        slots = (
            card_slots(cards) if archetypes and archetypes.bridge != "none" else None
        )
        for name, table in (
            ("card_slot_table", slots.slot_table if slots else None),
            ("card_color_channels", slots.color_channel_table if slots else None),
            ("card_type_mv_table", slots.type_mv_table if slots else None),
            (
                "card_pip_frac",
                slots.color_channel_table[:, :COLOR_DIM] if slots else None,
            ),
        ):
            self.register_buffer(
                name, torch.from_numpy(table.copy()) if table is not None else None
            )
        self.register_buffer("semantic_cache", None, persistent=False)
        self._cached_identity: str | None = None
        self._cache_versions: tuple[tuple[int, int, torch.dtype], ...] = ()
        self.register_load_state_dict_post_hook(self.clear_loaded_caches)

    def clear_loaded_caches(self, _module: nn.Module, _keys: object) -> None:
        self.semantic_cache = None
        self._cached_identity = None

    def refresh_caches(self) -> bool:
        """Invalidate cached inference state after weight or frequency updates."""
        tensors = (
            *self.parameters(),
            self.seen_copies,
            self.seen_decks_with_card,
            self.seen_total_copies,
            self.seen_total_decks,
        )
        if (
            self.archetype_head is not None
            and self.archetype_head.macro_mean is not None
        ):
            tensors += (self.archetype_head.macro_mean, self.archetype_head.macro_scale)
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

    def member_index(self, member: int | None) -> int:
        if member is None:
            if len(self.members) > 1:
                raise ValueError("member is required for a multi-member hypothesizer")
            return 0
        if (
            isinstance(member, bool)
            or not isinstance(member, Integral)
            or not 0 <= member < max(1, len(self.members))
        ):
            raise ValueError(
                "member must be an integer on the hypothesizer's member axis"
            )
        return int(member)

    @torch.no_grad()
    def record_decks(
        self, decks: np.ndarray, *, decay: float = 1.0, member: int | None = None
    ) -> None:
        """Update online empirical `CardFrequency` statistics from realized decks `[N, C]`."""
        idx = self.member_index(member)
        if len(decks) == 0:
            return
        if not 0.0 < decay <= 1.0:
            raise ValueError("frequency decay must be in (0, 1]")
        device = self.seen_copies.device
        recorded = decks.sum(axis=0)
        if self.member_mask is not None and np.any(
            recorded[~arrays.to_numpy(self.member_mask[idx])]
        ):
            raise ValueError("recorded deck contains cards outside its member")
        copies = torch.as_tensor(recorded, device=device, dtype=torch.float32)
        presence = torch.as_tensor(
            (decks > 0).sum(axis=0), device=device, dtype=torch.float32
        )
        buffers = (
            self.seen_copies,
            self.seen_decks_with_card,
            self.seen_total_copies,
            self.seen_total_decks,
        )
        counts, decks_with_card, total_copies, total_decks = (
            tuple(buf[idx] for buf in buffers) if self.members else buffers
        )
        if decay < 1.0:
            factor = decay ** len(decks)
            for buf in (counts, decks_with_card, total_copies, total_decks):
                buf.mul_(factor)
        counts.add_(copies)
        decks_with_card.add_(presence)
        total_copies.add_(float(copies.sum().item()))
        total_decks.add_(float(len(decks)))
        self._cached_identity = None

    def empirical_distribution(self) -> Tensor:
        """Smoothed empirical card distribution over training decks seen so far."""
        eps = 1e-3
        num = self.seen_copies + eps
        if self.member_mask is not None:
            num = num.masked_fill(~self.member_mask, 0.0)
            return num / num.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return num / num.sum().clamp_min(1e-6)

    @property
    def identity(self) -> str:
        cacheable = self.refresh_caches()
        if self._cached_identity is not None:
            return self._cached_identity
        header = {
            "format": self.format_identity,
            "dtype": str(self.card_encoder.token_embedding.weight.dtype),
        }
        if self.members:
            header["members"] = json.dumps(
                [member.model_dump(mode="json") for member in self.members],
                separators=(",", ":"),
            )
        if self.archetypes is not None:
            header["archetypes"] = self.archetypes.model_dump_json()
        data = encode_safetensors(
            {
                **hypothesizer_parameters(self),
                "program_tokens": self.programs.tokens,
                "program_lengths": np.asarray(
                    self.programs.schedule.lengths, dtype=np.int64
                ),
            },
            header,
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
    ) -> CardTables:
        """Build shared semantic features once and condition the priors by member."""
        sem = self.semantic_embeddings()
        device = sem.device
        dtype = sem.dtype
        freq_logits = self.sem_freq_head(sem).squeeze(-1)
        mask = self.member_mask
        if mask is not None:
            freq_logits = freq_logits.masked_fill(~mask, -torch.inf)
        sem_freq_logp = F.log_softmax(freq_logits, dim=-1)
        sem_freq_p = sem_freq_logp.exp()

        if drop_mask is None and self.training and self.card_dropout > 0.0:
            drop_mask = torch.rand(self.num_cards, device=device) < self.card_dropout
        keep = (
            (~drop_mask).to(dtype)
            if drop_mask is not None
            else torch.ones(self.num_cards, device=device, dtype=dtype)
        )

        total = self.seen_total_copies.to(dtype)
        if mask is None:
            eff_total = total * keep.mean().clamp_min(1e-6)
        else:
            has_counts = total > 0
            if self.training and self.member_dropout > 0.0:
                drop_member = torch.rand(len(self.members), device=device)
                has_counts = has_counts & (drop_member >= self.member_dropout)
            # Every ID residual (even shared basics) and empirical copy count
            # is off for a dropped or unseen member, not just its novel cards.
            keep = keep * mask * has_counts[:, None]
            keep_frac = keep.sum(dim=-1) / mask.sum(dim=-1)
            eff_total = (total * keep_frac)[:, None]
        eff_copies = self.seen_copies.to(dtype) * keep
        alpha = self.freq_prior_alpha
        prior_p = (eff_copies + alpha * sem_freq_p) / (eff_total + alpha).clamp_min(
            1e-6
        )
        beta = prior_p.clamp_min(1e-8).log()

        sem_in = self.sem_to_in(sem)
        card_in = sem_in + keep[..., None] * self.id_in
        card_out = self.sem_to_out(sem) + keep[..., None] * self.id_out
        bias = beta + keep * self.id_bias
        copy_table = self.copy_sem(sem) + keep[..., None] * self.copy_id
        format_vec = None
        if mask is not None:
            # Set descriptions are semantic even when the set has been seen.
            format_vec = (mask.to(dtype) @ sem_in) / mask.sum(dim=-1, keepdim=True)
            bias = torch.where(has_counts[:, None], bias, sem_freq_logp)
        return CardTables(
            card_in, card_out, bias, copy_table, sem_freq_logp, format_vec
        )

    def encode_gameplay(
        self,
        gameplay: Sequence[DeckGameplayContext | None] | None,
        batch_size: int,
        tables: CardTables,
        *,
        member: int | None = None,
    ) -> Tensor:
        idx = self.member_index(member)
        return self.gameplay_encoder(
            gameplay,
            batch_size,
            tables.card_in[idx] if self.members else tables.card_in,
            context_dropout=self.context_dropout if self.training else 0.0,
        )

    def forward_trunk(
        self,
        revealed: Tensor,
        sampled: Tensor,
        remaining: Tensor,
        *,
        gameplay_vec: Tensor | None,
        tables: CardTables,
        member: int,
    ) -> Tensor:
        card_in = tables.card_in[member] if self.members else tables.card_in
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
                    device=revealed.device, dtype=revealed.dtype
                )
                .unsqueeze(0)
                .expand(len(revealed), -1)
            )
        h = h + self.context_to_trunk(gameplay_vec)
        if self.format_to_trunk is not None:
            assert tables.format_vec is not None
            h = h + self.format_to_trunk(tables.format_vec[member])
        return self.block1(h)

    def forward_prediction(
        self,
        revealed: Tensor,
        sampled: Tensor,
        remaining: Tensor,
        capacities: Tensor,
        *,
        gameplay_vec: Tensor | None = None,
        tables: CardTables | None = None,
        member: int | None = None,
        disable_archetype_feedback: bool = False,
    ) -> tuple[Tensor, ArchetypeReadout | None]:
        device = revealed.device
        idx = self.member_index(member)
        if tables is None:
            tables = self.card_tables()
        card_out, bias, copy_table = (
            (tables.card_out[idx], tables.bias[idx], tables.copy_table[idx])
            if self.members
            else (tables.card_out, tables.bias, tables.copy_table)
        )
        h = self.forward_trunk(
            revealed,
            sampled,
            remaining,
            gameplay_vec=gameplay_vec,
            tables=tables,
            member=idx,
        )
        readout = None
        if self.archetype_head is not None and not disable_archetype_feedback:
            h, readout = self.archetype_head(h)
        h = self.out_norm(self.block2(h))

        query = self.out_proj(h)
        logits = query @ card_out.T + bias[None, :]

        buckets = (revealed + sampled).long().clamp(0, 3)
        card_copy_mod = copy_table.T[
            buckets, torch.arange(self.num_cards, device=device)[None, :]
        ]
        ctx_copy_mod = self.copy_context(h).gather(1, buckets)
        logits = logits + card_copy_mod + ctx_copy_mod

        legal = capacities > 0
        # Keep a dummy index finite if a row has no remaining legal slots.
        columns = torch.arange(self.num_cards, device=device)
        dummy = columns == 0
        if self.member_mask is not None:
            mask = self.member_mask[idx]
            legal = legal & mask
            dummy = columns == torch.where(mask, columns, self.num_cards).amin()
        head = self.archetype_head
        if readout is not None and head.bridge_scale is not None:
            scale = F.softplus(head.bridge_scale)
            bridge_mask = legal & ~self.is_basic.bool()
            if readout.log_slot_probs is None:
                bridge_mask = bridge_mask & (self.card_pip_frac.sum(dim=-1) > 0)
                bonus = scale * (
                    F.log_softmax(readout.pip_logits, dim=-1) @ self.card_pip_frac.T
                )
            elif head.slot_macro_scale is None:
                bonus = scale * (readout.log_slot_probs @ self.card_slot_table.T)
            else:
                bonus = scale * (readout.log_slot_color @ self.card_color_channels.T)
                bonus = bonus + F.softplus(head.slot_macro_scale) * (
                    readout.log_slot_type_mv @ self.card_type_mv_table.T
                )
            # Redistribute odds within the bridge without changing its total mass.
            # Use one finite dummy on empty rows so logsumexp has finite gradients.
            partition_mask = bridge_mask | (
                ~bridge_mask.any(dim=-1, keepdim=True) & dummy
            )
            base_mass = logits.masked_fill(~partition_mask, -torch.inf)
            shift = (base_mass + bonus).logsumexp(
                -1, keepdim=True
            ) - base_mass.logsumexp(-1, keepdim=True)
            logits = logits + (bonus - shift).masked_fill(~bridge_mask, 0)
        safe_legal = legal | (~legal.any(dim=-1, keepdim=True) & dummy)
        return logits.masked_fill(~safe_legal, -torch.inf), readout

    @contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was_training = self.training
        self.eval()
        try:
            yield
        finally:
            if was_training:
                self.train()

    @torch.inference_mode()
    def next_card(
        self,
        known: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        member: int | None = None,
    ) -> np.ndarray:
        """Next-card probabilities `[batch, cards]` for Foretold / hidden-slot sightings."""
        idx = self.member_index(member)
        with self._eval_mode():
            device = arrays.device_of(self)
            tables = self.card_tables()
            rev_t = arrays.from_numpy(known.astype(np.float32), device)
            samp_t = torch.zeros_like(rev_t)
            cap_t = arrays.from_numpy(capacities.astype(np.float32), device)
            rem_t = torch.ones(len(known), device=device, dtype=torch.float32)
            ctx_vec = self.encode_gameplay(gameplay, len(known), tables, member=idx)
            logits, _ = self.forward_prediction(
                rev_t,
                samp_t,
                rem_t,
                cap_t,
                gameplay_vec=ctx_vec,
                tables=tables,
                member=idx,
            )
            probs = F.softmax(logits, dim=-1)
            if self.member_mask is not None:
                # Do not expose the padding index as a legal virtual sighting.
                probs = probs.masked_fill(~((cap_t > 0) & self.member_mask[idx]), 0.0)
            return arrays.to_numpy(probs)

    @torch.inference_mode()
    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        seed: int,
        member: int | None = None,
    ) -> np.ndarray:
        """Sample residual main-deck counts `[batch, cards]` sequentially."""
        idx = self.member_index(member)
        with self._eval_mode():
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
            if self.member_mask is not None:
                legal_capacity = cap_t.clamp_min(0) @ self.member_mask[idx].to(
                    cap_t.dtype
                )
                if (legal_capacity < rem_t).any():
                    raise ValueError("member capacities cannot fill the requested deck")
            ctx_vec = self.encode_gameplay(gameplay, batch, tables, member=idx)
            generator = torch.Generator(device="cpu").manual_seed(
                int(seed) & 0x7FFFFFFFFFFFFFFF
            )
            row_ar = torch.arange(batch, device=device)

            for _ in range(max_rem):
                active = rem_t > 0
                if not active.any():
                    break
                logits, _ = self.forward_prediction(
                    rev_t,
                    samp_t,
                    rem_t.clamp_min(1.0),
                    cap_t,
                    gameplay_vec=ctx_vec,
                    tables=tables,
                    member=idx,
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
        member: int | None = None,
        disable_archetype_feedback: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-row `(rb_ordered_nll, iwae_ordered_nll)` upper bounds.

        Both values (divided by `R`) upper-bound exact multiset ordered-draw NLL.
        """
        rb, iwae, _ = self._ordered_deck_scores(
            known,
            residual,
            capacities,
            gameplay=gameplay,
            perms=perms,
            seed=seed,
            drop_mask=drop_mask,
            member=member,
            disable_archetype_feedback=disable_archetype_feedback,
            split=False,
        )
        return rb, iwae

    @torch.inference_mode()
    def ordered_deck_scores(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        perms: int = 8,
        seed: int = 0,
        member: int | None = None,
        disable_archetype_feedback: bool = False,
    ) -> OrderedDeckScores:
        """Score both bounds and split the IWAE and first-draw losses on the same orders."""
        _, _, scores = self._ordered_deck_scores(
            known,
            residual,
            capacities,
            gameplay=None,
            perms=perms,
            seed=seed,
            drop_mask=None,
            member=member,
            disable_archetype_feedback=disable_archetype_feedback,
            split=True,
        )
        assert scores is not None
        return scores

    def _ordered_deck_scores(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None,
        perms: int,
        seed: int,
        drop_mask: Tensor | None,
        member: int | None,
        disable_archetype_feedback: bool,
        split: bool,
    ) -> tuple[np.ndarray, np.ndarray, OrderedDeckScores | None]:
        idx = self.member_index(member)
        if perms < 1:
            raise ValueError("perms must be positive")
        with self._eval_mode():
            device = arrays.device_of(self)
            tables = self.card_tables(drop_mask=drop_mask)
            rng = np.random.default_rng(seed)
            n = len(known)
            rb_out = np.zeros(n, dtype=np.float64)
            iwae_out = np.zeros(n, dtype=np.float64)
            parts = np.zeros((5, n), dtype=np.float64) if split else None
            basic = self.is_basic.bool() if split else None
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
                ctx_b = self.encode_gameplay(b_ctx, b, tables, member=idx)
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
                if basic is not None:
                    basic_loss = torch.zeros_like(perm_logp)
                    nonbasic_loss = torch.zeros_like(perm_logp)

                for t in range(max_r):
                    rem_t = unseen_t.sum(dim=-1)
                    # The longest suffix is active for all max_r draws.
                    active = seq_t[:, t] >= 0
                    logits, _ = self.forward_prediction(
                        rev_t,
                        samp_t,
                        rem_t.clamp_min(1.0),
                        cap_t,
                        gameplay_vec=ctx_bp,
                        tables=tables,
                        member=idx,
                        disable_archetype_feedback=disable_archetype_feedback,
                    )
                    log_probs = F.log_softmax(logits, dim=-1)
                    safe_lp = torch.where(unseen_t > 0, log_probs, 0.0)
                    target = unseen_t / rem_t.clamp_min(1.0)[:, None]
                    step_rb = -(target * safe_lp).sum(dim=-1)
                    rb_loss = rb_loss + torch.where(active, step_rb, 0.0)

                    next_c = seq_t[:, t].clamp_min(0)
                    step_lp = log_probs[row_ar, next_c]
                    perm_logp = perm_logp + torch.where(active, step_lp, 0.0)
                    if basic is not None and parts is not None:
                        next_basic = basic[next_c]
                        basic_loss -= torch.where(active & next_basic, step_lp, 0.0)
                        nonbasic_loss -= torch.where(active & ~next_basic, step_lp, 0.0)
                        if t == 0:
                            # All orders start at the same reveal with the real R
                            # slots left. Average over physical next copies exactly.
                            ce = -(target[::perms] * safe_lp[::perms])
                            parts[3, start:stop] = ce[:, basic].sum(dim=1).cpu().numpy()
                            parts[4, start:stop] = (
                                ce[:, ~basic].sum(dim=1).cpu().numpy()
                            )

                    # Fixed-size scatters avoid a device sync on boolean indexing.
                    column = next_c[:, None]
                    inc = active[:, None].to(samp_t.dtype)
                    samp_t.scatter_add_(1, column, inc)
                    unseen_t.scatter_add_(1, column, -inc)
                    cap_t.scatter_add_(1, column, -inc)

                # Accumulate logsumexp in float64 on CPU for MPS compatibility.
                rb_out[start:stop] = (
                    rb_loss.cpu().double().view(b, perms).mean(dim=1).numpy()
                )
                lp_b = perm_logp.cpu().double().view(b, perms)
                iwae_out[start:stop] = -(
                    torch.logsumexp(lp_b, dim=1) - math.log(perms)
                ).numpy()
                if basic is not None and parts is not None:
                    # IWAE = E_q[-log p(order)] + KL(q || uniform), with q
                    # proportional to the likelihood of each sampled order.
                    weights = lp_b.softmax(dim=1)
                    for i, loss in enumerate((basic_loss, nonbasic_loss)):
                        order_nll = loss.cpu().double().view(b, perms)
                        parts[i, start:stop] = (
                            (weights * order_nll.masked_fill(weights == 0, 0.0))
                            .sum(dim=1)
                            .numpy()
                        )
                    parts[2, start:stop] = (
                        math.log(perms)
                        + torch.special.xlogy(weights, weights).sum(dim=1)
                    ).numpy()

            if self.member_mask is not None:
                mask = arrays.to_numpy(self.member_mask[idx])
                invalid = ((residual > 0) & ((residual > capacities) | ~mask)).any(
                    axis=1
                )
                rb_out[invalid] = iwae_out[invalid] = np.inf
                if parts is not None:
                    parts[:, invalid] = np.nan
            scores = (
                OrderedDeckScores(
                    rb_out,
                    iwae_out,
                    DrawLossSplit(*parts[:2]),
                    parts[2],
                    DrawLossSplit(*parts[3:]),
                )
                if parts is not None
                else None
            )
            return rb_out, iwae_out, scores


@torch.inference_mode()
def infer_archetype(
    model: OpponentDeckHypothesizer,
    known: np.ndarray,
    remaining: np.ndarray,
    *,
    member: int | None = None,
) -> ArchetypeLabels:
    """Predict complete-deck profiles from reveals only, without filling a deck."""
    idx = model.member_index(member)
    head = model.archetype_head
    if head is None:
        raise ValueError("deck hypothesizer has no archetype readout")
    with model._eval_mode():
        device = arrays.device_of(model)
        rev_t = arrays.from_numpy(known.astype(np.float32), device)
        rem_t = arrays.from_numpy(remaining.astype(np.float32), device)
        h = model.forward_trunk(
            rev_t,
            torch.zeros_like(rev_t),
            rem_t,
            gameplay_vec=None,
            tables=model.card_tables(),
            member=idx,
        )
        _, readout = head(h, feedback=False)
        macro = (
            arrays.to_numpy(readout.macro * head.macro_scale + head.macro_mean)
            if readout.macro is not None
            else None
        )
        return ArchetypeLabels(
            arrays.to_numpy(F.softmax(readout.pip_logits, dim=-1)),
            arrays.to_numpy(readout.prototypes)
            if readout.prototypes is not None
            else None,
            macro,
            has_color_code=head.color_proj is not None,
        )


# ---------------------------------------------------------------------------
# Checkpoint serialization with definition-key and token rebinding


_DERIVED_BUFFERS = frozenset(
    {
        "semantic_cache",
        "is_basic",
        "member_mask",
        "deck_stats_table",
        "card_slot_table",
        "card_color_channels",
        "card_type_mv_table",
        "card_pip_frac",
        "card_encoder.tokens",
        "card_encoder.lengths",
        "card_encoder.definition_rows",
    }
)


def hypothesizer_parameters(model: OpponentDeckHypothesizer) -> dict[str, np.ndarray]:
    saved: dict[str, np.ndarray] = {}
    for name, value in model.state_dict().items():
        if name in _DERIVED_BUFFERS:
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
        seen_decks=int(round(float(model.seen_total_decks.sum().item()))),
        seed=seed,
        fit_metrics={} if fit_metrics is None else dict(fit_metrics),
        definition_keys=tuple(writer_catalog()["definition_keys"]),
        members=model.members,
        archetypes=model.archetypes,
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
    device: str = "cpu",
    catalog: CatalogTables | None = None,
) -> OpponentDeckHypothesizer:
    loaded_arrays, header = read_safetensors(path)
    metadata = parse_deck_hypothesizer_metadata(header)
    bound_catalog = bind_hypothesis_catalog(
        loaded_arrays, metadata.definition_keys, catalog or hypothesis_catalog()
    )

    model = OpponentDeckHypothesizer(
        fmt,
        members=metadata.members,
        archetypes=metadata.archetypes,
        sem_dim=metadata.sem_dim,
        card_dim=metadata.card_dim,
        hidden_dim=metadata.hidden_dim,
        context_dim=metadata.context_dim,
        catalog=bound_catalog,
    )

    state = model.state_dict()
    rebound: dict[str, Tensor] = {}
    for name, current in state.items():
        if name in _DERIVED_BUFFERS:
            rebound[name] = current
            continue
        if name not in loaded_arrays:
            raise ValueError(
                f"missing parameter {name!r} in deck hypothesizer checkpoint"
            )
        arr = loaded_arrays[name]
        if name in KEYED_TENSORS:
            axis = int(
                bool(model.members) and name in ("seen_copies", "seen_decks_with_card")
            )
            arr = rebind_keyed_array(arr, metadata.keys, model.keys, axis=axis)
        rebound[name] = torch.as_tensor(arr, dtype=current.dtype)

    model.load_state_dict(rebound, strict=True)
    model.to(device)
    model.eval()
    return model
