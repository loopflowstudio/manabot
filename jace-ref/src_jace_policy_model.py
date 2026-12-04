"""Slim Jace-native v11 gameplay policy (`PolicyNet`) and `PolicyScope`.

Implements Jace's full v11 one-token gameplay architecture directly on
`managym.ObservationBatch` and `jace.cards.packed_gru` with zero `manabot`
imports. Parameter names match Jace's existing `.safetensors` checkpoints
(`Flagship-u2000`, `Stage2B-u2230`) so trained weights load directly with
floating-point parity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self, override

import torch
from torch import Tensor, nn

from jace.policy.catalog import CatalogPrograms, LookupTables, PackedSchedule, build_fresh_buffers
from jace.policy.encoders import (
    ContinuationEncoder,
    FactEncoder,
    KnowledgeEncoder,
    LiveTokenAttention,
    NameCandidateEncoder,
    ProjectionMLP,
    SharedEffectEncoder,
    layer_init,
)
from jace.policy.prepare import PreparedBatch, encode_observations, move_to_device, prepare_batch
from jace.policy.spec import FACT_KINDS, LayoutSpec, ObservationSpec, PolicySpec, Readings, fresh_readings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

    import managym
    import numpy as np

__all__ = (
    "ObjectAttentionBlock",
    "PolicyNet",
    "PolicyScope",
)

_ILLEGAL_LOGIT = -1e8


class _MeanPool(nn.Module):
    def __init__(self, dim: int = 1) -> None:
        super().__init__()
        self.dim = dim

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x.mean(dim=self.dim)


class ObjectAttentionBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        ownership: bool = True,
        feedforward_dim: int,
        pre_norm: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.perspective: nn.Parameter | None = (
            nn.Parameter(torch.randn(embed_dim) / embed_dim**0.5) if ownership else None
        )
        self.mha = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(embed_dim, feedforward_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(feedforward_dim, embed_dim)),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def _after_attention(self, residual: Tensor) -> Tensor:
        if self.pre_norm:
            return residual + self.mlp(self.norm2(residual))
        x = self.norm1(residual)
        return self.norm2(x + self.mlp(x))

    @override
    def forward(self, objects: Tensor, *, is_agent: Tensor, key_padding_mask: Tensor) -> Tensor:
        owned = objects
        if self.perspective is not None:
            scale = torch.where(is_agent.unsqueeze(-1), 1.0, -1.0)
            owned = objects + scale * self.perspective
        mask = (~key_padding_mask).unsqueeze(-1).float()
        attn_in = self.norm1(owned) if self.pre_norm else owned
        attended, _ = self.mha(attn_in, attn_in, attn_in, key_padding_mask=key_padding_mask, need_weights=False)
        return self._after_attention(owned + attended) * mask

    def forward_live(self, packed: Tensor, *, owners: Tensor, tokens: LiveTokenAttention) -> Tensor:
        if self.perspective is not None:
            packed = packed + owners.unsqueeze(-1) * self.perspective
        attn_in = self.norm1(packed) if self.pre_norm else packed
        return self._after_attention(packed + tokens.self_attention(self.mha, attn_in))


@dataclass(frozen=True, slots=True)
class _EmbeddedState:
    objects: Tensor
    is_agent: Tensor
    validity: Tensor
    shared_context: Tensor
    frame_context: Tensor
    programs: Tensor


def _zero_linear(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _init_dims(spec: ObservationSpec, layout: LayoutSpec) -> tuple[int, int, int, int, int, int, int, int, int]:
    player_w = layout.numeric_width("agent_player")
    card_w = layout.numeric_width("agent_cards")
    if "player_turn_state" in spec.shapes:
        player_w += layout.numeric_width("player_turn_state")
        card_w += 1
    return (
        player_w,
        card_w,
        layout.numeric_width("agent_permanents"),
        layout.numeric_width("actions"),
        layout.numeric_width("relations"),
        layout.numeric_width("effects"),
        layout.fact_width(),
        layout.numeric_width("stack"),
        len(layout.link_columns),
    )


def _tensor_version(tensor: Tensor) -> int:
    return int(getattr(tensor, "_version", 0))


class PolicyNet(nn.Module):
    def __init__(
        self,
        obs_spec: ObservationSpec,
        policy_spec: PolicySpec,
        *,
        readings: Readings | None = None,
        fact_kinds: int = FACT_KINDS,
        buffers: dict[str, np.ndarray] | None = None,
        token_rows: int | None = None,
        bucketed_shapes: bool = False,
        live_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.obs_spec = obs_spec
        self.policy_spec = policy_spec
        self.readings: Readings = fresh_readings(obs_spec) if readings is None else readings
        self.layout = LayoutSpec(self.readings)
        self.fact_kinds = fact_kinds
        self.bucketed_shapes = bucketed_shapes
        self.live_tokens = live_tokens
        if buffers is None:
            raw_buffers, default_tok_rows, _ = build_fresh_buffers(obs_spec)
        else:
            raw_buffers, default_tok_rows = buffers, 0
        eff_tok_rows = default_tok_rows if token_rows is None else token_rows
        d = policy_spec.hidden_dim
        ff = policy_spec.effective_feedforward_dim
        player_w, card_w, perm_w, act_w, rel_w, eff_w, fact_w, stack_w, n_links = _init_dims(obs_spec, self.layout)

        sc_prefix = "semantic_cards."
        sc_bufs = {
            k.removeprefix(sc_prefix): torch.from_numpy(v) for k, v in raw_buffers.items() if k.startswith(sc_prefix)
        }
        self.semantic_cards = KnowledgeEncoder(
            sc_bufs, embedding_rows=eff_tok_rows, hidden_dim=d, stream_norm=policy_spec.stream_norm
        )
        self.player_embedding = ProjectionMLP(player_w, d)
        self.card_embedding = ProjectionMLP(card_w, d)
        self.perm_embedding = ProjectionMLP(perm_w, d)
        self.action_embedding = ProjectionMLP(act_w, d)
        self.attention = ObjectAttentionBlock(
            d, policy_spec.num_attention_heads, ownership=True, feedforward_dim=ff, pre_norm=policy_spec.stream_norm
        )
        self.action_layer = ProjectionMLP((obs_spec.max_focus_objects + 1) * d, d)
        self.policy_head = nn.Sequential(layer_init(nn.Linear(d, d)), nn.ReLU(), layer_init(nn.Linear(d, 1), gain=0.01))
        self.value_head = nn.Sequential(
            layer_init(nn.Linear(d, d)),
            nn.ReLU(),
            _MeanPool(dim=1),
            layer_init(nn.Linear(d, d)),
            nn.ReLU(),
            layer_init(nn.Linear(d, 3)),
        )
        self._is_agent_template: Tensor
        self.register_buffer("_is_agent_template", torch.from_numpy(raw_buffers["_is_agent_template"]))
        self.extra_attention: nn.ModuleList = nn.ModuleList(
            ObjectAttentionBlock(
                d,
                policy_spec.num_attention_heads,
                ownership=False,
                feedforward_dim=ff,
                pre_norm=policy_spec.stream_norm,
            )
            for _ in range(policy_spec.attention_layers - 1)
        )
        self.policy_film: nn.Linear | None = _zero_linear(d, d) if policy_spec.policy_film else None
        self.continuation = ContinuationEncoder(d, relation_features=rel_w)
        self.link_from_target = nn.ModuleList(_zero_linear(d, d) for _ in range(n_links))
        self.link_to_target = nn.ModuleList(_zero_linear(d, d) for _ in range(n_links))
        self.facts = FactEncoder(d, numeric=fact_w, fact_kinds=fact_kinds)
        self.shared_effects = SharedEffectEncoder(d, numeric=eff_w)
        self.name_candidates = NameCandidateEncoder(
            torch.from_numpy(raw_buffers["name_candidates.definitions"]),
            program_rows=torch.from_numpy(raw_buffers["name_candidates.program_rows"]),
            hidden_dim=d,
            onto_definitions=policy_spec.definition_names,
        )
        self.stack_embedding = ProjectionMLP(stack_w, d)
        self.stack_source = _zero_linear(d, d)
        self.stream_norms: nn.ModuleDict | None = None
        self.final_norm: nn.LayerNorm | None = None
        if policy_spec.stream_norm:
            self.final_norm = nn.LayerNorm(d)
            self.stream_norms = nn.ModuleDict(
                {name: nn.LayerNorm(d) for name in ("player", "card", "permanent", "definition", "context", "stack")}
            )
        self.focus_film: nn.Linear | None = (
            layer_init(nn.Linear(obs_spec.max_focus_objects * d, d, bias=False)) if policy_spec.focus_film else None
        )
        self._lookup_cache: tuple[tuple[tuple[str, int, int], ...], LookupTables] | None = None
        self._program_cache: Tensor | None = None
        self._cache_versions: tuple[tuple[int, int], ...] = ()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def has_program_cache(self) -> bool:
        return bool(self._cache_versions)

    def parameter_versions(self) -> tuple[tuple[int, int], ...]:
        return tuple((id(v), _tensor_version(v)) for v in (*self.parameters(), *self.buffers()))

    def lookup_tables(self) -> LookupTables:
        key = tuple((name, id(buf), _tensor_version(buf)) for name, buf in self.named_buffers())
        if self._lookup_cache is not None and self._lookup_cache[0] == key:
            return self._lookup_cache[1]
        bufs = {name: buf.detach().cpu().numpy() for name, buf in self.named_buffers()}
        tables = LookupTables.from_buffers(bufs, self.layout, fact_kinds=self.fact_kinds)
        self._lookup_cache = (key, tables)
        return tables

    def prepare(
        self, batch: managym.ObservationBatch, *, inference: bool = False, include_programs: bool = True
    ) -> PreparedBatch[np.ndarray]:
        return prepare_batch(
            batch,
            self.lookup_tables(),
            spec=self.obs_spec,
            bucketed_shapes=self.bucketed_shapes,
            live_tokens=self.live_tokens,
            inference=inference,
            device_type=self.device.type,
            include_programs=include_programs,
        )

    @torch.no_grad()
    def cache_programs(self) -> None:
        full = self.lookup_tables().full_programs
        device = self.device
        moved = CatalogPrograms[Tensor](
            rows=torch.from_numpy(full.rows).to(device),
            tokens=torch.from_numpy(full.tokens).to(device),
            schedule=PackedSchedule[Tensor](
                gather=torch.from_numpy(full.schedule.gather).to(device),
                sizes=full.schedule.sizes,
                unpack=torch.from_numpy(full.schedule.unpack).to(device),
                restore=torch.from_numpy(full.schedule.restore).to(device),
            ),
        )
        self._program_cache = self.semantic_cards.encode_definitions(moved)
        self._cache_versions = self.parameter_versions()

    def clear_cache(self) -> None:
        self._program_cache = None
        self._cache_versions = ()

    def _stream(self, name: str, x: Tensor) -> Tensor:
        return x if self.stream_norms is None else self.stream_norms[name](x)

    def _norm_definitions(self, table: Tensor) -> Tensor:
        if self.stream_norms is None:
            return table
        return torch.cat((table.new_zeros((1, table.shape[1])), self.stream_norms["definition"](table[1:])), dim=0)

    def _join_links(self, obs: PreparedBatch[Tensor], objects: Tensor) -> Tensor:
        start = 2 + 2 * obs.agent_cards.shape[1]
        count = 2 * obs.permanents.shape[2]
        delta = torch.zeros_like(objects)
        batch_offs = torch.arange(objects.shape[0], device=objects.device)[:, None] * objects.shape[1]
        for targets, mask, from_t, to_t in zip(
            obs.link_targets, obs.link_masks, self.link_from_target, self.link_to_target, strict=True
        ):
            perms = objects[:, start : start + count]
            linked = mask.bool().unsqueeze(-1)
            local = targets.view(objects.shape[0], count) - batch_offs
            delta = delta.scatter_add(
                1, local.unsqueeze(-1).expand_as(perms), to_t(perms).masked_fill(~linked, 0).to(dtype=delta.dtype)
            )
            src = objects.flatten(0, 1)[targets].view_as(perms)
            delta[:, start : start + count] += from_t(src).masked_fill(~linked, 0)
        return objects + delta

    def _join_stack_sources(self, obs: PreparedBatch[Tensor], objects: Tensor) -> Tensor:
        start = 2 + 2 * obs.agent_cards.shape[1] + 2 * obs.permanents.shape[2]
        count = obs.stack.shape[1]
        sources = objects.flatten(0, 1)[obs.stack_targets].reshape(objects.shape[0], count, objects.shape[2])
        delta = self.stack_source(sources).masked_fill((obs.stack_mask == 0).unsqueeze(-1), 0)
        head = objects[:, :start]
        mid = objects[:, start : start + count] + delta.to(dtype=objects.dtype)
        tail = objects[:, start + count :]
        return torch.cat((head, mid, tail), dim=1)

    def _embed_objects(self, obs: PreparedBatch[Tensor], programs: Tensor | None) -> _EmbeddedState:
        if programs is None:
            if obs.programs is None:
                msg = "prepared batch lacks programs and no catalog cache is active"
                raise RuntimeError(msg)
            programs = self.semantic_cards.encode_definitions(obs.programs)
        definitions = self._norm_definitions(self.name_candidates.public_definitions(programs))
        cards, known = self.semantic_cards(obs, definitions)
        enc_ap = self._stream("player", self.player_embedding(obs.agent_player)) + known[:, 0, None]
        enc_op = self._stream("player", self.player_embedding(obs.opponent_player)) + known[:, 1, None]
        enc_ac = self._stream("card", self.card_embedding(obs.agent_cards)) + cards[:, 0]
        enc_oc = self._stream("card", self.card_embedding(obs.opponent_cards)) + cards[:, 1]
        perm_defs = self.semantic_cards.lookup(definitions, obs.permanent_rows)
        enc_aperm = self._stream("permanent", self.perm_embedding(obs.permanents[:, 0].contiguous())) + perm_defs[:, 0]
        enc_operm = self._stream("permanent", self.perm_embedding(obs.permanents[:, 1].contiguous())) + perm_defs[:, 1]
        enc_stack = self._stream("stack", self.stack_embedding(obs.stack)) + self.semantic_cards.lookup(
            definitions, obs.stack_rows
        )
        objects = torch.cat((enc_ap, enc_op, enc_ac, enc_oc, enc_aperm, enc_operm, enc_stack), dim=1)
        objects = self._join_stack_sources(obs, self._join_links(obs, objects))
        tok_emb = self.semantic_cards.token_embedding
        objects = self.facts(obs.facts, objects, token_embedding=tok_emb, definitions=definitions)
        objects = self.shared_effects(obs.effects, objects, token_embedding=tok_emb, definitions=definitions)
        rel_defs = self.semantic_cards.lookup(definitions, obs.relation_rows)
        enc_rel = self.continuation.encode_rows(obs, objects, definitions=rel_defs)
        rel_cnt = obs.relation_valid.sum(dim=1, keepdim=True)
        shared_ctx = enc_rel.sum(dim=1) / rel_cnt.clamp_min(1)
        frame_ctx = self.continuation.frame_context(obs, enc_rel)
        if self.stream_norms is not None:
            present = (rel_cnt.squeeze(-1) > 0).unsqueeze(-1).to(dtype=shared_ctx.dtype)
            shared_ctx = self._stream("context", shared_ctx) * present
        objects = objects + shared_ctx.unsqueeze(1) * obs.validity.unsqueeze(-1)
        return _EmbeddedState(objects, obs.is_agent, obs.validity, shared_ctx, frame_ctx, programs)

    def _attend_live(self, obs: PreparedBatch[Tensor], state: _EmbeddedState) -> Tensor:
        if obs.live_index is None or obs.live_offsets is None:
            msg = "live_tokens requires live_index and live_offsets"
            raise ValueError(msg)
        tokens = LiveTokenAttention(obs.live_index, obs.live_offsets, obs.batch, state.objects.shape[1])
        packed = tokens.gather(state.objects)
        owners = tokens.gather(torch.where(state.is_agent, 1.0, -1.0).to(dtype=state.objects.dtype))
        packed = self.attention.forward_live(packed, owners=owners, tokens=tokens)
        for layer in self.extra_attention:
            if isinstance(layer, ObjectAttentionBlock):
                packed = layer.forward_live(packed, owners=owners, tokens=tokens)
        if self.final_norm is not None:
            packed = self.final_norm(packed)
        return tokens.scatter(packed)

    def _attend_objects(self, obs: PreparedBatch[Tensor], state: _EmbeddedState) -> Tensor:
        if self.live_tokens and obs.live_index is not None and obs.live_offsets is not None:
            return self._attend_live(obs, state)
        orig_slots = state.objects.shape[1]
        objs, is_agent, validity = state.objects, state.is_agent, state.validity
        cols_idx = obs.attention_columns
        if cols_idx is not None:
            objs = objs.index_select(1, cols_idx)
            is_agent = is_agent.index_select(1, cols_idx)
            validity = validity.index_select(1, cols_idx)
        pad_mask = validity == 0
        objs = self.attention(objs, is_agent=is_agent, key_padding_mask=pad_mask)
        for layer in self.extra_attention:
            objs = layer(objs, is_agent=is_agent, key_padding_mask=pad_mask)
        if self.final_norm is not None:
            objs = self.final_norm(objs) * (~pad_mask).unsqueeze(-1).to(dtype=objs.dtype)
        if cols_idx is not None:
            objs = objs.new_zeros((objs.shape[0], orig_slots, objs.shape[2])).index_copy(1, cols_idx, objs)
        return objs

    def _score_actions(self, obs: PreparedBatch[Tensor], encoded: Tensor, *, state: _EmbeddedState) -> Tensor:
        actions = self.action_embedding(obs.action_features)
        linked = state.frame_context.flatten(0, 1)[obs.action_frames]
        actions = actions + linked.masked_fill((obs.action_frame_mask == 0).unsqueeze(-1), 0)
        actions = actions + self.name_candidates(obs) + state.programs[obs.candidate_rows]
        actions = actions + state.shared_context[obs.legal_batches]
        focused = (encoded.flatten(0, 1)[obs.focus] * obs.focus_mask.unsqueeze(-1)).flatten(1)
        if self.focus_film is not None:
            actions = actions * (1.0 + self.focus_film(focused))
        informed = self.action_layer(torch.cat((actions, focused), dim=-1))
        if self.policy_film is not None:
            valid = state.validity.unsqueeze(-1)
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
            informed = informed * (1.0 + self.policy_film(pooled)[obs.legal_batches])
        scores = self.policy_head(informed).squeeze(-1).float()
        logits = scores.new_full(obs.legal.shape, _ILLEGAL_LOGIT)
        return logits.index_put((obs.legal_batches, obs.legal_slots), scores)

    def _value_logits(self, encoded: Tensor, validity: Tensor) -> Tensor:
        projected = self.value_head[1](self.value_head[0](encoded))
        projected = projected.masked_fill((validity == 0).unsqueeze(-1), 0)
        pooled = projected.sum(dim=1) / validity.sum(dim=1, keepdim=True)
        return self.value_head[5](self.value_head[4](self.value_head[3](pooled)))

    def forward_distribution(self, obs: PreparedBatch[Tensor]) -> tuple[Tensor, Tensor]:
        if obs.guard is not None:
            obs.guard(self)
        programs = None
        if not torch.is_grad_enabled() and self._program_cache is not None:
            if self._cache_versions != self.parameter_versions():
                msg = "cached inference policy changed; clear_cache before reuse"
                raise RuntimeError(msg)
            programs = self._program_cache
        state = self._embed_objects(obs, programs)
        encoded = self._attend_objects(obs, state)
        logits = self._score_actions(obs, encoded, state=state)
        wdl_logits = self._value_logits(encoded, state.validity)
        return logits, wdl_logits

    @override
    def forward(self, obs: PreparedBatch[Tensor]) -> tuple[Tensor, Tensor]:
        logits, wdl_logits = self.forward_distribution(obs)
        probs = wdl_logits.softmax(dim=-1)
        return logits, probs[:, 2] - probs[:, 0]


class PolicyScope:
    def __init__(self, net: PolicyNet, *, cache_catalog: bool = True) -> None:
        self.net = net
        self.cache_catalog = cache_catalog
        self.device = net.device
        self._closed = False
        self._versions = net.parameter_versions()
        net.clear_cache()

    def _check(self, net: object) -> None:
        if self._closed or net is not self.net or self._versions != self.net.parameter_versions():
            msg = "inference scope is closed or policy weights changed"
            raise RuntimeError(msg)
        if torch.is_grad_enabled():
            msg = "prepared inference observations cannot enter autograd"
            raise RuntimeError(msg)
        if self.cache_catalog and not self.net.has_program_cache:
            self.net.cache_programs()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self._closed = True
        self.net.clear_cache()

    @torch.no_grad()
    def prepare(self, batch: managym.ObservationBatch) -> PreparedBatch[Tensor]:
        if self._closed:
            msg = "inference scope is closed"
            raise RuntimeError(msg)
        host = self.net.prepare(batch, inference=True, include_programs=not self.cache_catalog)
        return replace(move_to_device(host, self.device), guard=self._check)

    @torch.no_grad()
    def evaluate_observations(self, observations: Sequence[managym.Observation]) -> tuple[Tensor, Tensor]:
        encoded = encode_observations(observations, self.net.obs_spec)
        return self.net.forward_distribution(self.prepare(encoded))
