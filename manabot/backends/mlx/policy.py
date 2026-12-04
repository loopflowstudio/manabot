"""Score prepared v11 decisions with portable weights on Apple Silicon.

The module layout mirrors Torch's policy so the checkpoint can bind every
parameter. Fixed weights use the selected compute dtype and the card catalog
is encoded once. Action logits return to the host in float32.
"""

from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.backends.mlx.arrays import (
    default_precision,
    mlx_device,
    precision_dtype,
    to_numpy,
)
from manabot.backends.mlx.decision_memory import DecisionMemory
from manabot.backends.mlx.gru import PackedGRU
from manabot.backends.mlx.object_attention import attend_objects
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy import admission
from manabot.policy.checkpoint import Dimensions
from manabot.policy.prepare import EventRows, Tables, V11Prepared as Prepared, prepare
from manabot.policy.protocol import Precision
from manabot.policy.spans import PolicyObservation
import managym

# -- building blocks -----------------------------------------------------------------


class Projection(nn.Module):
    """`ProjectionLayer`: Linear, ReLU, Linear."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(inputs, outputs), nn.ReLU(), nn.Linear(outputs, outputs)
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.projection(x)


def _take(table: mx.array, rows: mx.array) -> mx.array:
    return mx.take(table, rows, axis=0)


class RecentEventEncoder(nn.Module):
    """Join both public event references to current objects and pool the history."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(8 + 2 * (2 * width + 14), width),
            nn.Tanh(),
            nn.Linear(width, width),
        )

    def __call__(
        self, rows: EventRows[np.ndarray], objects: mx.array, definitions: mx.array
    ) -> mx.array:
        def categories(indices: np.ndarray, size: int) -> mx.array:
            return (mx.array(indices)[..., None] == mx.arange(size)).astype(
                objects.dtype
            )

        features = [
            categories(rows.kinds, 6),
            mx.array(rows.amounts),
            mx.log1p(mx.array(rows.ages))[..., None],
        ]
        flat = objects.reshape(-1, objects.shape[-1])
        for index in range(2):
            context = _take(flat, mx.array(rows.focus[..., index]))
            features.extend(
                (
                    _take(definitions, mx.array(rows.definitions[..., index])),
                    context * mx.array(rows.focus_mask[..., index, None]),
                    categories(rows.owners[..., index], 3),
                    categories(rows.zones[..., index], 8),
                    categories(rows.status[..., index], 3),
                )
            )
        encoded = self.projection(
            mx.concatenate(features, axis=-1).astype(objects.dtype)
        )
        return (encoded * mx.array(rows.validity)[..., None]).sum(1) / mx.maximum(
            mx.array(rows.counts).astype(objects.dtype), 1
        )


class ObjectAttention(nn.Module):
    """`GameObjectAttention`: perspective, self-attention, two post- or pre-norm blocks."""

    def __init__(
        self,
        dims: int,
        heads: int,
        feedforward: int,
        *,
        ownership: bool,
        pre_norm: bool = False,
        qk_norm_scale: float | None = None,
        exclusive: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.qk_norm_scale = qk_norm_scale
        self.exclusive = exclusive
        if ownership:
            self.perspective = mx.zeros((dims,))
        self.mha = nn.MultiHeadAttention(dims, heads, bias=True)
        self.norm1 = nn.LayerNorm(dims, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(dims, feedforward), nn.ReLU(), nn.Linear(feedforward, dims)
        )
        self.norm2 = nn.LayerNorm(dims, eps=1e-5)

    def __call__(
        self,
        objects: mx.array,
        sign: mx.array,
        mask: mx.array,
        keep: mx.array,
        summaries: mx.array | None = None,
    ) -> mx.array:
        """Attend over padded [B,N,D] objects. The neutral token has zero sign."""
        if summaries is not None:
            delta = self.memory_projection(summaries.mean(1)) * mx.tanh(
                self.memory_gate_scale * self.memory_gate
            )
            objects = objects + delta[:, None] * (sign != 0) * keep
        owned = objects + sign * self.perspective if "perspective" in self else objects
        attention_input = self.norm1(owned) if self.pre_norm else owned
        attended = attend_objects(
            self.mha,
            attention_input,
            mask,
            qk_norm_scale=self.qk_norm_scale,
            exclusive=self.exclusive,
        )
        residual = owned + attended
        if self.pre_norm:
            return (residual + self.mlp(self.norm2(residual))) * keep
        x = self.norm1(residual)
        return self.norm2(x + self.mlp(x)) * keep


class AttentionReadout(nn.Module):
    """Pool valid final objects with one learned query for the critic."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.query = mx.random.normal((1, 1, width)) * width**-0.5
        self.mha = nn.MultiHeadAttention(width, heads, bias=True)

    def __call__(self, objects: mx.array, validity: mx.array) -> mx.array:
        query = mx.broadcast_to(self.query, (objects.shape[0], 1, objects.shape[-1]))
        mask = (validity != 0)[:, None, None, :]
        return self.mha(query, objects, objects, mask)[:, 0]


def padding_embedding(rows: int, width: int) -> nn.Embedding:
    """Match Torch's zero padding row on fresh token and name embeddings."""
    embedding = nn.Embedding(rows, width)
    embedding.weight = embedding.weight.at[0].multiply(0)
    return embedding


def zero_projection(width: int) -> nn.Linear:
    """Start additive and FiLM residuals at zero on fresh policies."""
    layer = nn.Linear(width, width)
    layer.weight = mx.zeros_like(layer.weight)
    layer.bias = mx.zeros_like(layer.bias)
    return layer


class SemanticCards(nn.Module):
    def __init__(self, dims: Dimensions, *, stream_norm: bool = False) -> None:
        super().__init__()
        self.token_embedding = padding_embedding(dims.token_rows, dims.hidden)
        self.encoder = PackedGRU(dims.hidden, dims.hidden)
        self.decklist_projection = nn.Linear(4 * dims.hidden, dims.hidden)
        self.library_projection = nn.Linear(dims.hidden, dims.hidden, bias=False)
        if stream_norm:
            self.hand_norm = nn.LayerNorm(dims.hidden, eps=1e-5)
            self.library_norm = nn.LayerNorm(dims.hidden, eps=1e-5)
            self.decklist_norm = nn.LayerNorm(dims.hidden, eps=1e-5)


class Facts(nn.Module):
    def __init__(self, dims: Dimensions, hashed_buckets: int) -> None:
        super().__init__()
        if hashed_buckets:
            self.ident = nn.Embedding(hashed_buckets, dims.hidden)
            self.detail = nn.Embedding(hashed_buckets, dims.hidden)
            self.source = nn.Embedding(hashed_buckets, dims.hidden)
        self.kind = nn.Embedding(dims.fact_kinds + 1, dims.hidden)
        self.numeric = nn.Linear(dims.fact, dims.hidden)
        self.program_numeric = nn.Linear(1, dims.hidden)
        self.program_sequence = PackedGRU(dims.hidden, dims.hidden)
        self.output = nn.Linear(dims.hidden, dims.hidden)


class RecordReducer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gru = PackedGRU(width, width)
        self.output = nn.Linear(width, width)


class SharedEffects(nn.Module):
    def __init__(self, dims: Dimensions, hashed_buckets: int) -> None:
        super().__init__()
        if hashed_buckets:
            self.modification = nn.Embedding(hashed_buckets, dims.hidden)
            self.detail = nn.Embedding(hashed_buckets, dims.hidden)
            self.source = nn.Embedding(hashed_buckets, dims.hidden)
        self.detail_kind = nn.Embedding(20, dims.hidden)
        self.detail_number = nn.Linear(1, dims.hidden)
        self.header = nn.Linear(dims.effect + 2 * dims.hidden, dims.hidden)
        self.reducer = RecordReducer(dims.hidden)


class NameCandidates(nn.Module):
    def __init__(self, dims: Dimensions) -> None:
        super().__init__()
        self.embedding = padding_embedding(dims.name_rows, dims.hidden)


class Continuation(nn.Module):
    def __init__(self, dims: Dimensions) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(dims.relation + 4 * dims.hidden, dims.hidden),
            nn.Tanh(),
            nn.Linear(dims.hidden, dims.hidden),
        )


# -- the policy ----------------------------------------------------------------------


@dataclass(frozen=True)
class _EncodedObjects:
    rows: mx.array  # original object coordinates, followed by any critic token
    validity: mx.array
    programs: mx.array | None
    shared: mx.array
    frame_context: mx.array


class MLXActorCritic(nn.Module):
    def __init__(
        self,
        dims: Dimensions,
        tables: Tables,
        config: ModelConfig,
        space: ObservationSpace,
        *,
        precision: Precision | None = None,
    ) -> None:
        super().__init__()
        admission.history_config(config, space)
        self._dtype = precision_dtype(precision or default_precision(dims.hidden))
        self._device = mx.default_device()
        self._catalog = None
        self.observation_space = space
        self.value_semantic: Literal["signed_outcome", "win_logit"] | None = (
            "signed_outcome" if config.value_kind == "categorical_wdl" else None
        )
        self._full_programs = (
            tables.full_programs if tables.definition_rows is not None else None
        )
        definition_count = (
            managym.CARD_DEFINITION_COUNT + 1 if tables.definition_rows is None else 0
        )
        self._spec = admission.Spec(config, space, tables, definition_count)
        self._binding = self._spec.binding
        self.dims = dims
        self.config = config
        hidden = dims.hidden
        if tables.definition_rows is None:
            self.semantic_cards = None
            self.card_definitions = padding_embedding(
                managym.CARD_DEFINITION_COUNT + 1, hidden
            )
        else:
            self.semantic_cards = SemanticCards(dims, stream_norm=config.stream_norm)
        self.player_embedding = Projection(dims.player, hidden)
        self.card_embedding = Projection(dims.card, hidden)
        self.perm_embedding = Projection(dims.permanent, hidden)
        self.action_embedding = Projection(dims.action, hidden)

        def attention_layer(*, ownership: bool) -> ObjectAttention:
            return ObjectAttention(
                hidden,
                dims.heads,
                dims.feedforward,
                ownership=ownership,
                pre_norm=config.stream_norm,
                qk_norm_scale=(
                    config.attention_qk_norm_scale if config.attention_qk_norm else None
                ),
                exclusive=config.attention_exclusive,
            )

        if config.attention_on:
            self.attention = attention_layer(ownership=True)
        self.action_layer = Projection((dims.focus + 1) * hidden, hidden)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Identity(),  # MeanPoolingLayer's slot; pooling follows the saved mode
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3 if config.value_kind == "categorical_wdl" else 1),
        )
        self.extra_attention = [
            attention_layer(ownership=False) for _ in range(dims.layers - 1)
        ]
        if config.value_aggregation == "value_token":
            self.value_token = mx.random.normal((1, 1, hidden)) * hidden**-0.5
        if config.policy_film:
            self.policy_film = zero_projection(hidden)
        self.link_from_target = [nn.Linear(hidden, hidden) for _ in range(dims.links)]
        self.link_to_target = [nn.Linear(hidden, hidden) for _ in range(dims.links)]
        hashed_buckets = 0 if config.catalog_records() else tables.record_buckets
        self.facts = Facts(dims, hashed_buckets)
        self.shared_effects = SharedEffects(dims, hashed_buckets)
        self.name_candidates = NameCandidates(dims)
        if config.decision_memory != "none":
            self.decision_memory = DecisionMemory(
                config.decision_memory, config.decision_memory_summaries, hidden
            )
            for layer in (self.attention, *self.extra_attention):
                layer.memory_gate = mx.zeros(())
                layer.memory_gate_scale = config.decision_memory_gate_scale
                layer.memory_projection = nn.Linear(hidden, hidden, bias=False)
        if config.recent_events:
            self.recent_events = RecentEventEncoder(hidden)
        self.continuation = Continuation(dims)
        self.stack_embedding = Projection(dims.stack, hidden)
        self.stack_source = zero_projection(hidden)
        if config.stream_norm:
            self.final_norm = nn.LayerNorm(hidden, eps=1e-5)
            streams = ["player", "card", "permanent", "definition", "context", "stack"]
            self.stream_norms = {
                name: nn.LayerNorm(hidden, eps=1e-5) for name in streams
            }
        if config.belief_count_buckets > 0:
            if config.belief_card_vocab_size < 1:
                raise ValueError(
                    "belief_card_vocab_size must be positive when belief input is enabled"
                )
            self.belief_card_embedding = nn.Embedding(
                config.belief_card_vocab_size, hidden
            )
            self.belief_owner_embedding = nn.Embedding(
                config.belief_owner_role_vocab_size, hidden
            )
            self.belief_zone_embedding = nn.Embedding(
                config.belief_hidden_zone_vocab_size, hidden
            )
            self.belief_count_embedding = Projection(
                config.belief_count_buckets, hidden
            )
            self.belief_global_embedding = Projection(2, hidden)
        if config.focus_film:
            self.focus_film = nn.Linear(dims.focus * hidden, hidden, bias=False)
        # Draw the critic query last so the actor starts from the same weights
        # as a masked-mean policy constructed with the same seed.
        if config.value_aggregation == "attention_readout":
            self.value_readout = AttentionReadout(hidden, dims.heads)
        named = (
            np.flatnonzero(tables.name_definitions)
            if self._full_programs is not None
            else np.empty(0, np.int64)
        )
        self._named_rows = mx.array(tables.name_program_rows[named])
        self._named_names = mx.array(named)

    def to(self, device: str) -> "MLXActorCritic":
        """Choose the MLX stream used to prepare and score the policy."""
        self._device = mlx_device(device)
        return self

    def _encode_catalog(self) -> mx.array | None:
        programs = self._full_programs
        if programs is None:
            return None
        cards = self.semantic_cards
        weights = cards.token_embedding.weight
        table = mx.zeros(
            (len(programs.rows) + 1, self.dims.hidden), dtype=weights.dtype
        )
        if not len(programs.rows):
            return table
        _, finished = cards.encoder.run(
            weights, mx.array(programs.tokens), programs.schedule.sizes
        )
        encoded = _take(finished, mx.array(programs.schedule.restore))
        return table.at[mx.array(programs.rows)].add(encoded)

    def prepare_inference(self) -> None:
        """Cast fixed weights and cache the encoded catalog on the scoring device."""
        self.eval()
        with mx.stream(self._device):
            self.set_dtype(self._dtype)
            mx.eval(self.parameters())
            self._catalog = self._encode_catalog()
            if self._catalog is not None:
                mx.eval(self._catalog)

    def evaluate_logits(self, batch: Prepared[np.ndarray]) -> np.ndarray:
        """Return float32 policy logits without computing the critic."""
        with mx.stream(self._device):
            logits = self._logits(batch, self._encode_objects(batch))
            mx.eval(logits)
            return to_numpy(logits)

    def evaluate(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Return logits and acting-viewer values for search."""
        with mx.stream(self._device):
            state = self._encode_objects(batch)
            logits = self._logits(batch, state)
            values = self._values(state)
            mx.eval(logits, values)
            return to_numpy(logits), to_numpy(values)

    def prepare(
        self, obs: PolicyObservation, *, inference: bool = False
    ) -> Prepared[np.ndarray]:
        """Prepare host observations for a frozen policy's cached catalog."""
        spec = self._spec
        return prepare(
            admission.native_rows(obs, spec, bucketed=False),
            spec.packed_input,
            attention="used_columns" if inference else "padded",
            facts="used_columns" if inference else "padded",
            include_programs=False,
            binding=self._binding,
            memory_summaries=self.config.decision_memory_summaries
            if self.config.decision_memory != "none"
            else 0,
            memory_fold=self.config.decision_memory == "gru",
            value_token="value_token" in self,
        )

    def clear_cache(self) -> None:
        self._catalog = None

    def _public(self, programs: mx.array) -> mx.array:
        """`NameCandidateEncoder.public_definitions`: the definition vectors objects
        read, with names added only under `definition_names`."""
        if not self.config.definition_names:
            return programs
        names = _take(self.name_candidates.embedding.weight, self._named_names)
        return programs.at[self._named_rows].add(names)

    def _stream(self, name: str, x: mx.array) -> mx.array:
        """Normalize one stream summed into object tokens (`stream_norm`)."""
        if "stream_norms" not in self:
            return x
        return self.stream_norms[name](x)

    def _definition_table(self, table: mx.array) -> mx.array:
        """Normalize a definition table [definitions + 1, D] with row 0 kept zero."""
        if "stream_norms" not in self:
            return table
        normed = self.stream_norms["definition"](table[1:])
        return mx.concatenate([mx.zeros((1, table.shape[1]), normed.dtype), normed])

    def _masked_norm(
        self, norm: nn.LayerNorm | None, stream: mx.array, weights: np.ndarray
    ) -> mx.array:
        """A normalized knowledge source contributes zero for seats with no entries."""
        if norm is None:
            return stream
        present = (
            (weights > 0).reshape(weights.shape[0], weights.shape[1], -1).any(axis=-1)
        )
        return norm(stream) * self._floating(present)[..., None]

    # Forward -----------------------------------------------------------------------

    def _floating(self, values: np.ndarray) -> mx.array:
        """Features and masks follow compute weights, never promote half activations."""
        return mx.array(values).astype(self._dtype)

    def _encode_objects(self, batch: Prepared[np.ndarray]) -> _EncodedObjects:
        if not isinstance(batch, Prepared):
            raise TypeError("policy forward requires a Prepared batch")
        if batch.guard is not None:
            batch.guard(self)
        if batch.binding != self._binding:
            raise ValueError("prepared batch belongs to another policy configuration")
        hidden = self.dims.hidden
        b = batch.batch
        programs = self._catalog
        # Every object reader sees the normalized table; raw `programs` keep
        # scoring naming candidates.
        cards = self.semantic_cards
        if programs is None:
            definitions = self._definition_table(self.card_definitions.weight)
        else:
            public_programs = self._public(programs)
            definitions = self._definition_table(public_programs)
        tokens = cards.token_embedding.weight if self.config.catalog_records() else None

        def defs(rows: np.ndarray) -> mx.array:
            return _take(definitions, mx.array(rows))

        # Objects: players, cards, permanents and stack rows.
        card_programs = defs(batch.card_rows)
        agent_player = self._stream(
            "player", self.player_embedding(self._floating(batch.agent_player))
        )
        opponent_player = self._stream(
            "player", self.player_embedding(self._floating(batch.opponent_player))
        )
        if cards is not None:
            attenuation = 1.0 if self.config.stream_norm else 60.0
            known = (
                defs(batch.known_rows)
                * self._floating(batch.known_counts)[..., None]
                / attenuation
            ).sum(2)
            known = self._masked_norm(
                getattr(cards, "hand_norm", None), known, batch.known_counts
            )
            library_pooled = (
                defs(batch.library_rows)
                * self._floating(batch.library_weights)[..., None]
                / attenuation
            ).sum(2)
            known = known + self._masked_norm(
                getattr(cards, "library_norm", None),
                cards.library_projection(library_pooled),
                batch.library_weights,
            )
            pooled = mx.einsum(
                "bsrh,bsrc->bsch",
                defs(batch.deck_rows),
                self._floating(batch.deck_counts),
            ).reshape(b, 2, 4 * hidden)
            known = known + self._masked_norm(
                getattr(cards, "decklist_norm", None),
                cards.decklist_projection(pooled),
                batch.deck_counts,
            )
            agent_player = agent_player + known[:, 0, None]
            opponent_player = opponent_player + known[:, 1, None]
        agent_cards = (
            self._stream("card", self.card_embedding(self._floating(batch.agent_cards)))
            + card_programs[:, 0]
        )
        opponent_cards = (
            self._stream(
                "card", self.card_embedding(self._floating(batch.opponent_cards))
            )
            + card_programs[:, 1]
        )
        permanents = self._stream(
            "permanent", self.perm_embedding(self._floating(batch.permanents))
        ) + defs(batch.permanent_rows)
        parts = [
            agent_player,
            opponent_player,
            agent_cards,
            opponent_cards,
            permanents[:, 0],
            permanents[:, 1],
            self._stream("stack", self.stack_embedding(self._floating(batch.stack)))
            + defs(batch.stack_rows),
        ]
        if (belief := batch.belief) is not None:
            rows = (
                self.belief_card_embedding(mx.array(belief.cards))
                + self.belief_owner_embedding(mx.array(belief.owners))
                + self.belief_zone_embedding(mx.array(belief.zones))
                + self.belief_count_embedding(self._floating(belief.probabilities))
            )
            parts.append(rows * self._floating(belief.validity)[..., None])
            parts.append(
                self.belief_global_embedding(self._floating(belief.globals))[:, None]
            )
        objects = mx.concatenate(parts, axis=1)
        count = objects.shape[1]
        objects = self._links(batch, objects)
        objects = self._join_stack_sources(batch, objects)
        objects = self._facts(batch, objects, tokens, definitions)
        objects = self._effects(batch, objects, tokens, definitions)

        # Continuation relations: per-row encoding, shared and frame context.
        flat = objects.reshape(b * count, hidden)
        linked = [
            _take(flat, mx.array(index)).reshape(b, -1, hidden)
            * self._floating(mask)[..., None]
            for index, mask in zip(
                batch.relation_objects, batch.relation_object_masks, strict=True
            )
        ]
        relation_definitions = defs(batch.relation_rows)
        valid = self._floating(batch.relation_valid)
        encoded = (
            self.continuation.projection(
                mx.concatenate(
                    [
                        self._floating(batch.relation_features),
                        *linked,
                        relation_definitions[:, :, 0],
                        relation_definitions[:, :, 1],
                    ],
                    axis=-1,
                )
            )
            * valid[..., None]
        )
        rows = encoded.shape[1]
        relation_count = valid.sum(1, keepdims=True)
        shared = encoded.sum(1) / mx.maximum(relation_count, 1)
        frames = mx.array(batch.frame_indexes)
        pooled_frames = (
            mx.zeros((b * rows, hidden), objects.dtype)
            .at[frames]
            .add(encoded.reshape(b * rows, hidden))
        )
        frame_counts = (
            mx.zeros((b * rows,), objects.dtype).at[frames].add(valid.reshape(-1))
        )
        frame_context = pooled_frames / mx.maximum(frame_counts, 1)[:, None]
        present = relation_count > 0
        if self.config.recent_events:
            assert batch.events is not None
            shared = shared + self.recent_events(batch.events, objects, definitions)
            present = present | mx.array(batch.events.validity.any(-1, keepdims=True))
        if "stream_norms" in self:
            shared = self._stream("context", shared) * present.astype(shared.dtype)
        # Only real objects receive continuation context.
        validity = self._floating(batch.validity)
        objects = objects + shared[:, None] * validity[..., None]

        summaries = None
        if self.config.decision_memory != "none":
            assert batch.memory is not None and programs is not None
            summaries = self.decision_memory(
                batch.memory,
                cards.token_embedding.weight,
                public_programs,
                self.name_candidates.embedding.weight,
            )
        encoded = self._attend_objects(objects, validity, batch, summaries)
        return _EncodedObjects(
            encoded,
            validity,
            programs,
            shared,
            frame_context,
        )

    def _logits(self, batch: Prepared[np.ndarray], state: _EncodedObjects) -> mx.array:
        b, count = state.validity.shape
        hidden = self.dims.hidden
        # The neutral critic token has no object coordinates for focus or FiLM.
        encoded_objects = state.rows[:, :count]
        if not batch.legal_batches.size:
            return mx.full(batch.legal.shape, -1e8, dtype=mx.float32)

        # Legal actions: joined rows, focus objects, policy head.
        legal_batches = mx.array(batch.legal_batches)
        actions = self.action_embedding(self._floating(batch.action_features))
        actions = (
            actions
            + _take(state.frame_context, mx.array(batch.action_frames))
            * self._floating(batch.action_frame_mask)[:, None]
        )
        names = self.name_candidates.embedding.weight
        actions = (
            actions
            + _take(names, mx.array(batch.name_rows))
            * self._floating(batch.name_mask)[:, None]
        )
        group_names = names[1:]
        if batch.artifact_name_rows.size:
            group_names = mx.concatenate(
                [group_names, _take(names, mx.array(batch.artifact_name_rows))]
            )
        prefix = mx.concatenate(
            [mx.zeros((1, hidden), names.dtype), mx.cumsum(group_names, axis=0)]
        )
        totals = _take(prefix, mx.array(batch.group_last)) - _take(
            prefix, mx.array(batch.group_first)
        )
        actions = (
            actions
            + totals
            / self._floating(batch.group_counts)[:, None]
            * self._floating(batch.group_mask)[:, None]
        )
        if state.programs is not None:
            actions = actions + _take(state.programs, mx.array(batch.candidate_rows))
        actions = actions + _take(state.shared, legal_batches)
        post = encoded_objects.reshape(b * count, hidden)
        focus = batch.focus
        focused = _take(post, mx.array(focus.reshape(-1))).reshape(*focus.shape, hidden)
        focused = (focused * self._floating(batch.focus_mask)[..., None]).reshape(
            focus.shape[0], -1
        )
        if "focus_film" in self:
            actions = actions * (1 + self.focus_film(focused))
        informed = self.action_layer(mx.concatenate([actions, focused], axis=-1))
        if "policy_film" in self:
            valid_mask = state.validity[..., None]
            pooled_state = (encoded_objects * valid_mask).sum(1) / mx.maximum(
                valid_mask.sum(1), 1
            )
            informed = informed * (
                1 + _take(self.policy_film(pooled_state), legal_batches)
            )
        # Keep the invalid-logit sentinel in float32.
        scores = self.policy_head(informed)[:, 0].astype(mx.float32)
        logits = mx.where(
            mx.array(batch.legal),
            _take(scores, mx.array(batch.logit_positions.reshape(-1))).reshape(
                batch.legal.shape
            ),
            -1e8,
        )

        return logits

    def _values(self, state: _EncodedObjects) -> mx.array:
        encoded, validity = state.rows, state.validity
        aggregation = self.config.value_aggregation
        if aggregation == "value_token":
            encoded = encoded[:, -1]
        elif aggregation == "attention_readout":
            encoded = self.value_readout(encoded, validity)
        head = self.value_head.layers
        projected = head[1](head[0](encoded))
        if aggregation == "historical_mean":
            projected = projected.mean(1)
        elif aggregation == "masked_mean":
            projected = (projected * validity[..., None]).sum(1) / validity.sum(
                1, keepdims=True
            )
        values = head[5](head[4](head[3](projected))).astype(mx.float32)
        if self.config.value_kind == "categorical_wdl":
            probabilities = mx.softmax(values, axis=-1)
            return probabilities[:, 2] - probabilities[:, 0]
        return values.squeeze(-1)

    def _attention_stack(
        self,
        objects: mx.array,
        sign: mx.array,
        mask: mx.array,
        keep: mx.array,
        summaries: mx.array | None = None,
    ) -> mx.array:
        for layer in (self.attention, *self.extra_attention):
            objects = layer(objects, sign, mask, keep, summaries)
        return self.final_norm(objects) * keep if "final_norm" in self else objects

    def _attend_objects(
        self,
        objects: mx.array,
        validity: mx.array,
        batch: Prepared[np.ndarray],
        summaries: mx.array | None = None,
    ) -> mx.array:
        """Return objects in original focus coordinates plus any trailing critic token."""
        if not self.config.attention_on:
            return objects
        count = objects.shape[1]
        sign = self._floating(np.where(batch.is_agent, 1, -1))[..., None]
        attended, attended_validity = objects, validity
        columns = batch.attention_columns
        if columns is not None:
            selected = mx.array(columns)
            attended = mx.take(objects, selected, axis=1)
            attended_validity = mx.take(validity, selected, axis=1)
            sign = mx.take(sign, selected, axis=1)
        if "value_token" in self:
            token = mx.broadcast_to(
                self.value_token, (objects.shape[0], 1, objects.shape[-1])
            )
            attended = mx.concatenate((attended, token), axis=1)
            sign = mx.concatenate((sign, mx.zeros_like(sign[:, :1])), axis=1)
            attended_validity = mx.concatenate(
                (attended_validity, mx.ones_like(attended_validity[:, :1])), axis=1
            )
            if columns is not None:
                columns = np.append(columns, count)
                count += 1
        shape = attended.shape
        keep = attended_validity[..., None].astype(objects.dtype)
        mask = mx.where(attended_validity != 0, 0.0, -mx.inf).astype(objects.dtype)[
            :, None, None, :
        ]
        encoded_objects = self._attention_stack(attended, sign, mask, keep, summaries)
        if columns is not None:
            restored = mx.zeros((shape[0], count, shape[-1]), encoded_objects.dtype)
            restored[:, mx.array(columns)] = encoded_objects
            return restored
        return encoded_objects

    def _links(self, batch: Prepared[np.ndarray], objects: mx.array) -> mx.array:
        """`ActorCritic._join_permanent_links`."""
        b, count, hidden = objects.shape
        start = 2 + 2 * batch.agent_cards.shape[1]
        perm_count = 2 * batch.permanents.shape[2]
        flat = objects.reshape(b * count, hidden)
        permanents = objects[:, start : start + perm_count]
        delta = mx.zeros_like(flat)
        local = mx.zeros_like(permanents)
        for targets, mask, from_target, to_target in zip(
            batch.link_targets,
            batch.link_masks,
            self.link_from_target,
            self.link_to_target,
            strict=True,
        ):
            linked = self._floating(mask)[..., None]
            index = mx.array(targets)
            delta = delta.at[index].add(
                (to_target(permanents) * linked).reshape(-1, hidden)
            )
            local = (
                local
                + from_target(_take(flat, index).reshape(permanents.shape)) * linked
            )
        delta = delta.reshape(b, count, hidden)
        return (objects + delta).at[:, start : start + perm_count].add(local)

    def _join_stack_sources(
        self, batch: Prepared[np.ndarray], objects: mx.array
    ) -> mx.array:
        """`ActorCritic._join_stack_sources`: add source embeddings to v11 stack rows."""
        b, total, hidden = objects.shape
        start = 2 + 2 * batch.agent_cards.shape[1] + 2 * batch.permanents.shape[2]
        count = batch.stack.shape[1]
        sources = _take(
            objects.reshape(b * total, hidden), mx.array(batch.stack_targets)
        ).reshape(b, count, hidden)
        delta = self.stack_source(sources) * self._floating(batch.stack_mask)[..., None]
        return objects.at[:, start : start + count].add(delta)

    def _facts(
        self,
        batch: Prepared[np.ndarray],
        objects: mx.array,
        tokens: mx.array | None,
        definitions: mx.array,
    ) -> mx.array:
        """`FactEncoder.forward` over prepared record ids."""
        facts = self.facts
        routes = batch.facts
        b, count, hidden = objects.shape
        shape = routes.kinds.shape

        def rows(table: mx.array, index: np.ndarray) -> mx.array:
            return _take(table, mx.array(index.reshape(-1))).reshape(*shape, hidden)

        if tokens is None:
            ids = (
                facts.ident(mx.array(routes.id_rows))
                + facts.detail(mx.array(routes.detail_rows))
                + facts.source(mx.array(routes.source_rows))
            )
        else:
            ids = (
                rows(tokens, routes.id_rows) * self._floating(routes.id_mask)[..., None]
                + rows(tokens, routes.detail_rows)
                * self._floating(routes.detail_mask)[..., None]
                + rows(tokens, routes.token_rows)
                * self._floating(routes.token_mask)[..., None]
                + rows(definitions, routes.source_rows)
            )
        hidden_rows = (
            facts.kind(mx.array(routes.kinds))
            + ids
            + facts.numeric(self._floating(routes.columns))
        )
        programs = routes.programs
        if programs is not None:
            schedule = programs.schedule
            flat = hidden_rows.reshape(-1, hidden)
            program = _take(flat, mx.array(programs.rows)) + facts.program_numeric(
                _program_number(mx.array(programs.numbers)).astype(self._dtype)[:, None]
            )
            states, _ = facts.program_sequence.run(
                program, mx.array(schedule.gather), schedule.sizes
            )
            program = program + _take(states, mx.array(schedule.unpack))
            flat = mx.where(
                mx.array(programs.mask)[:, None],
                _take(program, mx.array(programs.positions)),
                flat,
            )
            hidden_rows = flat.reshape(*shape, hidden)
        encoded = (
            facts.output(mx.tanh(hidden_rows))
            * self._floating(routes.linked)[..., None]
        )
        delta = (
            mx.zeros((b * count, hidden), objects.dtype)
            .at[mx.array(routes.targets)]
            .add(encoded.reshape(-1, hidden))
        )
        return objects + delta.reshape(b, count, hidden)

    def _effects(
        self,
        batch: Prepared[np.ndarray],
        objects: mx.array,
        tokens: mx.array | None,
        definitions: mx.array,
    ) -> mx.array:
        """`SharedEffectEncoder.forward` over prepared record ids."""
        routes = batch.effects
        if routes is None:
            return objects
        effects = self.shared_effects
        b, count, hidden = objects.shape
        flat = objects.reshape(b * count, hidden)
        controller = (
            _take(flat, mx.array(routes.controller))
            * self._floating(routes.controller_mask)[:, None]
        )
        source_object = (
            _take(flat, mx.array(routes.source_object))
            * self._floating(routes.source_object_mask)[:, None]
        )
        header = effects.header(
            mx.concatenate(
                [self._floating(routes.numeric), controller, source_object], axis=-1
            )
        )
        if tokens is None:
            modification = effects.modification(mx.array(routes.modification_rows))
            sources = effects.source(mx.array(routes.source_rows))
            detail = effects.detail(mx.array(routes.detail_rows))
        else:
            modification = _take(tokens, mx.array(routes.modification_rows))
            sources = _take(definitions, mx.array(routes.source_rows))
            detail = _take(tokens, mx.array(routes.detail_rows))
        detail = (
            detail
            + effects.detail_kind(mx.array(routes.detail_kinds))
            + effects.detail_number(
                _program_number(mx.array(routes.detail_numbers)).astype(self._dtype)[
                    :, None
                ]
            )
            * self._floating(routes.detail_is_number)[:, None]
        )
        table = mx.concatenate(
            [
                mx.stack([modification, sources, mx.tanh(header)], axis=1).reshape(
                    -1, hidden
                ),
                detail,
            ]
        )
        sequence = _take(table, mx.array(routes.token_indexes))
        schedule = routes.schedule
        _, finished = effects.reducer.gru.run(
            sequence, mx.array(schedule.gather), schedule.sizes
        )
        pooled = _take(finished, mx.array(schedule.restore))
        encoded = effects.reducer.output(mx.tanh(pooled))
        delta = (
            mx.zeros_like(flat)
            .at[mx.array(routes.routes)]
            .add(_take(encoded, mx.array(routes.member_records)))
        )
        return objects + delta.reshape(b, count, hidden)


def _program_number(value: mx.array) -> mx.array:
    """Signed log magnitude in the framework graph, matching Torch's order."""
    return mx.sign(value) * mx.log1p(mx.abs(value)) / 10
