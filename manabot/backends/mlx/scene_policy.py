"""Score host-prepared Scene graphs with fixed MLX weights.

Runtime programs share one token table. Printed card rules use a resident
vector per definition, and only cache misses enter the program encoder.
"""

from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from manabot.backends.mlx.arrays import default_precision, precision_dtype, to_numpy
from manabot.backends.mlx.gru import PackedGRU
from manabot.backends.mlx.object_attention import qk_rms_norm
from manabot.backends.mlx.policy import Projection
from manabot.infra.profiler import Profiler
from manabot.policy.inference import HostForward
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import Precision
from manabot.policy.readings import input_width
from manabot.scene.config import SceneConfig
from manabot.scene.input import (
    JaggedPrograms,
    PreparedScene,
    ProgramTable,
    RecurrentPrograms,
    SceneBatch,
    prepare_card_batch,
    prepare_rows,
    program_vocabulary,
)
from manabot.scene.rows import SceneRows, SceneSpace


def _indices(rows: np.ndarray) -> mx.array:
    return mx.array(rows.astype(np.int32, copy=False))


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs)
    )


class Edges(NamedTuple):
    source: mx.array
    target: mx.array
    binding: mx.array
    forward_weight: mx.array
    reverse_weight: mx.array


def _message_weights(
    destinations: mx.array, senders: mx.array, offered: mx.array, counts: mx.array
) -> mx.array:
    # Committed and offered edges have separate degrees at each receiver.
    group = 2 * destinations + offered
    weight = counts[senders]
    degree = mx.zeros(2 * len(counts), dtype=counts.dtype).at[group].add(weight)
    return (weight * mx.rsqrt(mx.maximum(degree[group], 1)))[:, None]


def _rotate(projection: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    first, second = mx.split(projection.astype(mx.float32), 2, axis=-1)
    return mx.concatenate(
        (first * cos - second * sin, second * cos + first * sin), axis=-1
    ).astype(projection.dtype)


class SceneAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def attend(
        self,
        tokens: mx.array,
        mask: mx.array,
        rope: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        batch, length, width = tokens.shape
        packed = self.qkv(self.attention_norm(tokens))
        q, k, v = (
            part.reshape(batch, length, self.heads, -1).transpose(0, 2, 1, 3)
            for part in mx.split(packed, 3, axis=-1)
        )
        q, k = qk_rms_norm(q, k, 1.3)
        if rope is not None:
            q, k = _rotate(q, *rope), _rotate(k, *rope)
        attention = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
        )
        return self.output(
            attention.transpose(0, 2, 1, 3).reshape(batch, length, width)
        )


class ProgramBlock(SceneAttention):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__(width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = _mlp(width, 2 * width, width)

    def __call__(
        self, tokens: mx.array, mask: mx.array, rope: tuple[mx.array, mx.array]
    ) -> mx.array:
        tokens = tokens + self.attend(tokens, mask, rope)
        return tokens + self.mlp(self.mlp_norm(tokens))


class SceneBlock(SceneAttention):
    def __init__(self, config: SceneConfig) -> None:
        width = config.width
        super().__init__(width, config.heads)
        self.message_norm = nn.LayerNorm(width)
        self.source = nn.Linear(width, width, bias=False)
        self.target = nn.Linear(width, width, bias=False)
        self.binding = nn.Linear(width, width)
        self.forward_message = nn.Linear(width, width, bias=False)
        self.reverse_message = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = _mlp(width, config.feedforward_dim, width)

    def __call__(self, nodes: mx.array, edges: Edges, mask: mx.array) -> mx.array:
        width = nodes.shape[-1]
        batch, _, _, length = mask.shape
        # Row zero is the sink for unused edges and is outside board attention.
        dense = nodes[1:].reshape(batch, length, width)
        attention = self.attend(dense, mask).reshape(-1, width)
        nodes = mx.concatenate((nodes[:1], nodes[1:] + attention))
        state = self.message_norm(nodes)
        message = nn.gelu(
            self.source(state)[edges.source]
            + self.target(state)[edges.target]
            + self.binding(edges.binding)
        )
        incoming = self.forward_message(message) * edges.forward_weight
        outgoing = self.reverse_message(message) * edges.reverse_weight
        # Several edges can update the same node in any order on Metal.
        messages = nodes.astype(mx.float32).at[edges.target].add(incoming)
        nodes = messages.at[edges.source].add(outgoing).astype(nodes.dtype)
        return nodes + self.mlp(self.mlp_norm(nodes))


class MLXScenePolicy(nn.Module):
    value_semantic = "signed_outcome"

    def __init__(
        self,
        config: SceneConfig,
        space: SceneSpace,
        *,
        precision: Precision | None = None,
    ) -> None:
        super().__init__()
        if space.card_frames != config.card_frames:
            raise ValueError("Scene space and policy have different card frame layouts")
        self.config = config
        self.observation_space = space
        self.world_binding: dict | None = None
        self.vocabulary = program_vocabulary(config.card_frames)
        self._dtype = precision_dtype(precision or default_precision(config.width))
        width, heads = config.width, config.heads
        self.words = nn.Embedding(len(self.vocabulary.catalog.words), width)
        self.number = nn.Linear(1, width, bias=False)
        if config.encoder == "transformer":
            self.transformer = [ProgramBlock(width, heads) for _ in range(2)]
            self.program_norm = nn.LayerNorm(width)
            head_width = width // heads
            self._rope_frequencies = 10000.0 ** (
                -mx.arange(0, head_width, 2, dtype=mx.float32) / head_width
            )
        else:
            self.gru = PackedGRU(width, width)
        self.columns = [
            Projection(sum(map(input_width, readings)), width)
            for readings in self.vocabulary.columns.values()
        ]
        self.printed_norm = nn.LayerNorm(width, bias=False)
        self.text_norm = nn.LayerNorm(width, bias=False)
        self.column_norm = nn.LayerNorm(width)
        self.operand = nn.Linear(1, width, bias=False)
        self.offered = nn.Embedding(2, width)
        self.edge_norm = nn.LayerNorm(width)
        self.blocks = [SceneBlock(config) for _ in range(config.depth)]
        self.norm = nn.LayerNorm(width)
        self.score = _mlp(4 * width, width, 1)
        self.value_node = nn.Linear(width, width)
        self.value = _mlp(3 * width, width, 1)
        self._card_vectors: mx.array | None = None
        self._card_cached = np.zeros(len(self.vocabulary.catalog.card_bank), dtype=bool)

    def prepare(
        self, rows: SceneRows, *, inference: bool = True
    ) -> PreparedScene[np.ndarray]:
        return prepare_rows(
            rows,
            self.vocabulary,
            encoder=self.config.encoder,
            prepare_cards=not inference,
        )

    def prepare_inference(self) -> None:
        self.eval()
        with mx.stream(mx.gpu):
            # Keep the final value head in its original precision.
            value = self.value.parameters()
            self.set_dtype(self._dtype)
            self.value.update(value)
            mx.eval(self.parameters())
        self.clear_cache()

    def clear_cache(self) -> None:
        self._card_vectors = None
        self._card_cached.fill(False)

    def _encode_transformer(
        self, tokens: mx.array, schedule: JaggedPrograms[np.ndarray]
    ) -> mx.array:
        lengths = np.asarray(schedule.lengths)
        packed = tokens[_indices(schedule.gather)]
        # Power-of-two length groups cap padding even when a single program
        # is much longer than the rest of the pending card rules.
        bands = np.frexp(lengths - 1)[1]
        for band in np.unique(bands):
            selected = np.flatnonzero(bands == band)
            width = int(lengths[selected].max())
            positions = np.arange(width)
            live = positions < lengths[selected, None]
            rows = schedule.offsets[selected, None] + positions
            hidden = packed[_indices(np.where(live, rows, 0))]
            mask = mx.array(live[:, None, None, :])
            angles = (
                mx.arange(width, dtype=mx.float32)[:, None] * self._rope_frequencies
            )
            rope = (mx.cos(angles), mx.sin(angles))
            for block in self.transformer:
                hidden = block(hidden, mask, rope)
            hidden = self.program_norm(hidden).reshape(-1, hidden.shape[-1])
            tokens[_indices(schedule.gather[rows[live]])] = hidden[
                _indices(np.flatnonzero(live))
            ]
        return tokens

    def _pool_programs(self, table: ProgramTable[np.ndarray]) -> mx.array:
        tokens = self.words(_indices(table.words)) + self.number(
            mx.array(table.numbers[:, None], dtype=self._dtype)
        )
        schedule = table.schedule
        if isinstance(schedule, RecurrentPrograms):
            gather = _indices(schedule.gather)
            hidden, _ = self.gru.run(tokens, gather, schedule.sizes)
            tokens[gather] = hidden
        elif isinstance(schedule, JaggedPrograms):
            tokens = self._encode_transformer(tokens, schedule)
        # Long card programs can sum hundreds of token vectors into one row.
        pooled = mx.zeros((len(table.divisor), self.config.width), dtype=mx.float32)
        if len(table.pool_tokens):
            rows = np.repeat(
                np.arange(len(table.divisor), dtype=np.int32),
                np.diff(table.pool_offsets),
            )
            occurrences = tokens[_indices(table.pool_tokens)].astype(mx.float32)
            pooled = pooled.at[_indices(rows)].add(occurrences)
        return pooled / mx.array(table.divisor[:, None])

    def _encode_card_rules(self, definitions: np.ndarray) -> mx.array:
        batch = prepare_card_batch(
            tuple(definitions.tolist()),
            self.vocabulary.catalog,
            np.asarray,
            self.config.encoder,
        )
        programs = self._pool_programs(batch.programs)
        cards = mx.zeros((len(definitions), self.config.width), dtype=programs.dtype)
        return (
            cards.at[_indices(batch.card_slots)]
            .add(programs[_indices(batch.program_rows)])
            .astype(self._dtype)
        )

    def _programs(self, table: ProgramTable[np.ndarray]) -> mx.array:
        pooled = self._pool_programs(table).astype(self._dtype)
        if table.card_definitions:
            definitions = np.asarray(table.card_definitions, dtype=np.int32)
            missing = definitions[~self._card_cached[definitions]]
            if self._card_vectors is None:
                self._card_vectors = mx.zeros(
                    (len(self._card_cached), self.config.width), dtype=self._dtype
                )
            if len(missing):
                self._card_vectors[_indices(missing)] = self._encode_card_rules(missing)
                self._card_cached[missing] = True
            pooled[_indices(table.card_rows)] = mx.take(
                self._card_vectors, _indices(definitions), axis=0
            )
        return pooled

    def _encode_nodes(
        self, scene: SceneBatch[np.ndarray], programs: mx.array
    ) -> mx.array:
        nodes = self.words(_indices(scene.node_kind))
        cards = self.printed_norm(programs[_indices(scene.node_card)])
        text = (
            mx.zeros(nodes.shape, dtype=mx.float32)
            .at[_indices(scene.text_node)]
            .add(programs[_indices(scene.node_text)].astype(mx.float32))
        ).astype(nodes.dtype)
        columns = mx.concatenate(
            [
                layer(mx.array(values, dtype=self._dtype))
                for layer, values in zip(self.columns, scene.node_values, strict=True)
            ]
        )
        return (
            (nodes + cards + self.text_norm(text))
            .at[_indices(np.concatenate(scene.value_nodes))]
            .add(self.column_norm(columns))
        )

    def _encode_bindings(
        self, scene: SceneBatch[np.ndarray], programs: mx.array
    ) -> mx.array:
        return self.edge_norm(
            self.words(_indices(scene.edge_kind))
            + programs[_indices(scene.edge_span)]
            + programs[_indices(scene.edge_label)]
            + programs[_indices(scene.edge_literal)]
            + self.operand(mx.array(scene.edge_slot[:, None], dtype=self._dtype))
            + self.offered(_indices(scene.edge_offered))
        )

    def _values(
        self,
        nodes: mx.array,
        counts: mx.array,
        viewer: mx.array,
        turn: mx.array,
    ) -> mx.array:
        live = nn.relu(self.value_node(nodes[1:])).astype(mx.float32)
        count = counts[..., None]
        pooled = (live.reshape(*counts.shape, -1) * count).sum(axis=1) / count.sum(
            axis=1
        )
        inputs = mx.concatenate((pooled, nodes[viewer], nodes[turn]), axis=-1)
        return self.value(inputs).squeeze(-1)

    def _forward(
        self, batch: PreparedScene[np.ndarray], values: bool
    ) -> tuple[mx.array, mx.array | None]:
        scene = batch.graph
        programs = self._programs(batch.programs)
        encoded = self._encode_nodes(scene, programs)
        binding = self._encode_bindings(scene, programs)

        length = max(scene.node_lengths)
        games = scene.node_games
        # Place packed nodes in dense per-game lanes, keeping row zero for the sink.
        live = 1 + np.arange(len(games)) + (games * length - scene.node_offsets[games])
        rows = _indices(live)
        nodes = mx.zeros(
            (1 + batch.batch * length, self.config.width), dtype=encoded.dtype
        )
        nodes[rows] = encoded
        counts = mx.zeros(len(nodes), dtype=mx.float32)
        counts[rows] = mx.array(scene.node_count, dtype=mx.float32)
        board_counts = counts[1:].reshape(batch.batch, length)
        mask = mx.log(board_counts[:, None, None, :]).astype(nodes.dtype)
        source, target = (
            _indices(live[scene.edge_source]),
            _indices(live[scene.edge_target]),
        )
        offered = _indices(scene.edge_offered)
        edges = Edges(
            source,
            target,
            binding,
            _message_weights(target, source, offered, counts),
            _message_weights(source, target, offered, counts),
        )
        for block in self.blocks:
            nodes = block(nodes, edges, mask)
        nodes = self.norm(nodes)

        offers = _indices(scene.offer_edges)
        first, second, bound = (
            nodes[source[offers]],
            nodes[target[offers]],
            binding[offers],
        )
        logits = self.score(
            mx.concatenate((first, second, bound, first * bound), axis=-1)
        )
        scores = mx.zeros(batch.legal.size, dtype=mx.float32)
        scores[_indices(batch.offer_slots)] = logits.reshape(-1).astype(mx.float32)
        critic = (
            self._values(
                nodes,
                board_counts,
                _indices(live[scene.viewer_players]),
                _indices(live[scene.turns]),
            )
            if values
            else None
        )
        return scores.reshape(batch.legal.shape), critic

    def host_forward(self, profiler: Profiler) -> HostForward:
        def run(
            batch: Prepared[np.ndarray], values: bool
        ) -> tuple[np.ndarray, np.ndarray | None]:
            if not isinstance(batch, PreparedScene):
                raise TypeError("Scene checkpoint requires prepared Scene rows")
            with mx.stream(mx.gpu):
                with profiler.track("model"):
                    logits, critic = self._forward(batch, values)
                with profiler.track("sync"):
                    mx.eval(logits, critic, self._card_vectors)
            with profiler.track("readback"):
                return to_numpy(logits), to_numpy(
                    critic
                ) if critic is not None else None

        return run
