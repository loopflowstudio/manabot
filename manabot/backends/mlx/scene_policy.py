"""Score host-prepared Scene graphs with fixed MLX weights.

Runtime programs share one token table. Printed card rules use a resident
vector per definition, and only cache misses enter the program encoder.
The board scorer traces padded nodes and edges independently of the input
programs, node kinds and legal actions.
"""

from collections.abc import Callable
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


def _mlp(
    inputs: int, hidden: int, outputs: int, activation: nn.Module
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), activation, nn.Linear(hidden, outputs)
    )


def _trunk_norm(config: SceneConfig) -> nn.Module:
    if config.uses_swiglu:
        return nn.RMSNorm(config.width, eps=1e-5)
    return nn.LayerNorm(config.width)


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(width, hidden, bias=False)
        self.w_up = nn.Linear(width, hidden, bias=False)
        self.w_down = nn.Linear(hidden, width, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(tokens)) * self.w_up(tokens))


def _feedforward(config: SceneConfig, hidden: int) -> nn.Module:
    if config.uses_swiglu:
        return SwiGLU(config.width, hidden)
    return _mlp(config.width, hidden, config.width, nn.ReLU())


class Edges(NamedTuple):
    source: mx.array
    target: mx.array
    binding: mx.array
    forward_weight: mx.array
    reverse_weight: mx.array


class Board(NamedTuple):
    nodes: mx.array
    counts: mx.array
    edge_indices: mx.array  # source, target, offered
    binding: mx.array
    value_indices: mx.array  # viewer, turn


def _board_capacity(size: int, game_capacity: int) -> int:
    # Small vectors spend proportionally more time tracing new shapes.
    exponent = (size - 1).bit_length()
    if game_capacity <= 4:
        return 1 << max(3, exponent)
    # Limit padding on larger vectors where attention and messages cost more.
    step = 1 << max(3, exponent - 2)
    return max(step, ((size + step - 1) // step) * step)


def _message_weights(
    destinations: mx.array, senders: mx.array, offered: mx.array, counts: mx.array
) -> mx.array:
    # Committed and offered edges have separate degrees at each receiver.
    group = 2 * destinations + offered
    weight = counts[senders]
    degree = mx.zeros(2 * len(counts), dtype=counts.dtype).at[group].add(weight)
    return (weight * mx.rsqrt(mx.maximum(degree[group], 1)))[:, None]


class SceneAttention(nn.Module):
    def __init__(self, config: SceneConfig) -> None:
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.attention_norm = _trunk_norm(config)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def attend(
        self,
        tokens: mx.array,
        mask: mx.array,
        rope: nn.RoPE | None = None,
    ) -> mx.array:
        batch, length, width = tokens.shape
        packed = self.qkv(self.attention_norm(tokens))
        q, k, v = (
            part.reshape(batch, length, self.heads, -1).transpose(0, 2, 1, 3)
            for part in mx.split(packed, 3, axis=-1)
        )
        q, k = qk_rms_norm(q, k, 1.3)
        if rope is not None:
            q, k = rope(q), rope(k)
        attention = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
        )
        return self.output(
            attention.transpose(0, 2, 1, 3).reshape(batch, length, width)
        )


class ProgramBlock(SceneAttention):
    def __init__(self, config: SceneConfig) -> None:
        super().__init__(config)
        self.rope = nn.RoPE(config.width // config.heads)
        self.mlp_norm = _trunk_norm(config)
        self.mlp = _feedforward(config, config.program_feedforward_dim)

    def __call__(self, tokens: mx.array, mask: mx.array) -> mx.array:
        tokens = tokens + self.attend(tokens, mask, self.rope)
        return tokens + self.mlp(self.mlp_norm(tokens))


class SceneBlock(SceneAttention):
    def __init__(self, config: SceneConfig) -> None:
        width = config.width
        super().__init__(config)
        self.message_norm = _trunk_norm(config)
        self.source = nn.Linear(width, width, bias=False)
        self.target = nn.Linear(width, width, bias=False)
        self.binding = nn.Linear(width, width)
        self.forward_message = nn.Linear(width, width, bias=False)
        self.reverse_message = nn.Linear(width, width, bias=False)
        self.mlp_norm = _trunk_norm(config)
        self.mlp = _feedforward(config, config.feedforward_dim)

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
        width = config.width
        self.words = nn.Embedding(len(self.vocabulary.catalog.words), width)
        self.number = nn.Linear(1, width, bias=False)
        if config.encoder == "transformer":
            self.transformer = [
                ProgramBlock(config) for _ in range(config.program_depth)
            ]
            self.program_norm = _trunk_norm(config)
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
        self.norm = _trunk_norm(config)
        activation = nn.SiLU if config.uses_swiglu else nn.ReLU
        self.score = _mlp(4 * width, width, 1, activation())
        self.value_node = nn.Linear(width, width)
        self.value_node_activation = activation()
        self.value = _mlp(3 * width, width, 1, activation())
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
            for block in self.transformer:
                hidden = block(hidden, mask)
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
        live = self.value_node_activation(self.value_node(nodes[1:])).astype(mx.float32)
        count = counts[..., None]
        pooled = (live.reshape(*counts.shape, -1) * count).sum(axis=1) / count.sum(
            axis=1
        )
        inputs = mx.concatenate((pooled, nodes[viewer], nodes[turn]), axis=-1)
        return self.value(inputs).squeeze(-1)

    def _prepare_board(self, batch: PreparedScene[np.ndarray]) -> Board:
        scene = batch.graph
        programs = self._programs(batch.programs)
        encoded = self._encode_nodes(scene, programs)
        binding = self._encode_bindings(scene, programs)

        game_capacity = 1 << (batch.batch - 1).bit_length()
        length = _board_capacity(max(scene.node_lengths), game_capacity)
        games = scene.node_games
        # Place packed nodes in dense per-game lanes, keeping row zero for the sink.
        live = 1 + np.arange(len(games)) + (games * length - scene.node_offsets[games])
        nodes = mx.zeros(
            (1 + game_capacity * length, self.config.width), dtype=encoded.dtype
        )
        nodes[_indices(live)] = encoded
        counts = np.zeros((game_capacity, length), dtype=np.float32)
        counts.flat[live - 1] = scene.node_count
        # Dummy games need one valid attention key and a nonzero pooling divisor.
        counts[batch.batch :, 0] = 1

        edge_count = len(scene.edge_source)
        edge_capacity = _board_capacity(edge_count, game_capacity)
        edge_indices = np.zeros((3, edge_capacity), dtype=np.int32)
        edge_indices[0, :edge_count] = live[scene.edge_source]
        edge_indices[1, :edge_count] = live[scene.edge_target]
        edge_indices[2, :edge_count] = scene.edge_offered
        value_indices = np.zeros((2, game_capacity), dtype=np.int32)
        value_indices[0, : batch.batch] = live[scene.viewer_players]
        value_indices[1, : batch.batch] = live[scene.turns]
        return Board(
            nodes,
            mx.array(counts),
            mx.array(edge_indices),
            mx.pad(binding, ((0, edge_capacity - edge_count), (0, 0))),
            mx.array(value_indices),
        )

    def _score_board(
        self, board: Board, values: bool
    ) -> tuple[mx.array, mx.array | None]:
        nodes = board.nodes
        source, target, offered = board.edge_indices
        # Padded edges send from and receive at the sink, which has zero weight.
        counts = mx.concatenate((mx.zeros(1), board.counts.reshape(-1)))
        mask = mx.log(board.counts[:, None, None, :]).astype(nodes.dtype)
        edges = Edges(
            source,
            target,
            board.binding,
            _message_weights(target, source, offered, counts),
            _message_weights(source, target, offered, counts),
        )
        for block in self.blocks:
            nodes = block(nodes, edges, mask)
        nodes = self.norm(nodes)

        first, second, bound = nodes[source], nodes[target], edges.binding
        logits = self.score(
            mx.concatenate((first, second, bound, first * bound), axis=-1)
        ).squeeze(-1)
        critic = (
            self._values(nodes, board.counts, *board.value_indices) if values else None
        )
        return logits, critic

    def _forward(
        self,
        batch: PreparedScene[np.ndarray],
        values: bool,
        score_board: Callable[[Board, bool], tuple[mx.array, mx.array | None]],
    ) -> tuple[mx.array, mx.array | None]:
        logits, critic = score_board(self._prepare_board(batch), values)
        offers = _indices(batch.graph.offer_edges)
        scores = mx.zeros(batch.legal.size, dtype=mx.float32)
        scores[_indices(batch.offer_slots)] = logits[offers].astype(mx.float32)
        if critic is not None:
            critic = critic[: batch.batch]
        return scores.reshape(batch.legal.shape), critic

    def host_forward(self, profiler: Profiler) -> HostForward:
        score_board = mx.compile(self._score_board)

        def run(
            batch: Prepared[np.ndarray], values: bool
        ) -> tuple[np.ndarray, np.ndarray | None]:
            if not isinstance(batch, PreparedScene):
                raise TypeError("Scene checkpoint requires prepared Scene rows")
            with mx.stream(mx.gpu):
                with profiler.track("model"):
                    logits, critic = self._forward(batch, values, score_board)
                with profiler.track("sync"):
                    mx.eval(logits, critic, self._card_vectors)
            with profiler.track("readback"):
                return to_numpy(logits), to_numpy(
                    critic
                ) if critic is not None else None

        return run
