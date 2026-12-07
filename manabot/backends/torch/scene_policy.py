"""Score a batch of Scene graphs with shared program encodings.

Nodes attend within their own game. At every depth, committed and offered
edges exchange messages conditioned on their binding. The actor scores the
offered edges and the critic reads the board, viewer, and turn.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import NamedTuple, overload

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch.arrays import from_numpy, on_device
from manabot.backends.torch.compile import compilation_allowed, compiled_forward_body
from manabot.backends.torch.compile_cache import persist_cache
from manabot.backends.torch.live_tokens import attend_jagged
from manabot.backends.torch.object_attention import qk_rms_norm
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import ProjectionLayer, layer_init
from manabot.backends.torch.scene_compile import warm_board_cache
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.policy.readings import input_width
from manabot.scene.config import DEFAULT_ENCODER, Encoder, SceneConfig
from manabot.scene.input import (
    CardBatch,
    PreparedScene,
    ProgramRanges,
    ProgramSpan,
    ProgramTable,
    RecurrentPrograms,
    SceneBatch,
    SceneGraph,
    SceneInput,
    pack_nodes,
    prepare,
    prepare_card_batch,
    prepare_rows,
    program_vocabulary,
)
from manabot.scene.rows import SceneRow, SceneRows, SceneSpace
from managym._managym import _Scene


class Edges(NamedTuple):
    source: Tensor
    target: Tensor
    binding: Tensor
    forward_weight: Tensor
    reverse_weight: Tensor


class EncodedScene(NamedTuple):
    nodes: Tensor
    bindings: Tensor


class ValueProjection(nn.Linear):
    def forward(self, values: Tensor) -> Tensor:
        # A single output per decision needs no matrix multiply. Reduce across
        # features so regrouping rows does not select a different GEMM.
        return (values * self.weight).sum(dim=-1, keepdim=True) + self.bias


def message_weights(
    destinations: Tensor, senders: Tensor, offered: Tensor, counts: Tensor
) -> Tensor:
    """Normalize each node's incoming messages by edge status and direction."""
    # Two degree entries per receiver keep wide offers from diluting committed
    # messages. A repeated sender contributes its multiplicity to both sums.
    group = 2 * destinations + offered
    weight = counts[senders]
    degree = counts.new_zeros(2 * len(counts)).index_add(0, group, weight)
    return (weight * degree[group].clamp_min(torch.finfo(weight.dtype).tiny).rsqrt())[
        :, None
    ]


def multiplicity_keys(
    q: Tensor, k: Tensor, v: Tensor, log_count: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Add log multiplicity to each key's scaled logit without an SDPA mask."""
    width = q.shape[-1]
    # Fused jagged SDPA takes equal, 8-aligned head widths. With its default
    # scale, the extra dot-product term is exactly log_count.
    padded = (width + 8) // 8 * 8
    extra = padded - width - 1
    ones = torch.full_like(q[..., :1], padded**0.5)
    bias = log_count.to(k.dtype)[:, None, None].expand_as(k[..., :1])
    q = F.pad(torch.cat((q * (padded / width) ** 0.5, ones), dim=-1), (0, extra))
    k = F.pad(torch.cat((k, bias), dim=-1), (0, extra))
    return q, k, F.pad(v, (0, extra + 1))


def attend_packed(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    offsets: Tensor,
    max_length: int,
    mps_lengths: tuple[int, ...],
) -> Tensor:
    """Attend within each sequence in packed [tokens, heads, head width] coordinates."""
    if offsets.shape[0] == 2:
        return (
            F.scaled_dot_product_attention(
                *(part.transpose(0, 1).unsqueeze(0) for part in (q, k, v))
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    if q.device.type == "mps":
        # Jagged SDPA is unavailable on MPS.
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    a.transpose(0, 1), b.transpose(0, 1), c.transpose(0, 1)
                ).transpose(0, 1)
                for a, b, c in zip(
                    q.split(mps_lengths),
                    k.split(mps_lengths),
                    v.split(mps_lengths),
                    strict=True,
                )
            ]
        )
    return attend_jagged(q, k, v, offsets, max_length)


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate split-half pairs in float32, then restore the attention dtype."""

    def rotate(projection: Tensor) -> Tensor:
        first, second = projection.float().chunk(2, dim=-1)
        return torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        ).to(projection.dtype)

    return rotate(q), rotate(k)


class SceneAttention(nn.Module):
    """Attention projections shared by both blocks, with checkpoint keys at block scope."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        # Match MultiheadAttention's initialization for the packed Q/K/V map.
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.output.bias)

    def project_qkv(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = (
            self.qkv(self.attention_norm(tokens))
            .unflatten(-1, (3, self.heads, -1))
            .unbind(1)
        )
        q, k = qk_rms_norm(q, k, 1.3)
        return q, k, v


class ProgramBlock(SceneAttention):
    """Contextualize each program with pre-norm attention and feed-forward layers."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__(width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(width, 2 * width)),
            nn.ReLU(),
            layer_init(nn.Linear(2 * width, width)),
        )

    def forward(
        self,
        tokens: Tensor,
        offsets: Tensor,
        lengths: tuple[int, ...],
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        q, k, v = self.project_qkv(tokens)
        q, k = apply_rope(q, k, cos, sin)
        attention = attend_packed(q, k, v, offsets, max(lengths), lengths)
        tokens = tokens + self.output(attention.reshape_as(tokens))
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
        nn.init.zeros_(self.forward_message.weight)
        nn.init.zeros_(self.reverse_message.weight)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(width, config.feedforward_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(config.feedforward_dim, width)),
        )

    def forward(
        self,
        nodes: Tensor,
        edges: Edges,
        offsets: Tensor,
        max_nodes: int,
        mps_lengths: tuple[int, ...],
        log_count: Tensor,
    ) -> Tensor:
        q, k, v = self.project_qkv(nodes)
        head_width = v.shape[-1]
        q, k, v = multiplicity_keys(q, k, v, log_count)
        attention = attend_packed(q, k, v, offsets, max_nodes, mps_lengths)
        nodes = nodes + self.output(attention[..., :head_width].reshape_as(nodes))
        state = self.message_norm(nodes)
        message = F.gelu(
            self.source(state[edges.source])
            + self.target(state[edges.target])
            + self.binding(edges.binding)
        )
        incoming = self.forward_message(message) * edges.forward_weight
        outgoing = self.reverse_message(message) * edges.reverse_weight
        nodes = nodes.index_add(0, edges.target, incoming.to(nodes.dtype))
        nodes = nodes.index_add(0, edges.source, outgoing.to(nodes.dtype))
        return nodes + self.mlp(self.mlp_norm(nodes))


class ScenePolicy(nn.Module):
    def __init__(
        self,
        width: int = 160,
        heads: int | None = None,
        *,
        depth: int = 8,
        encoder: Encoder = DEFAULT_ENCODER,
        card_frames: bool = False,
        program_depth: int = 2,
        mlp_mult: int | None = None,
        space: SceneSpace | None = None,
    ) -> None:
        super().__init__()
        if heads is None:
            head_width = next(d for d in (64, 32, 16, 8, 4, 2, 1) if width % d == 0)
            heads = width // head_width
        self.config = SceneConfig(
            width, heads, depth, encoder, card_frames, program_depth, mlp_mult
        )
        self.observation_space = space or SceneSpace(card_frames=card_frames)
        if self.observation_space.card_frames != card_frames:
            raise ValueError("Scene space and policy have different card frame layouts")
        self.world_binding: dict | None = None
        self.value_semantic = "signed_outcome"
        self.vocabulary = program_vocabulary(card_frames)
        self.words = nn.Embedding(len(self.vocabulary.catalog.words), width)
        self.number = nn.Linear(1, width, bias=False)
        self.gru = (
            None if encoder == "transformer" else nn.GRU(width, width, batch_first=True)
        )
        self.transformer = nn.ModuleList(
            ProgramBlock(width, heads)
            for _ in range(program_depth if encoder == "transformer" else 0)
        )
        self.program_norm = nn.LayerNorm(width) if encoder == "transformer" else None
        if self.program_norm is not None:
            head_width = width // heads
            self.register_buffer(
                "rope_frequencies",
                10000.0
                ** (-torch.arange(0, head_width, 2, dtype=torch.float32) / head_width),
                persistent=False,
            )
        self.columns = nn.ModuleList(
            ProjectionLayer(sum(map(input_width, readings)), width)
            for readings in self.vocabulary.columns.values()
        )
        # Zero input denotes an absent text stream, even after training.
        self.printed_norm = nn.LayerNorm(width, bias=False)
        self.text_norm = nn.LayerNorm(width, bias=False)
        self.column_norm = nn.LayerNorm(width)
        self.operand = nn.Linear(1, width, bias=False)
        self.offered = nn.Embedding(2, width)
        self.edge_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(SceneBlock(self.config) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(
            layer_init(nn.Linear(4 * width, width)),
            nn.ReLU(),
            layer_init(nn.Linear(width, 1), gain=0.01),
        )
        self.value_node = layer_init(nn.Linear(width, width))
        self.value = nn.Sequential(
            layer_init(nn.Linear(3 * width, width)),
            nn.ReLU(),
            layer_init(ValueProjection(width, 1)),
        )

    @property
    def device_type(self) -> str:
        return self.words.weight.device.type

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @overload
    def prepare(self, scene: _Scene) -> SceneInput[Tensor]: ...

    @overload
    def prepare(
        self,
        scene: SceneRows,
        *,
        inference: bool = False,
        layout: InferenceLayout | None = None,
    ) -> PreparedScene[np.ndarray]: ...

    # Scene rows have one layout; a v11 `layout` does not apply to them.
    def prepare(
        self,
        scene: _Scene | SceneRows,
        *,
        inference: bool = False,
        layout: InferenceLayout | None = None,
    ) -> SceneInput[Tensor] | PreparedScene[np.ndarray]:
        if isinstance(scene, SceneRows):
            return prepare_rows(
                scene,
                self.vocabulary,
                encoder=self.config.encoder,
                prepare_cards=not inference,
            )
        return self.prepare_many([scene])[0]

    def check_observation(
        self, rows: SceneRows, *, layout: InferenceLayout | None = None
    ) -> None:
        if not isinstance(rows, SceneRows):
            raise TypeError("ScenePolicy requires native Scene rows")
        rows.check_action_support()

    def prepare_admitted(
        self,
        rows: SceneRows,
        *,
        layout: InferenceLayout | None = None,
        needs: np.ndarray | None = None,
    ) -> PreparedScene[np.ndarray]:
        return prepare_rows(
            rows,
            self.vocabulary,
            encoder=self.config.encoder,
        )

    def scene_inference(self) -> "SceneInference":
        return SceneInference(self)

    def prepare_many(
        self, scenes: Sequence[_Scene | SceneRow]
    ) -> list[SceneInput[Tensor]]:
        device = self.words.weight.device
        return prepare(
            scenes,
            self.vocabulary,
            lambda array: from_numpy(array, device),
            encoder=self.config.encoder,
            prepare_cards=torch.is_grad_enabled(),
        )

    def encode_programs(
        self,
        table: ProgramTable[Tensor],
        inference: "SceneInference | None" = None,
        spans: dict[ProgramSpan, int] | None = None,
    ) -> Tensor:
        pooled = (
            inference.encode_runtime(table, spans)
            if inference is not None and spans is not None and compilation_allowed()
            else self.pool_programs(table, self.encode_program_tokens(table))
        )
        if table.card_definitions:
            cards = (
                self.encode_printings(table.card_definitions, batch=table.card_batch)
                if inference is None
                else inference.encode_printings(table.card_definitions)
            )
            pooled = pooled.index_copy(0, table.card_rows, cards.to(pooled.dtype))
        return pooled

    def encode_program_tokens(self, table: ProgramTable[Tensor]) -> Tensor:
        numbers = table.numbers.to(self.number.weight.dtype)
        tokens = self.words(table.words) + self.number(numbers.unsqueeze(-1))
        schedule = table.schedule
        if schedule is None:
            return tokens
        hidden = tokens[schedule.gather]
        if isinstance(schedule, RecurrentPrograms):
            assert self.gru is not None
            hidden, _ = packed_gru(self.gru, hidden, schedule.sizes)
        else:
            assert self.program_norm is not None
            angles = schedule.positions[:, None].float() * self.rope_frequencies
            cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
            for layer in self.transformer:
                hidden = layer(hidden, schedule.offsets, schedule.lengths, cos, sin)
            hidden = self.program_norm(hidden).to(tokens.dtype)
        return tokens.index_copy(0, schedule.gather, hidden)

    @staticmethod
    def pool_programs(table: ProgramTable[Tensor], states: Tensor) -> Tensor:
        occurrences = states[table.pool_tokens]
        if states.device.type == "mps":
            # MPS uses the same scatter reduction as the rest of the Scene.
            rows = torch.arange(len(table.divisor), device=states.device)
            rows = rows.repeat_interleave(
                table.pool_offsets.diff(), output_size=len(occurrences)
            )
            pooled = states.new_zeros((len(table.divisor), states.shape[-1]))
            return pooled.index_add(0, rows, occurrences) / table.divisor[:, None]
        pooled = F.embedding_bag(
            torch.arange(len(occurrences), device=states.device),
            occurrences,
            table.pool_offsets,
            mode="sum",
            include_last_offset=True,
        )
        return pooled / table.divisor[:, None]

    def encode_printings(
        self,
        definitions: tuple[int, ...],
        *,
        batch: CardBatch[Tensor] | None = None,
    ) -> Tensor:
        """Encode every distinct printed program across `definitions` in one batch."""
        if not definitions:
            return self.words.weight.new_zeros((0, self.config.width))
        if batch is None:
            device = self.words.weight.device
            batch = prepare_card_batch(
                definitions,
                self.vocabulary.catalog,
                lambda array: from_numpy(array, device),
                self.config.encoder,
            )
        programs = self.pool_programs(
            batch.programs, self.encode_program_tokens(batch.programs)
        )
        cards = programs.new_zeros((len(definitions), self.config.width))
        return cards.index_add(0, batch.card, programs[batch.text])

    def encode_nodes(self, scene: SceneGraph[Tensor], programs: Tensor) -> Tensor:
        nodes = self.words(scene.node_kind)
        printed = self.printed_norm(programs[scene.printed_text])
        text = nodes.new_zeros(nodes.shape).index_add(
            0, scene.text_node, programs[scene.node_text]
        )
        # Each kind projects only its own columns; attention sees all nodes together.
        # Regrouping changes the row count and CUDA BF16 rounding of each projection.
        column_precision = (
            torch.autocast("cuda", enabled=False)
            if nodes.is_cuda and torch.is_autocast_enabled("cuda")
            else nullcontext()
        )
        with column_precision:
            columns = torch.cat(
                [
                    layer(values)
                    for layer, values in zip(
                        self.columns, scene.node_values, strict=True
                    )
                ]
            )
        return (nodes + printed + self.text_norm(text)).index_add(
            0, torch.cat(scene.value_nodes), self.column_norm(columns).to(nodes.dtype)
        )

    def forward(self, scene: SceneInput[Tensor]) -> tuple[Tensor, Tensor]:
        return self.forward_many([scene])[0]

    def forward_many(
        self, scenes: Sequence[SceneInput[Tensor]]
    ) -> list[tuple[Tensor, Tensor]]:
        """Evaluate scenes prepared together, with one differentiable program table per update."""
        table = scenes[0].programs
        if any(scene.programs is not table for scene in scenes):
            raise ValueError("Scene minibatch must be prepared together")
        logits, values = self.score_batch(self.pack_inputs(scenes), table)
        return list(
            zip(
                logits.split([len(s.offer_edges) for s in scenes]),
                values.unbind(),
                strict=True,
            )
        )

    def forward_distribution(
        self, obs: Prepared[Tensor], *, inference: "SceneInference | None" = None
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(obs, PreparedScene):
            raise TypeError("ScenePolicy requires prepared Scene rows")
        logits, values = self.score_batch(
            obs.graph, obs.programs, inference, obs.program_spans
        )
        scores = logits.new_zeros(obs.legal.numel()).index_copy(
            0, obs.offer_slots, logits
        )
        return scores.view_as(obs.legal), values[:, None]

    def score_batch(
        self,
        scene: SceneBatch[Tensor],
        table: ProgramTable[Tensor],
        inference: "SceneInference | None" = None,
        spans: dict[ProgramSpan, int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        programs = self.encode_programs(table, inference, spans)
        max_nodes = max(scene.node_lengths)
        if (
            inference is not None
            and inference.compile_board
            and programs.is_cuda
            and compilation_allowed()
        ):
            return inference.score_board(scene, programs, max_nodes)
        mps_lengths = scene.node_lengths if programs.device.type == "mps" else ()
        return self._score_board(scene, programs, max_nodes, mps_lengths)

    def _score_board(
        self,
        scene: SceneBatch[Tensor],
        programs: Tensor,
        max_nodes: int,
        mps_lengths: tuple[int, ...] = (),
    ) -> tuple[Tensor, Tensor]:
        # CUDA traces tensor shapes and packed offsets, never Python row lengths.
        encoded = self.encode_batch(scene, programs, max_nodes, mps_lengths)
        return self.readout(scene, encoded)

    def pack_inputs(self, scenes: Sequence[SceneInput[Tensor]]) -> SceneBatch[Tensor]:
        device = self.words.weight.device
        return pack_nodes(scenes, torch.cat, lambda array: from_numpy(array, device))

    def encode_scenes(
        self, scenes: Sequence[SceneInput[Tensor]], programs: Tensor
    ) -> tuple[EncodedScene, ...]:
        """Return per-game states for probes that inspect or blank exact spans."""
        batch = self.pack_inputs(scenes)
        mps_lengths = batch.node_lengths if programs.device.type == "mps" else ()
        nodes, bindings = self.encode_batch(
            batch, programs, max(batch.node_lengths), mps_lengths
        )
        return tuple(
            EncodedScene(*states)
            for states in zip(
                nodes.split(batch.node_lengths),
                bindings.split([len(s.edge_source) for s in scenes]),
                strict=True,
            )
        )

    def encode_batch(
        self,
        scene: SceneBatch[Tensor],
        programs: Tensor,
        max_nodes: int,
        mps_lengths: tuple[int, ...],
    ) -> EncodedScene:
        nodes = self.encode_nodes(scene, programs)
        offered = scene.edge_offered.long()
        bindings = self.edge_norm(
            self.words(scene.edge_kind)
            + programs[scene.edge_span]
            + programs[scene.edge_label]
            + programs[scene.edge_literal]
            + self.operand(scene.edge_slot[:, None])
            + self.offered(offered)
        )
        source, target = scene.edge_source, scene.edge_target
        counts = scene.node_count
        edges = Edges(
            source,
            target,
            bindings,
            message_weights(target, source, offered, counts),
            message_weights(source, target, offered, counts),
        )
        log_count = counts.log()
        for block in self.blocks:
            nodes = block(
                nodes, edges, scene.node_offsets, max_nodes, mps_lengths, log_count
            )
        return EncodedScene(self.norm(nodes), bindings)

    def readout(
        self, scene: SceneBatch[Tensor], encoded: EncodedScene
    ) -> tuple[Tensor, Tensor]:
        offers = scene.offer_edges
        source = encoded.nodes[scene.edge_source[offers]]
        target = encoded.nodes[scene.edge_target[offers]]
        binding = encoded.bindings[offers]
        logits = self.score(
            torch.cat((source, target, binding, source * binding), dim=1)
        )
        # Apply the nonlinearity per occurrence before multiplying by its
        # equivalence-class size. Both reductions accumulate in fp32.
        live = self.value_node(encoded.nodes).relu().float()
        count = scene.node_count.float()
        games = scene.viewer_players.shape[0]
        totals = count.new_zeros(games).index_add(0, scene.node_games, count)
        pooled = (
            live.new_zeros((games, live.shape[1])).index_add(
                0, scene.node_games, live * count[:, None]
            )
            / totals[:, None]
        )
        value_input = torch.cat(
            (
                pooled,
                encoded.nodes[scene.viewer_players],
                encoded.nodes[scene.turns],
            ),
            dim=1,
        )
        # The critic feeds rollout targets. Small differences from printing
        # batches can straddle a BF16 rounding boundary in the final MLP.
        with torch.autocast(value_input.device.type, enabled=False):
            value = self.value(value_input)
        return logits.squeeze(-1), value.squeeze(-1)


class SceneInference:
    """Own detached program vectors for one fixed policy, device and precision."""

    def __init__(self, policy: ScenePolicy, *, compile_board: bool = False) -> None:
        self.policy = policy
        self.compile_board = compile_board
        self._compiled_board: Callable[..., tuple[Tensor, Tensor]] | None = None
        self.printings: dict[int, Tensor] = {}
        self._runtime_rows: dict[ProgramSpan, int] = {}
        self._runtime_vectors: Tensor | None = None

    def close(self) -> None:
        self.printings.clear()
        self._runtime_rows = {}
        self._runtime_vectors = None

    def prepare(self, rows: SceneRows) -> PreparedScene[np.ndarray]:
        return prepare_rows(
            rows,
            self.policy.vocabulary,
            encoder=self.policy.config.encoder,
            prepare_cards=False,
            track_spans=(
                self.compile_board
                and self.policy.config.encoder == "transformer"
                and compilation_allowed()
            ),
        )

    @torch.no_grad()
    def encode_runtime(
        self, table: ProgramTable[Tensor], spans: dict[ProgramSpan, int]
    ) -> Tensor:
        """Reuse only the previous chunk's exact expanded program and span."""
        policy = self.policy
        previous = self._runtime_vectors
        if (
            previous is not None
            and len(previous) == len(table.divisor)
            and spans == self._runtime_rows
        ):
            return previous
        hits = [
            (row, self._runtime_rows[span])
            for span, row in spans.items()
            if span in self._runtime_rows
        ]
        if not hits or previous is None:
            pooled = policy.pool_programs(table, policy.encode_program_tokens(table))
        else:
            ranges = ProgramRanges(policy.config.encoder, policy.vocabulary.catalog)
            misses = [
                (row, ranges.expanded_reference(*span))
                for span, row in spans.items()
                if span not in self._runtime_rows
            ]

            def transfer(array: np.ndarray) -> Tensor:
                return from_numpy(array, previous.device)

            def scatter(
                dest: Tensor, rows: list[tuple[int, int]], source: Tensor
            ) -> Tensor:
                slots, picks = transfer(np.asarray(rows, dtype=np.int64).T).unbind()
                return dest.index_copy_(0, slots, source[picks])

            pooled = scatter(
                previous.new_zeros((len(table.divisor), previous.shape[1])),
                hits,
                previous,
            )
            if misses:
                missing = ranges.table(transfer)
                encoded = policy.pool_programs(
                    missing, policy.encode_program_tokens(missing)
                )
                pooled = scatter(pooled, misses, encoded)
        self._runtime_rows = spans
        self._runtime_vectors = pooled
        return pooled

    def score_board(
        self, scene: SceneBatch[Tensor], programs: Tensor, max_nodes: int
    ) -> tuple[Tensor, Tensor]:
        policy = self.policy
        if self._compiled_board is not None:
            return self._compiled_board(policy, scene, programs, max_nodes)
        key = warm_board_cache(policy, programs.device)
        compiled = compiled_forward_body(
            policy, ScenePolicy._score_board, grad_enabled=False, device=programs.device
        )
        result = compiled(policy, scene, programs, max_nodes)
        self._compiled_board = compiled
        if key is not None:
            persist_cache(key)
        return result

    @torch.no_grad()
    def encode_printings(self, definitions: tuple[int, ...]) -> Tensor:
        missing = tuple(d for d in definitions if d not in self.printings)
        if missing:
            encoded = self.policy.encode_printings(missing)
            for definition, vector in zip(missing, encoded.unbind(0), strict=True):
                self.printings[definition] = vector
        return torch.stack([self.printings[definition] for definition in definitions])

    @torch.no_grad()
    def forward_distribution(self, obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
        return self.policy.forward_distribution(obs, inference=self)

    @torch.inference_mode()
    def evaluate_rows(self, rows: SceneRows) -> tuple[Tensor, Tensor]:
        inputs = on_device(
            self.policy.prepare(rows, inference=True), self.policy.words.weight.device
        )
        logits, values = self.forward_distribution(inputs)
        return logits.masked_fill(~inputs.legal, -torch.inf), values[:, 0]

    @torch.inference_mode()
    def sample_scene(self, rows: SceneRows, *, deterministic: bool) -> int:
        logits, _ = self.evaluate_rows(rows)
        action = (
            logits.argmax(-1)
            if deterministic
            else torch.distributions.Categorical(logits=logits).sample()
        )
        return int(action.item())
