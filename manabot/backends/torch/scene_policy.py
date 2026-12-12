"""Score a batch of Scene graphs with shared program encodings.

Nodes attend within their own game. At every depth, committed and offered
edges exchange messages conditioned on their binding. The actor scores the
offered edges and the critic reads the board, viewer, and turn.
"""

from collections.abc import Sequence
from contextlib import nullcontext
from math import sqrt
from typing import NamedTuple, overload

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch.arrays import from_numpy, on_device, to_numpy
from manabot.backends.torch.compile import compilation_allowed, run_compiled_forward
from manabot.backends.torch.compile_cache import scene_cache_key
from manabot.backends.torch.live_tokens import attend_jagged
from manabot.backends.torch.object_attention import qk_rms_norm
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import ActorCritic, ProjectionLayer, layer_init
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.policy.readings import input_width
from manabot.scene.config import Backbone, Encoder, SceneConfig
from manabot.scene.input import (
    CardBatch,
    JaggedPrograms,
    PreparedScene,
    ProgramTable,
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


class _IndexAdd(torch.autograd.Function):
    """`index_add` that retains only `index` for backward.

    Native `IndexAddBackward0` also keeps the [E,W] float32 source, which its
    unit-alpha gradient never reads.
    """

    @staticmethod
    def forward(ctx, target: Tensor, index: Tensor, source: Tensor) -> Tensor:
        ctx.save_for_backward(index)
        return target.index_add(0, index, source)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None, Tensor]:
        (index,) = ctx.saved_tensors
        return grad, None, grad.index_select(0, index)


def _index_add(target: Tensor, index: Tensor, source: Tensor) -> Tensor:
    # Compiled inference runs without gradients and traces the native op.
    if not torch.is_grad_enabled():
        return target.index_add(0, index, source)
    return _IndexAdd.apply(target, index, source)


class Edges(NamedTuple):
    source: Tensor
    target: Tensor
    binding: Tensor
    forward_weight: Tensor
    reverse_weight: Tensor


class EncodedScene(NamedTuple):
    nodes: Tensor
    bindings: Tensor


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


def _trunk_norm(config: SceneConfig) -> nn.Module:
    if config.uses_swiglu:
        return nn.RMSNorm(config.width, eps=1e-5)
    return nn.LayerNorm(config.width)


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int, output_gain: float) -> None:
        super().__init__()
        self.w_gate = layer_init(nn.Linear(width, hidden, bias=False))
        self.w_up = layer_init(nn.Linear(width, hidden, bias=False))
        self.w_down = layer_init(nn.Linear(hidden, width, bias=False), gain=output_gain)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(tokens)) * self.w_up(tokens))


def _feedforward(config: SceneConfig, hidden: int, output_gain: float) -> nn.Module:
    width = config.width
    if config.uses_swiglu:
        return SwiGLU(width, hidden, output_gain)
    return nn.Sequential(
        layer_init(nn.Linear(width, hidden)),
        nn.ReLU(),
        layer_init(nn.Linear(hidden, width), gain=output_gain),
    )


class SceneAttention(nn.Module):
    """Attention projections shared by both blocks, with checkpoint keys at block scope."""

    def __init__(self, config: SceneConfig, output_gain: float) -> None:
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.attention_norm = _trunk_norm(config)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = layer_init(nn.Linear(width, width), gain=output_gain)
        # Match MultiheadAttention's initialization for the packed Q/K/V map.
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)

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

    def __init__(self, config: SceneConfig) -> None:
        output_gain = 1 / sqrt(2 * config.program_depth)
        super().__init__(config, output_gain)
        self.mlp_norm = _trunk_norm(config)
        self.mlp = _feedforward(config, config.program_feedforward_dim, output_gain)

    def forward(
        self,
        tokens: Tensor,
        offsets: Tensor,
        max_length: int,
        mps_lengths: tuple[int, ...],
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        q, k, v = self.project_qkv(tokens)
        q, k = apply_rope(q, k, cos, sin)
        attention = attend_packed(q, k, v, offsets, max_length, mps_lengths)
        tokens = tokens + self.output(attention.reshape_as(tokens))
        return tokens + self.mlp(self.mlp_norm(tokens))


class SceneBlock(SceneAttention):
    def __init__(self, config: SceneConfig) -> None:
        width = config.width
        output_gain = 1 / sqrt(2 * config.depth)
        super().__init__(config, output_gain)
        self.message_norm = _trunk_norm(config)
        self.source = nn.Linear(width, width, bias=False)
        self.target = nn.Linear(width, width, bias=False)
        self.binding = nn.Linear(width, width)
        self.forward_message = nn.Linear(width, width, bias=False)
        self.reverse_message = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.forward_message.weight)
        nn.init.zeros_(self.reverse_message.weight)
        self.mlp_norm = _trunk_norm(config)
        self.mlp = _feedforward(config, config.feedforward_dim, output_gain)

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
            self.source(state)[edges.source]
            + self.target(state)[edges.target]
            + self.binding(edges.binding)
        )
        incoming = self.forward_message(message) * edges.forward_weight
        outgoing = self.reverse_message(message) * edges.reverse_weight
        nodes = _index_add(nodes, edges.target, incoming.to(nodes.dtype))
        nodes = _index_add(nodes, edges.source, outgoing.to(nodes.dtype))
        return nodes + self.mlp(self.mlp_norm(nodes))


class ScenePolicy(nn.Module):
    normalize_logits = staticmethod(ActorCritic.normalize_logits)

    def __init__(
        self,
        width: int = 160,
        heads: int | None = None,
        *,
        depth: int = 8,
        encoder: Encoder = SceneConfig.encoder,
        card_frames: bool = SceneConfig.card_frames,
        program_depth: int = SceneConfig.program_depth,
        mlp_mult: int | None = SceneConfig.mlp_mult,
        backbone: Backbone = SceneConfig.backbone,
        space: SceneSpace | None = None,
    ) -> None:
        super().__init__()
        # Learner opt-in for compiled program encoding (CUDA BF16 only).
        self._compile_programs = False
        if heads is None:
            head_width = next(d for d in (64, 32, 16, 8, 4, 2, 1) if width % d == 0)
            heads = width // head_width
        self.config = SceneConfig(
            width,
            heads,
            depth,
            encoder=encoder,
            card_frames=card_frames,
            program_depth=program_depth,
            mlp_mult=mlp_mult,
            backbone=backbone,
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
            ProgramBlock(self.config)
            for _ in range(program_depth if encoder == "transformer" else 0)
        )
        self.program_norm = (
            _trunk_norm(self.config) if encoder == "transformer" else None
        )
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
        self.norm = _trunk_norm(self.config)
        activation = nn.SiLU if self.config.uses_swiglu else nn.ReLU
        self.score = nn.Sequential(
            layer_init(nn.Linear(4 * width, width)),
            activation(),
            layer_init(nn.Linear(width, 1), gain=0.01),
        )
        self.value_node = layer_init(nn.Linear(width, width))
        self.value_node_activation = activation()
        self.value = nn.Sequential(
            layer_init(nn.Linear(3 * width, width)),
            activation(),
            layer_init(nn.Linear(width, 1), gain=0.01),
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
        allow_empty_actions: bool = False,
    ) -> PreparedScene[np.ndarray]: ...

    # Scene rows have one layout; a v11 `layout` does not apply to them.
    def prepare(
        self,
        scene: _Scene | SceneRows,
        *,
        inference: bool = False,
        layout: InferenceLayout | None = None,
        allow_empty_actions: bool = False,
    ) -> SceneInput[Tensor] | PreparedScene[np.ndarray]:
        if isinstance(scene, SceneRows):
            return prepare_rows(
                scene,
                self.vocabulary,
                encoder=self.config.encoder,
                prepare_cards=not inference,
                allow_empty_actions=allow_empty_actions,
            )
        return self.prepare_many([scene])[0]

    @torch.no_grad()
    def evaluate(
        self, batch: PreparedScene[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one admitted Scene batch without gradients and return host arrays."""
        inputs = on_device(batch, self.words.weight.device)
        logits, values = self.forward_distribution(inputs)
        logits = logits.masked_fill(~inputs.legal, -1e8)
        return to_numpy(logits), to_numpy(values[:, 0])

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
        self, table: ProgramTable[Tensor], inference: "SceneInference | None" = None
    ) -> Tensor:
        compiled = inference is not None and inference.compiled
        pooled = self.pool_programs(
            table, self.encode_program_tokens(table, compiled=compiled)
        )
        if table.card_definitions:
            cards = (
                self.encode_card_rules(table.card_definitions, batch=table.card_batch)
                if inference is None
                else inference.encode_card_rules(table.card_definitions)
            )
            pooled = pooled.index_copy(0, table.card_rows, cards.to(pooled.dtype))
        return pooled

    def encode_program_tokens(
        self, table: ProgramTable[Tensor], *, compiled: bool = False
    ) -> Tensor:
        schedule = table.schedule
        if isinstance(schedule, JaggedPrograms):
            if (
                (compiled or self._compile_programs)
                and table.words.is_cuda
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and compilation_allowed()
            ):
                return self._run_compiled_program_tokens(table, schedule)
            return self._encode_jagged_program_tokens(
                table.words,
                table.numbers,
                schedule.gather,
                schedule.offsets,
                schedule.positions,
                max(schedule.lengths),
                schedule.lengths if table.words.device.type == "mps" else (),
            )
        numbers = table.numbers.to(self.number.weight.dtype)
        tokens = self.words(table.words) + self.number(numbers.unsqueeze(-1))
        if schedule is None:
            return tokens
        assert self.gru is not None
        hidden, _ = packed_gru(self.gru, tokens[schedule.gather], schedule.sizes)
        return tokens.index_copy(0, schedule.gather, hidden)

    def _encode_jagged_program_tokens(
        self,
        words: Tensor,
        numbers: Tensor,
        gather: Tensor,
        offsets: Tensor,
        positions: Tensor,
        max_length: int,
        mps_lengths: tuple[int, ...] = (),
    ) -> Tensor:
        """Contextualize long programs from tensors and one host length (compilable)."""
        assert self.program_norm is not None
        numbers = numbers.to(self.number.weight.dtype)
        tokens = self.words(words) + self.number(numbers.unsqueeze(-1))
        hidden = tokens[gather]
        angles = positions[:, None].float() * self.rope_frequencies
        cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
        for layer in self.transformer:
            hidden = layer(hidden, offsets, max_length, mps_lengths, cos, sin)
        hidden = self.program_norm(hidden).to(tokens.dtype)
        return tokens.index_copy(0, gather, hidden)

    def _run_compiled_program_tokens(
        self, table: ProgramTable[Tensor], schedule: JaggedPrograms[Tensor]
    ) -> Tensor:
        grad_enabled = torch.is_grad_enabled()
        return run_compiled_forward(
            self,
            ScenePolicy._encode_jagged_program_tokens,
            table.words,
            table.numbers,
            schedule.gather,
            schedule.offsets,
            schedule.positions,
            max(schedule.lengths),
            device=table.words.device,
            grad_enabled=grad_enabled,
            make_key=lambda: scene_cache_key(self, table.words.device),
        )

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

    def encode_card_rules(
        self,
        definitions: tuple[int, ...],
        *,
        batch: CardBatch[Tensor] | None = None,
        compiled: bool = False,
    ) -> Tensor:
        """Encode distinct card-rules programs in one batch.

        Changing which cards share a batch can change floating-point rounding.
        """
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
            batch.programs,
            self.encode_program_tokens(batch.programs, compiled=compiled),
        )
        cards = programs.new_zeros((len(definitions), self.config.width))
        return cards.index_add(0, batch.card_slots, programs[batch.program_rows])

    def encode_nodes(self, scene: SceneGraph[Tensor], programs: Tensor) -> Tensor:
        nodes = self.words(scene.node_kind)
        cards = self.printed_norm(programs[scene.node_card])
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
        return (nodes + cards + self.text_norm(text)).index_add(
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
        logits, values = self.score_batch(obs.graph, obs.programs, inference)
        scores = logits.new_zeros(obs.legal.numel()).index_copy(
            0, obs.offer_slots, logits
        )
        return scores.view_as(obs.legal), values[:, None]

    def score_batch(
        self,
        scene: SceneBatch[Tensor],
        table: ProgramTable[Tensor],
        inference: "SceneInference | None" = None,
    ) -> tuple[Tensor, Tensor]:
        programs = self.encode_programs(table, inference)
        max_nodes = max(scene.node_lengths)
        if (
            inference is not None
            and inference.compiled
            and programs.is_cuda
            and compilation_allowed()
        ):
            return inference.score_board(scene, programs, max_nodes)
        return self._score_board(scene, programs, max_nodes)

    def _score_board(
        self,
        scene: SceneBatch[Tensor],
        programs: Tensor,
        max_nodes: int,
    ) -> tuple[Tensor, Tensor]:
        # CUDA traces tensor shapes and packed offsets, never Python row lengths.
        encoded = self.encode_batch(scene, programs, max_nodes)
        return self.readout(scene, encoded)

    def pack_inputs(self, scenes: Sequence[SceneInput[Tensor]]) -> SceneBatch[Tensor]:
        device = self.words.weight.device
        return pack_nodes(scenes, torch.cat, lambda array: from_numpy(array, device))

    def encode_scenes(
        self, scenes: Sequence[SceneInput[Tensor]], programs: Tensor
    ) -> tuple[EncodedScene, ...]:
        """Return per-game states for probes that inspect or blank exact spans."""
        batch = self.pack_inputs(scenes)
        nodes, bindings = self.encode_batch(batch, programs, max(batch.node_lengths))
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
        mps_lengths = scene.node_lengths if nodes.device.type == "mps" else ()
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
        live = self.value_node_activation(self.value_node(encoded.nodes)).float()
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
        # Keep the final MLP in FP32 so BF16 rounding here cannot amplify
        # differences between card-rules batches in the rollout targets.
        with torch.autocast(value_input.device.type, enabled=False):
            value = self.value(value_input)
        return logits.squeeze(-1), value.squeeze(-1)


class SceneInference:
    """Own detached card-rules vectors for one fixed policy, device and precision."""

    def __init__(self, policy: ScenePolicy, *, compiled: bool = False) -> None:
        self.policy = policy
        self.compiled = compiled
        self.card_vectors: dict[int, Tensor] = {}

    def close(self) -> None:
        self.card_vectors.clear()

    def score_board(
        self, scene: SceneBatch[Tensor], programs: Tensor, max_nodes: int
    ) -> tuple[Tensor, Tensor]:
        from torch._dynamo.decorators import mark_unbacked

        # A kind may have no rows, one row, or many. Its features and scatter
        # destinations share a runtime size so Dynamo needn't specialize 0/1.
        for kind, (values, nodes) in enumerate(
            zip(scene.node_values, scene.value_nodes, strict=True)
        ):
            rows = f"scene_column_rows_{kind}"
            mark_unbacked(values, 0, shape_id=rows)
            mark_unbacked(nodes, 0, shape_id=rows)
        return run_compiled_forward(
            self.policy,
            ScenePolicy._score_board,
            scene,
            programs,
            max_nodes,
            device=programs.device,
            grad_enabled=False,
            make_key=lambda: scene_cache_key(self.policy, programs.device),
        )

    @torch.no_grad()
    def encode_card_rules(self, definitions: tuple[int, ...]) -> Tensor:
        if not definitions:
            return self.policy.words.weight.new_zeros((0, self.policy.config.width))
        missing = tuple(
            dict.fromkeys(d for d in definitions if d not in self.card_vectors)
        )
        if missing:
            encoded = self.policy.encode_card_rules(missing, compiled=self.compiled)
            self.card_vectors.update(zip(missing, encoded.unbind(), strict=True))
        return torch.stack(
            [self.card_vectors[definition] for definition in definitions]
        )

    @torch.no_grad()
    def forward_distribution(self, obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
        return self.policy.forward_distribution(obs, inference=self)

    @torch.inference_mode()
    def evaluate_rows(self, rows: SceneRows) -> tuple[np.ndarray, np.ndarray]:
        inputs = on_device(
            self.policy.prepare(rows, inference=True), self.policy.words.weight.device
        )
        logits, values = self.forward_distribution(inputs)
        logits = logits.float().masked_fill(~inputs.legal, -torch.inf)
        return to_numpy(logits), to_numpy(values[:, 0].float())

    @torch.inference_mode()
    def sample_scene(self, rows: SceneRows, *, deterministic: bool) -> int:
        # Sample on the policy's device, so its generator drives the draw.
        logits = torch.from_numpy(self.evaluate_rows(rows)[0]).to(
            self.policy.words.weight.device
        )
        action = (
            logits.argmax(-1)
            if deterministic
            else torch.distributions.Categorical(logits=logits).sample()
        )
        return int(action.item())


def fixed_inference(
    policy: ScenePolicy, device: torch.device, precision: str
) -> SceneInference:
    """Open training inference, compiled where CUDA BF16 forwards allow it."""
    compiled = device.type == "cuda" and precision == "bf16" and compilation_allowed()
    return SceneInference(policy, compiled=compiled)
