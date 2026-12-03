"""Score a batch of Scene graphs with shared program encodings.

Nodes attend within their own game. At every depth, committed and offered
edges exchange messages conditioned on their binding. The actor scores the
offered edges and the critic reads the board, viewer, and turn.
"""

from collections.abc import Sequence
from itertools import accumulate
from typing import NamedTuple, overload

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch.arrays import from_numpy, on_device
from manabot.backends.torch.live_tokens import attend_jagged
from manabot.backends.torch.object_attention import qk_rms_norm
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import ProjectionLayer, layer_init
from manabot.policy.prepare import Prepared
from manabot.policy.readings import input_width
from manabot.scene.config import Encoder, SceneConfig
from manabot.scene.input import (
    PreparedScene,
    Program,
    ProgramRanges,
    ProgramTable,
    SceneInput,
    SceneNodes,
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


class SceneBlock(nn.Module):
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
            layer_init(nn.Linear(width, heads * width)),
            nn.ReLU(),
            layer_init(nn.Linear(heads * width, width)),
        )

    def forward(
        self,
        nodes: Tensor,
        edges: Edges,
        offsets: Tensor,
        lengths: list[int],
        log_count: Tensor,
    ) -> Tensor:
        q, k, v = (
            self.qkv(self.attention_norm(nodes))
            .unflatten(-1, (3, self.heads, -1))
            .unbind(1)
        )
        q, k = qk_rms_norm(q, k, 1.3)
        head_width = v.shape[-1]
        q, k, v = multiplicity_keys(q, k, v, log_count)
        if len(lengths) == 1:
            attention = (
                F.scaled_dot_product_attention(
                    *(part.transpose(0, 1).unsqueeze(0) for part in (q, k, v))
                )
                .squeeze(0)
                .transpose(0, 1)
            )
        elif nodes.device.type == "mps":
            # Jagged SDPA is unavailable on MPS.
            attention = torch.cat(
                [
                    F.scaled_dot_product_attention(
                        a.transpose(0, 1), b.transpose(0, 1), c.transpose(0, 1)
                    ).transpose(0, 1)
                    for a, b, c in zip(
                        q.split(lengths),
                        k.split(lengths),
                        v.split(lengths),
                        strict=True,
                    )
                ]
            )
        else:
            attention = attend_jagged(q, k, v, offsets, max(lengths))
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
        encoder: Encoder = "gru",
        space: SceneSpace | None = None,
    ) -> None:
        super().__init__()
        if heads is None:
            head_width = next(d for d in (64, 32, 16, 8, 4, 1) if width % d == 0)
            heads = width // head_width
        self.config = SceneConfig(width, heads, depth, encoder)
        self.observation_space = space or SceneSpace()
        self.world_binding: dict | None = None
        self.value_semantic = "signed_outcome"
        self.vocabulary = program_vocabulary()
        self.words = nn.Embedding(len(self.vocabulary.words), width)
        self.number = nn.Linear(1, width, bias=False)
        self.gru = (
            None if encoder == "transformer" else nn.GRU(width, width, batch_first=True)
        )
        self.transformer = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, 4, 2 * width, batch_first=True, norm_first=True, dropout=0
            )
            for _ in range(2 if encoder == "transformer" else 0)
        )
        self.register_buffer(
            "frequencies",
            10000 ** (-torch.arange(0, width, 2) / width),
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
        self.blocks = nn.ModuleList(SceneBlock(width, heads) for _ in range(depth))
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
            layer_init(nn.Linear(width, 1)),
        )
        self._bank_signature: tuple[object, ...] = ()
        self._bank_tokens: dict[Program, Tensor] = {}
        self._bank_cards: dict[int, Tensor] = {}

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
        self, scene: SceneRows, *, inference: bool = False
    ) -> PreparedScene[np.ndarray]: ...

    def prepare(
        self, scene: _Scene | SceneRows, *, inference: bool = False
    ) -> SceneInput[Tensor] | PreparedScene[np.ndarray]:
        if isinstance(scene, SceneRows):
            self.check_observation(scene)
            return self.prepare_rows(
                scene, prepare_cards=not inference and torch.is_grad_enabled()
            )
        return self.prepare_many([scene])[0]

    def check_observation(self, rows: SceneRows) -> None:
        if not isinstance(rows, SceneRows):
            raise TypeError("ScenePolicy requires native Scene rows")
        counts = rows.action_counts
        if ((counts < 1) | (counts > rows.action_capacity)).any():
            raise ValueError("Scene offers exceed the admitted action support")

    def prepare_admitted(
        self, rows: SceneRows, *, needs: np.ndarray | None = None
    ) -> PreparedScene[np.ndarray]:
        return self.prepare_rows(rows, prepare_cards=True)

    def prepare_rows(
        self, rows: SceneRows, *, prepare_cards: bool
    ) -> PreparedScene[np.ndarray]:
        return prepare_rows(
            rows,
            self.vocabulary,
            encoder=self.config.encoder,
            prepare_cards=prepare_cards,
        )

    @torch.inference_mode()
    def evaluate_rows(self, rows: SceneRows) -> tuple[Tensor, Tensor]:
        """Score host rows on the model's device and mask unused offer slots."""
        inputs = on_device(self.prepare(rows, inference=True), self.words.weight.device)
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

    def encode_programs(self, table: ProgramTable[Tensor]) -> Tensor:
        pooled = self.pool_programs(table, self.encode_program_tokens(table))
        if table.card_definitions:
            cards = self.encode_card_bank(table)
            pooled = pooled.index_copy(0, table.card_rows, cards.to(pooled.dtype))
        return pooled

    def encode_program_tokens(self, table: ProgramTable[Tensor]) -> Tensor:
        tokens = self.words(table.words) + self.number(table.numbers.unsqueeze(-1))
        states = tokens
        if self.gru is not None:
            if table.gru_gather is not None:
                live, _ = packed_gru(
                    self.gru, tokens[table.gru_gather], table.gru_sizes
                )
                states = tokens.index_copy(0, table.gru_gather, live)
        else:
            for bucket in table.buckets:
                positions = (
                    torch.arange(bucket.gather.shape[1], device=tokens.device)[:, None]
                    * self.frequencies
                )
                position_signal = torch.stack(
                    (positions.sin(), positions.cos()), dim=-1
                ).flatten(1)
                hidden = tokens[bucket.gather] + position_signal
                for layer in self.transformer:
                    hidden = layer(hidden, src_key_padding_mask=bucket.padding)
                states = states.index_copy(
                    0, bucket.destination, hidden.flatten(0, 1)[bucket.live]
                )
        return states

    @staticmethod
    def pool_programs(table: ProgramTable[Tensor], states: Tensor) -> Tensor:
        pooled = states.new_zeros((len(table.divisor), states.shape[-1]))
        return (
            pooled.index_add(0, table.pool_rows, states[table.pool_tokens])
            / table.divisor[:, None]
        )

    def encode_card_bank(self, table: ProgramTable[Tensor]) -> Tensor:
        # The differentiated path rebuilds printed states once per live catalog
        # slice. The collection cache is scoped to the current encoder weights.
        device = self.words.weight.device
        definitions = table.card_definitions
        if torch.is_grad_enabled():
            printed = table.card_batch
            if printed is None:
                printed = prepare_card_batch(
                    definitions,
                    self.vocabulary,
                    lambda a: from_numpy(a, device),
                    self.config.encoder,
                )
            programs = self.encode_programs(printed.programs)
            cards = programs.new_zeros((len(definitions), self.config.width))
            return cards.index_add(0, printed.card, programs[printed.text])
        parameters = (
            self.words.weight,
            self.number.weight,
            self.frequencies,
            *self.transformer.parameters(),
            *(self.gru.parameters() if self.gru is not None else ()),
        )
        cache = not any(p.is_inference() for p in parameters)
        if cache:
            signature = (
                device,
                self.words.weight.dtype,
                self.training,
                torch.is_autocast_enabled(device.type),
                torch.get_autocast_dtype(device.type),
                tuple((id(p), p._version) for p in parameters),
            )
            if signature != self._bank_signature:
                self._bank_signature = signature
                self._bank_tokens.clear()
                self._bank_cards.clear()
        tokens = self._bank_tokens if cache else {}
        cards = self._bank_cards if cache else {}
        missing = [definition for definition in definitions if definition not in cards]
        if missing:
            bank = self.vocabulary.card_bank
            ranges = ProgramRanges(self.config.encoder, self.vocabulary)
            for definition in missing:
                for text in bank[definition]:
                    if text and text not in tokens:
                        ranges.expanded_reference(text, 0, len(text))
            if ranges.programs:
                table = ranges.table(lambda a: from_numpy(a, device))
                states = self.encode_program_tokens(table)
                tokens.update(
                    zip(
                        ranges.programs,
                        states.split(tuple(map(len, ranges.programs))),
                        strict=True,
                    )
                )
            zero = self.words.weight.new_zeros(self.config.width)
            # Pool each distinct program once, even when multiple printings
            # use it. A card can reference the same program more than once.
            embeddings: dict[Program, Tensor] = {(): zero}
            for definition in missing:
                for text in bank[definition]:
                    if text not in embeddings:
                        states = tokens[text]
                        embeddings[text] = (
                            states.sum(0) if len(text) <= 2 else states.mean(0)
                        )
                cards[definition] = torch.stack(
                    [embeddings[text] for text in bank[definition]]
                ).sum(0)
        return torch.stack([cards[definition] for definition in definitions])

    def encode_nodes(self, scene: SceneNodes[Tensor], programs: Tensor) -> Tensor:
        nodes = self.words(scene.node_kind)
        printed = self.printed_norm(programs[scene.printed_text])
        text = nodes.new_zeros(nodes.shape).index_add(
            0, scene.text_node, programs[scene.node_text]
        )
        # Each kind projects only its own columns; attention sees all nodes together.
        columns = torch.cat(
            [
                layer(values)
                for layer, values in zip(self.columns, scene.node_values, strict=True)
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
        return self.score_batch(scenes, table)

    def forward_distribution(self, obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
        if not isinstance(obs, PreparedScene):
            raise TypeError("ScenePolicy requires prepared Scene rows")
        scores = self.score_batch(obs.nodes, obs.programs)
        logits, values = zip(*scores, strict=True)
        padded = torch.nn.utils.rnn.pad_sequence(logits, batch_first=True)
        return F.pad(padded, (0, obs.legal.shape[1] - padded.shape[1])), torch.stack(
            values
        )[:, None]

    def score_batch(
        self, scenes: Sequence[SceneNodes[Tensor]], table: ProgramTable[Tensor]
    ) -> list[tuple[Tensor, Tensor]]:
        programs = self.encode_programs(table)
        encoded = self.encode_scenes(scenes, programs)
        return [
            self.readout(scene, states)
            for scene, states in zip(scenes, encoded, strict=True)
        ]

    def encode_scenes(
        self, scenes: Sequence[SceneNodes[Tensor]], programs: Tensor
    ) -> tuple[EncodedScene, ...]:
        lengths = [len(scene.node_kind) for scene in scenes]
        offsets = list(accumulate(lengths, initial=0))
        nodes = torch.cat([self.encode_nodes(scene, programs) for scene in scenes])
        source = torch.cat(
            [s.edge_source + i for s, i in zip(scenes, offsets[:-1], strict=True)]
        )
        target = torch.cat(
            [s.edge_target + i for s, i in zip(scenes, offsets[:-1], strict=True)]
        )
        roles = self.words(torch.cat([s.edge_kind for s in scenes]))
        texts = programs[torch.cat([s.edge_span for s in scenes])]
        labels = programs[torch.cat([s.edge_label for s in scenes])]
        literals = programs[torch.cat([s.edge_literal for s in scenes])]
        operands = self.operand(torch.cat([s.edge_slot for s in scenes])[:, None])
        offered = torch.cat([s.edge_offered for s in scenes]).long()
        bindings = self.edge_norm(
            roles + texts + labels + literals + operands + self.offered(offered)
        )
        counts = torch.cat([s.node_count for s in scenes])
        edges = Edges(
            source,
            target,
            bindings,
            message_weights(target, source, offered, counts),
            message_weights(source, target, offered, counts),
        )
        boundaries = torch.tensor(offsets, device=nodes.device)
        log_count = counts.log()
        for block in self.blocks:
            nodes = block(nodes, edges, boundaries, lengths, log_count)
        return tuple(
            EncodedScene(*states)
            for states in zip(
                self.norm(nodes).split(lengths),
                bindings.split([len(s.edge_source) for s in scenes]),
                strict=True,
            )
        )

    def readout(
        self, scene: SceneNodes[Tensor], encoded: EncodedScene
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
        pooled = (live * count[:, None]).sum(0) / count.sum()
        value = self.value(
            torch.cat(
                (pooled, encoded.nodes[scene.viewer_player], encoded.nodes[scene.turn])
            )
        )
        return logits.squeeze(-1), value.squeeze(-1)
