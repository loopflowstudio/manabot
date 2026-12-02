"""Score a scalar Scene with one program encoder and one attention sequence.

A target receives the instruction that consumes it. The reverse message
combines that instruction with the target before summing at the spell or
ability, preserving which mode went where even with the same two targets.
"""

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import from_numpy
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import GameObjectAttention
from manabot.policy.readings import input_width
from manabot.scene.input import ProgramTable, SceneInput, prepare, program_vocabulary
from managym._managym import _Scene

type Encoder = Literal["transformer", "gru", "separate-gru"]


class ScenePolicy(nn.Module):
    def __init__(
        self,
        width: int = 160,
        heads: int = 8,
        *,
        depth: int = 8,
        encoder: Encoder = "transformer",
        identity_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocabulary = program_vocabulary()
        self.words = nn.Embedding(len(self.vocabulary.words), width)
        self.cards = nn.Embedding(len(self.vocabulary.cards) + 1, width, padding_idx=0)
        self.number = nn.Linear(1, width, bias=False)
        self.identity_dropout = nn.Dropout(identity_dropout)
        self.encoder = encoder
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
        self.values = nn.ModuleList(
            nn.Linear(sum(map(input_width, readings)), width, bias=False)
            for readings in self.vocabulary.columns.values()
        )
        self.to_target = nn.Linear(2 * width + 1, width)
        self.to_source = nn.Linear(2 * width + 1, width)
        self.about = nn.Linear(width, width, bias=False)
        self.attention = nn.ModuleList(
            GameObjectAttention(width, heads, ownership=False, pre_norm=True)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(
            nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.value = nn.Linear(width, 1)

    def prepare(self, scene: _Scene) -> SceneInput[Tensor]:
        return self.prepare_many([scene])[0]

    def prepare_many(self, scenes: Sequence[_Scene]) -> list[SceneInput[Tensor]]:
        device = self.words.weight.device
        return prepare(
            scenes,
            self.vocabulary,
            lambda array: from_numpy(array, device),
            separate_spans=self.encoder == "separate-gru",
        )

    def card_identity(self, indices: Tensor) -> Tensor:
        cards = self.cards(indices)
        return cards * self.identity_dropout(torch.ones_like(cards[..., :1]))

    def encode_programs(self, table: ProgramTable[Tensor]) -> Tensor:
        tokens = (
            self.words(table.words)
            + self.number(table.numbers.unsqueeze(-1))
            + self.card_identity(table.word_cards)
        )
        states = tokens
        if self.gru is not None:
            if table.gru_sizes:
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
        pooled = tokens.new_zeros((len(table.divisor), tokens.shape[-1]))
        return (
            pooled.index_add(0, table.pool_rows, states[table.pool_tokens])
            / table.divisor[:, None]
        )

    def encode_rows(self, scene: SceneInput[Tensor], programs: Tensor) -> Tensor:
        rows = self.words(scene.row_kind) + self.card_identity(scene.row_cards)
        rows = rows.index_add(0, scene.text_row, programs[scene.row_text])
        # Each kind projects only its own columns; attention sees all rows together.
        projected = torch.cat(
            [
                layer(values)
                for layer, values in zip(self.values, scene.row_values, strict=True)
            ]
        )
        rows = rows.index_add(0, torch.cat(scene.value_rows), projected)
        rows = torch.cat((rows[:-1], rows[-1:] + self.words(scene.prompt_kind)))
        binding = torch.cat(
            (
                programs[scene.arrow_text] + self.words(scene.arrow_role),
                scene.arrow_operand[:, None],
            ),
            dim=1,
        )
        incoming = self.to_target(
            torch.cat((rows[scene.arrow_source], binding), dim=1)
        ).tanh()
        outgoing = self.to_source(
            torch.cat((rows[scene.arrow_target], binding), dim=1)
        ).tanh()
        rows = rows.index_add(0, scene.arrow_target, incoming).index_add(
            0, scene.arrow_source, outgoing
        )
        if scene.about is not None:
            prompt = rows[-1] + self.about(rows[scene.about])
            rows = torch.cat((rows[:-1], prompt.unsqueeze(0)))
        return rows

    def forward(self, scene: SceneInput[Tensor]) -> tuple[Tensor, Tensor]:
        return self.forward_many([scene])[0]

    def forward_many(
        self, scenes: Sequence[SceneInput[Tensor]]
    ) -> list[tuple[Tensor, Tensor]]:
        """Evaluate scenes prepared together, with one differentiable program table per update."""
        table = scenes[0].programs
        if any(scene.programs is not table for scene in scenes):
            raise ValueError("Scene minibatch must be prepared together")
        programs = self.encode_programs(table)
        rows = [self.encode_rows(scene, programs) for scene in scenes]
        counts = [len(group) for group in rows]
        hidden = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor(counts, device=hidden.device)
        mask = torch.arange(hidden.size(1), device=hidden.device) >= lengths[:, None]
        for layer in self.attention:
            hidden = layer(hidden, mask, mask)
        hidden = self.norm(hidden)
        return [
            self.readout(scene, programs, group[:count])
            for scene, group, count in zip(scenes, hidden, counts, strict=True)
        ]

    def readout(
        self, scene: SceneInput[Tensor], programs: Tensor, attended: Tensor
    ) -> tuple[Tensor, Tensor]:
        context = attended[-1]
        empty = context.new_zeros((len(scene.actions), context.shape[0]))
        operands = empty.index_add(
            0,
            scene.operand_offer,
            (self.words(scene.operand_role) + programs[scene.offer_text]).tanh(),
        )
        focus = empty.index_add(0, scene.focus_offer, attended[scene.focus_row])
        logits = self.score(
            torch.cat((operands, focus, context.expand_as(operands)), dim=1)
        )
        return logits.squeeze(-1), self.value(context).squeeze(-1)
