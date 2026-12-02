"""Score a scalar Scene with one program encoder and one attention sequence.

A target receives the instruction that consumes it. The reverse message
combines that instruction with the target before summing at the spell or
ability, preserving which mode went where even with the same two targets.
"""

import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import from_numpy
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import GameObjectAttention
from manabot.policy.readings import input_width
from manabot.scene.input import SceneInput, prepare, program_vocabulary
from managym._managym import _Scene


class ScenePolicy(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.vocabulary = program_vocabulary()
        self.words = nn.Embedding(len(self.vocabulary.words), width)
        self.cards = nn.Embedding(len(self.vocabulary.cards) + 1, width, padding_idx=0)
        self.number = nn.Linear(1, width, bias=False)
        self.program = nn.GRU(width, width, batch_first=True)
        self.values = nn.ModuleList(
            nn.Linear(sum(map(input_width, readings)), width, bias=False)
            for readings in self.vocabulary.columns.values()
        )
        self.to_target = nn.Linear(2 * width + 1, width)
        self.to_source = nn.Linear(2 * width + 1, width)
        self.about = nn.Linear(width, width, bias=False)
        self.attention = GameObjectAttention(width, heads, ownership=False)
        self.score = nn.Sequential(
            nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.value = nn.Linear(width, 1)

    def prepare(self, scene: _Scene) -> SceneInput[Tensor]:
        device = self.words.weight.device
        return prepare(scene, self.vocabulary, lambda array: from_numpy(array, device))

    def encode_programs(self, scene: SceneInput[Tensor]) -> Tensor:
        tokens = (
            self.words(scene.words)
            + self.number(scene.numbers.unsqueeze(-1))
            + self.cards(scene.word_cards)
        )
        _, programs = packed_gru(self.program, tokens, scene.sizes)
        # A single interned empty program sorts last and has no GRU steps.
        return torch.cat((programs, torch.zeros_like(programs[:1])))

    def encode_rows(self, scene: SceneInput[Tensor], programs: Tensor) -> Tensor:
        rows = self.words(scene.row_kind) + self.cards(scene.row_cards)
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
        programs = self.encode_programs(scene)
        rows = self.encode_rows(scene, programs).unsqueeze(0)
        mask = rows.new_zeros(rows.shape[:2], dtype=torch.bool)
        attended = self.attention(rows, mask, mask)[0]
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
