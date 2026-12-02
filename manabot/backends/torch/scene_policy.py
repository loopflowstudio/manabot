"""Scalar Scene policy for live pooled-mana decisions.

The same GRU reads pool contents, costs and offered units. The two players
and the prompt attend together. A shared scorer reads each spend against the
attended prompt, preserving native offer order.
"""

import torch
from torch import Tensor, nn

from manabot.backends.torch.arrays import from_numpy
from manabot.backends.torch.packed_gru import packed_gru
from manabot.backends.torch.policy import GameObjectAttention
from manabot.scene.input import Scene, SceneInput, prepare, program_vocabulary


class ScenePolicy(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.vocabulary = program_vocabulary()
        self.words = nn.Embedding(len(self.vocabulary), width)
        self.number = nn.Linear(1, width, bias=False)
        self.program = nn.GRU(width, width, batch_first=True)
        self.player = nn.Linear(4, width)
        self.prompt = nn.Parameter(torch.zeros(width))
        self.attention = GameObjectAttention(width, heads, ownership=False)
        self.score = nn.Sequential(
            nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.value = nn.Linear(width, 1)

    def prepare(self, scene: Scene) -> SceneInput[Tensor]:
        device = self.words.weight.device
        return prepare(scene, self.vocabulary, lambda array: from_numpy(array, device))

    def forward(self, scene: SceneInput[Tensor]) -> tuple[Tensor, Tensor]:
        tokens = self.words(scene.words) + self.number(scene.numbers.unsqueeze(-1))
        _, programs = packed_gru(self.program, tokens, scene.sizes)
        players = self.player(scene.players) + programs[scene.pool_rows]
        prompt = self.prompt + programs[scene.cost_row]
        rows = torch.cat((players, prompt.unsqueeze(0))).unsqueeze(0)
        mask = rows.new_zeros(rows.shape[:2], dtype=torch.bool)
        context = self.attention(rows, mask, mask)[0, -1]
        spends = programs[scene.spend_rows].flatten(1)
        logits = self.score(torch.cat((spends, context.expand(len(spends), -1)), dim=1))
        return logits.squeeze(-1), self.value(context).squeeze(-1)
