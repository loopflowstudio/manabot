"""Read the scalar Scene's declared columns in directed game positions."""

import torch
from torch import Tensor, nn

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
import managym
from managym._managym import _Scene


def word(group: str, name: str) -> tuple[int, int]:
    return TOKEN_KINDS["variant"], managym.catalog_token_value(
        f"Scene::{group}::{name}"
    )


def columns(scene: _Scene, index: int) -> dict[str, int]:
    row = scene.rows[index]
    schema = dict(scene.columns())[row.kind]
    return dict(zip((field[0] for field in schema), row.values, strict=True))


def printing(names: dict[int, str], scene: _Scene, row: int) -> str:
    definition = scene.rows[row].definition
    assert definition is not None
    return names[definition]


def resolve(env: managym.Env) -> None:
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")


def read_priority(
    policy: ScenePolicy, position: SceneInput[Tensor], pending: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Check both heads' gradients through this occurrence before attention."""
    inputs: list[Tensor] = []
    prompts: list[Tensor] = []

    def capture_input(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        inputs.append(args[0])

    def capture_prompt(
        module: nn.Module, args: tuple[Tensor, ...], output: Tensor
    ) -> None:
        prompts.append(output[0, -1].detach())

    with (
        policy.attention[0].register_forward_pre_hook(capture_input),
        policy.norm.register_forward_hook(capture_prompt),
    ):
        logits, value = policy(position)
    counter_minus_pass = logits[0] - logits[1]
    for head in (counter_minus_pass, value):
        (gradient,) = torch.autograd.grad(
            head, inputs[0], retain_graph=head is counter_minus_pass
        )
        assert gradient[0, pending].norm() > 0
    return prompts[0], counter_minus_pass.detach(), value.detach()
