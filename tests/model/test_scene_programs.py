"""What a target can read from the program containing its instruction."""

import pytest
import torch

from manabot.backends.torch.scene_policy import Encoder, ScenePolicy
from manabot.scene.input import ProgramRanges
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
from managym._managym import _scene as observe


@pytest.mark.parametrize("encoder", ["transformer", "gru", "separate-gru"])
def test_span_reads_the_preceding_context_only_in_contextual_encoders(
    encoder: Encoder,
) -> None:
    torch.manual_seed(609)
    model = ScenePolicy(32, 4, depth=3, encoder=encoder).eval()
    kind = TOKEN_KINDS["integer"]
    tail = ((kind, 2), (kind, 3), (kind, 4))
    left, right = ((kind, 1), *tail), ((kind, -1), *tail)
    text = ProgramRanges(encoder == "separate-gru")
    whole = text.reference(left)
    assert text.reference(left, (0, len(left))) == whole
    spans = [text.reference(program, (1, 4)) for program in (left, right)]
    short = text.reference(tail[:2])
    table = text.table(model.vocabulary, torch.from_numpy)
    result = model.encode_programs(table)
    if encoder == "separate-gru":
        assert spans[0] == spans[1]
    else:
        assert not torch.allclose(result[spans[0]], result[spans[1]])
        # The first word is outside the span but influences the pooled state.
        table = table._replace(numbers=table.numbers.detach().requires_grad_())
        (grad,) = torch.autograd.grad(
            model.encode_programs(table)[spans[0]].sum(), table.numbers
        )
        assert grad[0] != 0
    tokens = model.words(table.words) + model.number(table.numbers[:, None])
    selected = table.pool_tokens[table.pool_rows == short]
    torch.testing.assert_close(result[short], tokens[selected].sum(0))
    assert torch.count_nonzero(result[0]) == 0


def test_identity_dropout_removes_whole_lookups_only_while_training() -> None:
    model = ScenePolicy(32, 4, depth=3)
    indices = torch.ones(64, dtype=torch.long)
    full = model.cards(indices)
    torch.manual_seed(609)
    masked = model.card_identity(indices)
    kept = (masked == 2 * full).all(1)
    removed = (masked == 0).all(1)
    assert kept.any() and removed.any() and (kept | removed).all()
    torch.testing.assert_close(model.eval().card_identity(indices), full)


@pytest.mark.parametrize("encoder", ["transformer", "gru"])
def test_batch_shares_printed_text_and_preserves_logits_and_gradients(
    encoder: Encoder,
) -> None:
    model = ScenePolicy(32, 4, depth=3, encoder=encoder).eval()
    env = priority_root(("Opt", "Consider"), ("Island", "Island"))
    before = observe(env)
    choose(env, "(Opt)")
    pay(env)
    after = observe(env)
    scalar = [model.prepare(native) for native in (before, after)]
    together = model.prepare_many([before, after])
    assert together[0].programs is together[1].programs
    assert len(together[0].programs.words) < sum(
        len(scene.programs.words) for scene in scalar
    )
    separate = [model(scene) for scene in scalar]
    batched = model.forward_many(together)
    torch.testing.assert_close(batched, separate, atol=2e-6, rtol=1e-5)

    def derivative(outputs: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        objective = torch.stack(
            [logits.sum() + value for logits, value in outputs]
        ).sum()
        return torch.autograd.grad(objective, model.words.weight)[0]

    torch.testing.assert_close(
        derivative(batched), derivative(separate), atol=2e-6, rtol=1e-5
    )
