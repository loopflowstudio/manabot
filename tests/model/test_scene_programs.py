"""What a target can read from the program containing its instruction."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.config import Encoder
from manabot.scene.input import ProgramRanges, SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
from managym._managym import _scene as observe
from tests.fixtures.scene_nodes import enable_messages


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


def test_card_bank_reuses_inference_states_and_refreshes_after_weight_changes() -> None:
    env = priority_root(("Unsummon", "Opt"), ("Island", "Hill Giant"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=1).eval()
    scene = model.prepare(observe(env))

    with (
        torch.no_grad(),
        patch.object(
            model, "encode_program_tokens", wraps=model.encode_program_tokens
        ) as encode,
    ):
        cold = model(scene)
        assert encode.call_count == 2
        torch.testing.assert_close(model(scene), cold)
        assert encode.call_count == 3
        model.transformer[0].linear2.bias[0].add_(2)
        updated = model(scene)
        assert encode.call_count == 5
    assert not torch.allclose(updated[0], cold[0])

    # A gradient-bearing forward must rebuild the bank from the current
    # weights even when inference already populated it.
    differentiated = model(scene)
    torch.testing.assert_close(differentiated, updated, atol=2e-6, rtol=1e-5)
    (gradient,) = torch.autograd.grad(
        differentiated[1], model.transformer[0].linear1.weight
    )
    assert gradient.count_nonzero()


@pytest.mark.parametrize("encoder", ["transformer", "gru"])
def test_batch_shares_printed_text_and_preserves_logits_and_gradients(
    encoder: Encoder,
) -> None:
    model = ScenePolicy(32, 4, depth=3, encoder=encoder).eval()
    for block in model.blocks:
        assert not block.forward_message.weight.count_nonzero()
        assert not block.reverse_message.weight.count_nonzero()
    enable_messages(model)
    env = priority_root(("Unsummon", "Unsummon"), ("Island", "Island", "Hill Giant"))
    before = observe(env)
    choose(env, "(Unsummon)")
    choose(env, "(Hill Giant)")
    pay(env)
    # The active priority question joins the pending spell to Turn.
    # The cast and pass read the same Turn as the reverse message.
    after = observe(env)
    choose(env, "(Unsummon)")
    targeting = observe(env)
    smaller = observe(priority_root(("Forest",), ()))
    assert len(smaller.nodes) != len(after.nodes)
    native = [before, after, targeting, smaller]
    scalar = [model.prepare(scene) for scene in native]
    together = model.prepare_many(native)
    assert together[0].programs is together[1].programs
    assert len(together[0].programs.words) < sum(
        len(scene.programs.words) for scene in scalar
    )
    separate = [model(scene) for scene in scalar]
    batched = model.forward_many(together)
    torch.testing.assert_close(batched, separate, atol=2e-6, rtol=1e-5)

    def derivative(
        outputs: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, ...]:
        objective = torch.stack(
            [
                (logits * torch.arange(1, len(logits) + 1)).sum() + value
                for logits, value in outputs
            ]
        ).sum()
        weights = [model.words.weight]
        for block in model.blocks:
            weights.extend(
                (
                    block.source.weight,
                    block.target.weight,
                    block.binding.weight,
                    block.forward_message.weight,
                    block.reverse_message.weight,
                )
            )
        grads = torch.autograd.grad(objective, weights)
        assert grads[0].count_nonzero()
        assert all(
            any(g.count_nonzero() for g in grads[index::5]) for index in range(1, 6)
        )
        return grads

    torch.testing.assert_close(
        derivative(batched), derivative(separate), atol=2e-6, rtol=1e-5
    )


def test_messages_scale_with_the_sending_endpoints_count() -> None:
    env = priority_root(("Opt",), ("Island",))
    choose(env, "(Opt)")
    pay(env)
    policy = ScenePolicy(32, 4, depth=1).eval()
    enable_messages(policy)
    scene = policy.prepare(observe(env))
    # This priority prompt has one About edge to the pending spell.
    (source,), (target,) = scene.edge_source, scene.edge_target
    counts = scene.node_count.clone()
    counts[source] = 3
    counts[target] = 2
    programs = policy.encode_programs(scene.programs)

    def copies(n: int) -> SceneInput[torch.Tensor]:
        return replace(
            scene,
            edge_source=scene.edge_source.repeat(n),
            edge_target=scene.edge_target.repeat(n),
            edge_kind=scene.edge_kind.repeat(n),
            edge_span=scene.edge_span.repeat(n),
            edge_literal=scene.edge_literal.repeat(n),
            edge_slot=scene.edge_slot.repeat(n),
        )

    weighted, twice, thrice = policy.attend_nodes(
        [replace(scene, node_count=counts), copies(2), copies(3)], programs
    )
    torch.testing.assert_close(weighted[source], twice[source])
    torch.testing.assert_close(weighted[target], thrice[target])
    assert not torch.allclose(weighted[source], thrice[source])
    assert not torch.allclose(weighted[target], twice[target])


@pytest.mark.parametrize(("width", "heads"), [(160, 5), (384, 6)])
def test_scene_trunk_uses_aligned_heads(width: int, heads: int) -> None:
    policy = ScenePolicy(width, depth=1)
    assert policy.blocks[0].heads == heads


def test_mixed_precision_accumulates_projected_features_at_live_nodes() -> None:
    env = priority_root(("Opt",), ("Island",))
    before = observe(env)
    choose(env, "(Opt)")
    pay(env)
    model = ScenePolicy(32, 4, depth=1)
    batch = model.prepare_many([before, observe(env)])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = model.forward_many(batch)
        loss = sum(logits.sum() + value for logits, value in scores)
    (grad,) = torch.autograd.grad(loss, model.blocks[0].reverse_message.weight)
    assert grad.isfinite().all() and grad.count_nonzero()
