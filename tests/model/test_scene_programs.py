"""What a target can read from the program containing its instruction."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy, message_weights
from manabot.scene.config import Encoder
from manabot.scene.input import ProgramRanges, SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import AZULA, announce, choices, choose, pay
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
    text = ProgramRanges(encoder)
    whole = text.reference(left)
    assert text.reference(left, (0, len(left))) == whole
    spans = [text.reference(program, (1, 4)) for program in (left, right)]
    short = text.reference(tail[:2])
    table = text.table(model.vocabulary, torch.from_numpy)
    assert bool(table.buckets) == (encoder == "transformer")
    assert (table.gru_gather is None) == (encoder == "transformer")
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


def test_live_target_offers_read_context_from_the_holders_program() -> None:
    env = priority_root((AZULA.name,), AZULA.lands + ("Gray Ogre", "Hill Giant"))
    announce(env, AZULA)
    native = observe(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=1).eval()
    scene = model.prepare(native)
    assert len(scene.actions) == 2
    assert scene.edge_source[scene.offer_edges].tolist() == [native.ask.holder] * 2
    (span,) = scene.edge_span[scene.offer_edges].unique()
    table = scene.programs
    span_tokens = table.pool_tokens[table.pool_rows == span]
    assert len(span_tokens) == native.ask.span.end - native.ask.span.start
    before_span = span_tokens[0] - 1
    holder_rows = scene.node_text[scene.text_node == native.ask.holder]
    assert torch.any(
        (table.pool_tokens == before_span) & torch.isin(table.pool_rows, holder_rows)
    )
    table = table._replace(numbers=table.numbers.detach().requires_grad_())
    states = model.encode_scenes([scene], model.encode_programs(table))[0]
    (grad,) = torch.autograd.grad(
        states.bindings[scene.offer_edges, 0].sum(), table.numbers
    )
    assert grad[before_span] != 0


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
    with torch.no_grad():
        policy.blocks[0].output.weight.zero_()
    scene = policy.prepare(observe(env))
    # Isolate the priority question's committed answer to the pending spell.
    committed = ~scene.edge_offered
    (source,), (target,) = scene.edge_source[committed], scene.edge_target[committed]
    counts = scene.node_count.clone()
    counts[source] = 3
    counts[target] = 2
    programs = policy.encode_programs(scene.programs)

    def copies(n: int) -> SceneInput[torch.Tensor]:
        return replace(
            scene,
            edge_source=scene.edge_source[committed].repeat(n),
            edge_target=scene.edge_target[committed].repeat(n),
            edge_kind=scene.edge_kind[committed].repeat(n),
            edge_span=scene.edge_span[committed].repeat(n),
            edge_label=scene.edge_label[committed].repeat(n),
            edge_literal=scene.edge_literal[committed].repeat(n),
            edge_slot=scene.edge_slot[committed].repeat(n),
            edge_offered=scene.edge_offered[committed].repeat(n),
            offer_edges=scene.offer_edges[:0],
            actions=(),
        )

    weighted, twice, thrice = policy.encode_scenes(
        [replace(copies(1), node_count=counts), copies(2), copies(3)], programs
    )
    torch.testing.assert_close(weighted.nodes[source], twice.nodes[source])
    torch.testing.assert_close(weighted.nodes[target], thrice.nodes[target])
    assert not torch.allclose(weighted.nodes[source], thrice.nodes[source])
    assert not torch.allclose(weighted.nodes[target], twice.nodes[target])


def test_wide_offers_have_their_own_incoming_degree() -> None:
    source = torch.zeros(65, dtype=torch.long)
    target = torch.ones_like(source)
    offered = (torch.arange(len(source)) > 0).long()
    counts = torch.ones(2)
    expected = torch.tensor([1.0] + [0.125] * 64)[:, None]
    torch.testing.assert_close(
        message_weights(target, source, offered, counts), expected
    )
    torch.testing.assert_close(
        message_weights(source, target, offered, counts), expected
    )


def test_priority_pass_self_edge_reaches_the_critic_in_each_block() -> None:
    env = priority_root(("Opt", "Unsummon"), ("Island", "Hill Giant"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=3).eval()
        enable_messages(model)
    # Isolate the message path from the global attention path.
    with torch.no_grad():
        for block in model.blocks:
            block.output.weight.zero_()
    scene = model.prepare(observe(env))
    edge = scene.offer_edges[choices(env).index("Pass priority")]
    assert scene.edge_source[edge] == scene.edge_target[edge] == scene.turn
    literals = scene.edge_literal.clone()
    assert literals[edge] != 0
    literals[edge] = 0
    blank = replace(scene, edge_literal=literals)
    (_, intact), (_, control) = model.forward_many([scene, blank])
    assert not torch.isclose(intact, control)
    for grad in torch.autograd.grad(
        intact - control,
        [
            layer.weight
            for block in model.blocks
            for layer in (block.forward_message, block.reverse_message)
        ],
    ):
        assert grad.count_nonzero()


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
