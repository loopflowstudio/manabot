"""What a target can read from the program containing its instruction."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.scene_policy import ScenePolicy, message_weights
from manabot.policy.readings import input_width
from manabot.scene.config import Encoder
from manabot.scene.input import (
    JaggedPrograms,
    RecurrentPrograms,
    SceneInput,
    prepare,
)
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import AZULA, announce, choices, choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from tests.fixtures.scene_nodes import (
    columns,
    enable_messages,
    focused_target,
    offer_edges,
    replace_packed,
    tokens_in_program,
)
from tests.model.scene_reference import ProgramRanges, reference_catalog


@pytest.mark.parametrize("encoder", ["transformer", "gru", "separate-gru"])
def test_span_reads_the_preceding_context_only_in_contextual_encoders(
    encoder: Encoder,
) -> None:
    torch.manual_seed(609)
    model = ScenePolicy(32, 4, depth=3, encoder=encoder).eval()
    kind = TOKEN_KINDS["integer"]
    tail = ((kind, 2), (kind, 3), (kind, 4))
    left, right = ((kind, 1), *tail), ((kind, -1), *tail)
    text = ProgramRanges(encoder, model.vocabulary.catalog)
    whole = text.reference(left)
    assert text.reference(left, (0, len(left))) == whole
    spans = [text.reference(program, (1, 4)) for program in (left, right)]
    short = text.reference(tail[:2])
    table = text.table(torch.from_numpy)
    assert isinstance(
        table.schedule,
        JaggedPrograms if encoder == "transformer" else RecurrentPrograms,
    )
    result = model.encode_programs(table)
    if encoder == "separate-gru":
        assert spans[0] == spans[1]
    else:
        assert not torch.allclose(result[spans[0]], result[spans[1]])
        # The first word is outside the span but influences the pooled state.
        table = table._replace(numbers=table.numbers.detach().requires_grad_())
        (grad,) = torch.autograd.grad(
            model.encode_programs(table)[spans[0], 0], table.numbers
        )
        assert grad[0] != 0
    tokens = model.words(table.words) + model.number(table.numbers[:, None])
    selected = tokens_in_program(table, short)
    torch.testing.assert_close(result[short], tokens[selected].sum(0))
    assert torch.count_nonzero(result[0]) == 0


def test_transformer_packs_long_programs_with_independent_rotary_positions() -> None:
    torch.manual_seed(609)
    model = ScenePolicy(30, 5, depth=0, encoder="transformer")
    kind = TOKEN_KINDS["integer"]
    program = tuple((kind, n) for n in (1, -2, 3, 4))
    neighbor = tuple((kind, n) for n in (5, 6, 7))
    reordered = (program[1], program[0], *program[2:])
    text = ProgramRanges("transformer", model.vocabulary.catalog)
    first = text.reference(program)
    text.reference(((kind, -3),))
    text.reference(neighbor)
    swapped = text.reference(reordered)
    table = text.table(torch.from_numpy)
    jagged = table.schedule
    assert isinstance(jagged, JaggedPrograms)
    assert jagged.lengths == (4, 3, 4)
    assert jagged.gather.tolist() == [*range(4), *range(5, 12)]
    assert jagged.offsets.tolist() == [0, 4, 7, 11]
    assert jagged.positions.tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3]
    assert [layer.heads for layer in model.transformer] == [5, 5]

    singleton = ProgramRanges("transformer", model.vocabulary.catalog)
    only = singleton.reference(program)
    pooled = model.encode_programs(table)
    torch.testing.assert_close(
        pooled[first], model.encode_programs(singleton.table(torch.from_numpy))[only]
    )
    assert not torch.allclose(pooled[first], pooled[swapped], atol=1e-5, rtol=0)
    with (
        patch.object(model.words, "forward", wraps=model.words.forward) as words,
        patch.object(model.number, "forward", wraps=model.number.forward) as number,
    ):
        states = model.encode_program_tokens(table, compiled=True)[jagged.gather]
        words.assert_called_once()
        number.assert_called_once()
    torch.testing.assert_close(
        states.mean(-1), torch.zeros(len(states)), atol=1e-6, rtol=0
    )

    shorts = ProgramRanges("transformer", model.vocabulary.catalog)
    shorts.reference(program[:2])
    table = shorts.table(torch.from_numpy)
    assert table.schedule is None
    torch.testing.assert_close(
        model.encode_program_tokens(table),
        model.words(table.words) + model.number(table.numbers[:, None]),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_live_target_offers_read_context_from_the_holders_program(
    encoder: Encoder,
) -> None:
    env = priority_root((AZULA.name,), AZULA.lands + ("Gray Ogre", "Hill Giant"))
    announce(env, AZULA)
    native = observe(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=1, encoder=encoder).eval()
    scene = model.prepare(native)
    assert len(scene.actions) == 2
    assert scene.edge_source[scene.offer_edges].tolist() == [native.ask.holder] * 2
    (span,) = scene.edge_span[scene.offer_edges].unique()
    table = scene.programs
    span_tokens = tokens_in_program(table, int(span))
    assert len(span_tokens) == native.ask.span.end - native.ask.span.start
    before_span = span_tokens[0] - 1
    holder_rows = scene.node_text[scene.text_node == native.ask.holder]
    assert any(
        before_span in tokens_in_program(table, row) for row in holder_rows.tolist()
    )
    table = table._replace(numbers=table.numbers.detach().requires_grad_())
    states = model.encode_scenes([scene], model.encode_programs(table))[0]
    (grad,) = torch.autograd.grad(
        states.bindings[scene.offer_edges, 0].sum(), table.numbers
    )
    assert grad[before_span] != 0


def test_program_pooling_preserves_empty_and_overlapping_rows() -> None:
    model = ScenePolicy(16, 2, depth=1)
    text = ProgramRanges("gru", model.vocabulary.catalog)
    kind = TOKEN_KINDS["integer"]
    program = tuple((kind, number) for number in (1, 2, 3, 4))
    whole = text.reference(program)
    card = text.card_row(0)
    span = text.reference(program, (1, 3))
    short = text.reference(program[:2])
    table = text.table(torch.from_numpy)
    states = torch.tensor(
        [[2.0], [4.0], [8.0], [10.0], [16.0], [32.0]], requires_grad=True
    )
    pooled = model.pool_programs(table, states)
    torch.testing.assert_close(
        pooled[[0, whole, card, span, short], 0],
        torch.tensor([0.0, 6.0, 0.0, 6.0, 48.0]),
    )
    (gradient,) = torch.autograd.grad(pooled.sum(), states)
    torch.testing.assert_close(
        gradient[:, 0], torch.tensor([0.25, 0.75, 0.75, 0.25, 1.0, 1.0])
    )


def test_program_pooling_preserves_cpu_scores_and_gradients() -> None:
    model = ScenePolicy(16, 2, depth=1)
    text = ProgramRanges("gru", model.vocabulary.catalog)
    kind = TOKEN_KINDS["integer"]
    program = tuple((kind, number) for number in range(20))
    whole = text.reference(program)
    text.card_row(0)
    first = text.reference(program, (2, 17))
    second = text.reference(program, (5, 14))
    short = text.reference(program[:2])
    table = text.table(torch.from_numpy)
    generator = torch.Generator().manual_seed(609)
    states = torch.randn(22, 16, generator=generator, requires_grad=True)
    targets = torch.randn(len(table.divisor), 16, generator=generator)
    rows = torch.tensor([whole] * 20 + [first] * 15 + [second] * 9 + [short] * 2)
    scatter = (
        states.new_zeros(targets.shape).index_add(0, rows, states[table.pool_tokens])
        / table.divisor[:, None]
    )
    pooled = model.pool_programs(table, states)
    torch.testing.assert_close(pooled, scatter, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(pooled, states, grad_outputs=targets),
        torch.autograd.grad(scatter, states, grad_outputs=targets),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_definition_references_use_card_rules_in_contextual_spans(
    encoder: Encoder,
) -> None:
    model = ScenePolicy(32, 4, depth=1, encoder=encoder)
    catalog = reference_catalog(model.vocabulary.catalog)
    hare = managym.catalog_tokens()["registry_names"].index("Hare Apparent")
    hare_reference = (TOKEN_KINDS["definition_ref"], hare)
    marker = (hare_reference[0], 0)
    expanded_hare = catalog.expand_word(hare_reference)
    assert hare_reference in {
        word for text in catalog.card_rules[hare] for word in text
    }
    assert expanded_hare.count(marker) == 1 and len(expanded_hare) > 2
    assert all(kind != marker[0] or value == 0 for kind, value in expanded_hare)

    # Exercise a card reference introduced by a runtime instruction, with an
    # unrelated catalog row inserted before it and its reference remapped.
    body = tuple((TOKEN_KINDS["integer"], n) for n in (2, 3, 4))
    prefix, suffix = (TOKEN_KINDS["integer"], 1), (TOKEN_KINDS["integer"], 5)
    results = []
    for definitions in (((body,),), (((suffix,),), (body,))):
        current = replace(catalog, card_rules=definitions)
        ranges = ProgramRanges(encoder, current)
        runtime = (prefix, (marker[0], len(definitions) - 1), suffix)
        referenced = ranges.reference(runtime, (1, 2))
        assert referenced == ranges.reference((prefix, *body, suffix), (1, 4))
        assert ranges.reference(runtime, (2, 3)) == ranges.reference(
            (prefix, *body, suffix), (4, 5)
        )
        table = ranges.table(torch.from_numpy)
        results.append(model.encode_programs(table)[referenced])
        (gradient,) = torch.autograd.grad(results[-1][0], model.number.weight)
        assert gradient.count_nonzero()
    torch.testing.assert_close(*results, atol=0, rtol=0)


def test_node_normalization_keeps_card_rules_live_text_and_columns_separate() -> None:
    env = priority_root(("Opt",), ("Island", "Hill Giant"))
    policy = ScenePolicy(32, 4, depth=1)
    scene = policy.prepare(observe(env))
    programs = policy.encode_programs(scene.programs)
    empty = replace(scene, node_text=scene.node_text[:0], text_node=scene.text_node[:0])
    references = scene.node_card[scene.node_card != 0].unique()[:2]
    one = replace(
        empty,
        node_text=references[:1],
        text_node=torch.tensor([scene.turn]),
    )
    many = replace(
        one, node_text=references, text_node=one.text_node.repeat(len(references))
    )

    def text_stream(scene: SceneInput[torch.Tensor]) -> torch.Tensor:
        text = programs.new_zeros((len(scene.node_kind), programs.shape[-1]))
        return policy.text_norm(
            text.index_add(0, scene.text_node, programs[scene.node_text])
        )

    baseline = policy.encode_nodes(empty, programs)
    assert not text_stream(empty).count_nonzero()
    assert not torch.allclose(text_stream(one), text_stream(many))
    for supplied in (one, many):
        torch.testing.assert_close(
            policy.encode_nodes(supplied, programs) - baseline,
            text_stream(supplied),
            atol=5e-7,
            rtol=1e-5,
        )
    no_cards = replace(empty, node_card=torch.zeros_like(scene.node_card))
    torch.testing.assert_close(
        baseline - policy.encode_nodes(no_cards, programs),
        policy.printed_norm(programs[scene.node_card]),
        atol=5e-7,
        rtol=1e-5,
    )


@torch.no_grad()
def test_owner_and_controller_columns_reach_the_scorer() -> None:
    env = priority_root(
        ("Unsummon",), ("Island", "Hill Giant"), opponent=("Gray Ogre",)
    )
    choose(env, "(Unsummon)")
    native = observe(env)
    flags = ("viewer_owns", "viewer_controls")
    offer = next(
        edge
        for edge in offer_edges(native)
        if all(columns(native, focused_target(edge))[flag] == 0 for flag in flags)
    )
    target = focused_target(offer)
    packed = PackedScenes.from_scenes([native])
    node = packed.nodes[target]
    model = ScenePolicy(16, 2, depth=0, encoder="gru").eval()
    kind = native.nodes[target].kind
    readings = model.vocabulary.columns[kind]
    projection = model.columns[list(model.vocabulary.columns).index(kind)].projection

    # Route one flag at a time through channel 0. The actor reads the offered
    # target's channel and the critic reads its contribution to the board mean.
    for parameter in model.parameters():
        parameter.zero_()
    model.column_norm.weight.fill_(1)
    model.norm.weight.fill_(1)
    projection[2].weight[0, 0] = 1
    model.score[0].weight[0, model.config.width] = 1
    model.score[2].weight[0, 0] = 1
    model.value_node.weight[0, 0] = 1
    model.value[0].weight[0, 0] = 1
    model.value[2].weight[0, 0] = 1

    names = list(columns(native, target))
    for flag in flags:
        column = names.index(flag)
        feature = sum(map(input_width, readings[:column]))
        projection[0].weight.zero_()
        projection[0].weight[0, feature] = 1
        values = packed.values.copy()
        values[node["value_start"] + column] = 1
        changed = replace_packed(packed, values=values)
        base, alternative = model.prepare_many([packed.row(0), changed.row(0)])
        (logits, value), (new_logits, new_value) = model.forward_many(
            [base, alternative]
        )
        assert new_logits[offer.offered] > logits[offer.offered], flag
        assert new_value > value, flag


def test_card_rules_encode_once_per_forward_and_cache_at_fixed_weights() -> None:
    env = priority_root(("Unsummon", "Opt"), ("Island", "Hill Giant"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=1, encoder="transformer").eval()
    rows = SceneRows.from_scene(observe(env), 64)
    inputs = on_device(model.prepare(rows, inference=True), "cpu")
    assert inputs.programs.card_batch is None
    definitions = inputs.programs.card_definitions
    assert len(definitions) > 1

    with (
        closing(model.scene_inference()) as inference,
        patch.object(
            model, "encode_card_rules", wraps=model.encode_card_rules
        ) as encode,
        patch.object(
            model, "encode_program_tokens", wraps=model.encode_program_tokens
        ) as encode_tokens,
    ):
        cold = inference.evaluate_rows(rows)
        encode.assert_called_once_with(definitions, compiled=False)
        # One call for runtime programs, one for all card rules.
        assert encode_tokens.call_count == 2
        encode.reset_mock()
        encode_tokens.reset_mock()
        torch.testing.assert_close(inference.evaluate_rows(rows), cold)
        encode.assert_not_called()
        assert encode_tokens.call_count == 1

    admitted = on_device(model.prepare_admitted(rows), "cpu")
    assert admitted.programs.card_batch is not None

    with torch.no_grad():
        model.transformer[0].mlp[2].bias[0].add_(2)
        with patch.object(
            model, "encode_program_tokens", wraps=model.encode_program_tokens
        ) as encode_tokens:
            updated = model.forward_distribution(inputs)
            assert encode_tokens.call_count == 2
    assert not torch.allclose(
        updated[0][inputs.legal], torch.from_numpy(cold[0])[inputs.legal]
    )

    with (
        patch.object(
            model, "encode_program_tokens", wraps=model.encode_program_tokens
        ) as encode_tokens,
        patch("manabot.backends.torch.scene_policy.prepare_card_batch") as repack,
    ):
        differentiated = model.forward_distribution(admitted)
        assert encode_tokens.call_count == 2
        assert (
            encode_tokens.call_args_list[1].args[0]
            is admitted.programs.card_batch.programs
        )
        repack.assert_not_called()
    torch.testing.assert_close(differentiated, updated, atol=1e-6, rtol=0)
    (gradient,) = torch.autograd.grad(
        differentiated[1], model.transformer[0].mlp[0].weight
    )
    assert gradient.count_nonzero()


def test_card_rules_handle_empty_and_repeated_definitions() -> None:
    model = ScenePolicy(16, 2, depth=1)
    first, second = (
        managym.catalog_tokens()["registry_names"].index(name)
        for name in ("Opt", "Unsummon")
    )
    definitions = (first, second, first)
    assert model.encode_card_rules(()).shape == (0, model.config.width)
    expected = model.encode_card_rules(definitions)
    torch.testing.assert_close(expected[0], expected[2], atol=0, rtol=0)

    with (
        closing(model.scene_inference()) as inference,
        patch.object(
            model, "encode_card_rules", wraps=model.encode_card_rules
        ) as encode,
    ):
        assert inference.encode_card_rules(()).shape == (0, model.config.width)
        encode.assert_not_called()
        actual = inference.encode_card_rules(definitions)
        encode.assert_called_once_with((first, second), compiled=False)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("encoder", ["transformer", "gru"])
def test_batch_shares_card_rules_and_preserves_logits_and_gradients(
    encoder: Encoder,
) -> None:
    # Scalar and batched kernels accumulate in different orders. Use float64
    # to keep float32 roundoff from overwhelming the gradient comparison.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4, depth=3, encoder=encoder).eval()
        for block in model.blocks:
            assert not block.forward_message.weight.count_nonzero()
            assert not block.reverse_message.weight.count_nonzero()
        enable_messages(model)
    model.double()

    def tensor(array: np.ndarray) -> torch.Tensor:
        value = torch.from_numpy(array)
        return value.double() if value.is_floating_point() else value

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
    scalar = [
        prepare([scene], model.vocabulary, tensor, encoder=encoder)[0]
        for scene in native
    ]
    together = prepare(native, model.vocabulary, tensor, encoder=encoder)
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
        message_weights = []
        for block in model.blocks:
            message_weights.extend(
                (
                    block.source.weight,
                    block.target.weight,
                    block.binding.weight,
                    block.forward_message.weight,
                    block.reverse_message.weight,
                )
            )
        encoder_weight = (
            model.transformer[0].qkv.weight
            if model.gru is None
            else model.gru.weight_ih_l0
        )
        *messages, embedding, program = torch.autograd.grad(
            objective, [*message_weights, model.words.weight, encoder_weight]
        )
        assert embedding.count_nonzero() and program.count_nonzero()
        assert all(
            any(g.count_nonzero() for g in messages[index::5]) for index in range(5)
        )
        return (*messages, embedding, program)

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


def test_vocabulary_survives_copy_and_pickle_after_binding():
    from copy import deepcopy
    import pickle

    from manabot.scene.input import program_vocabulary

    vocabulary = program_vocabulary()
    vocabulary.preparer  # populate the cached Rust handles
    assert deepcopy(vocabulary) == vocabulary
    assert pickle.loads(pickle.dumps(vocabulary)) == vocabulary
