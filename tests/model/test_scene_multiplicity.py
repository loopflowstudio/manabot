"""Project and score Scene stacks through the packed native row contract."""

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import (
    SceneInference,
    ScenePolicy,
    multiplicity_keys,
)
from manabot.env.observation import ObservationSpace, column
from manabot.infra.profiler import Profiler
from manabot.policy.spans import ObservationSelection
from manabot.scene.config import Backbone, Encoder
from manabot.scene.input import prepare
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    columns,
    enable_messages,
    hand_counts,
    object_in,
    printing,
    replace_packed,
    resolve,
    word,
)


@pytest.mark.parametrize("disclosure", ["open", "closed"])
def test_disclosed_pool_counts_uncertain_locations_once(disclosure: str) -> None:
    deck = {"Island": 13, "Opt": 11}
    env = managym.Env(seed=609, skip_trivial=False)
    env.reset(
        managym.GameSetup(
            [managym.PlayerConfig(seat, deck) for seat in ("a", "b")],
            decklists=disclosure,
        )
    )
    scene = observe(env)
    names = definition_names(env)
    pool: dict[bool, dict[str, float]] = {True: {}, False: {}}
    ours = dict.fromkeys(deck, 0.0)
    for index, node in enumerate(scene.nodes):
        if object_in(node, "pool"):
            name = names[node.definition]
            counts = pool[bool(columns(scene, index)["viewer_owns"])]
            assert name not in counts
            counts[name] = node.count
        elif object_in(node, "card") and columns(scene, index)["viewer_owns"]:
            ours[names[node.definition]] += node.count
    assert sum(ours.values()) == 7
    assert pool[True] == {name: count - ours[name] for name, count in deck.items()}
    assert pool[False] == (deck if disclosure == "open" else {})
    assert hand_counts(env, scene) == {None: 7}


def test_telepathy_reduces_scene_pool_and_preserves_v11_unseen_counts() -> None:
    env = priority_root(("Telepathy",), ("Island",))
    viewer = env.current_agent_index()
    names = definition_names(env)
    space = ObservationSpace()
    definition = column("decklists", "definition")
    unseen = column("decklists", "unseen")

    def assert_counts(
        expected_hand: dict[str | None, float], expected_pool: dict[str, float]
    ) -> None:
        assert env.current_agent_index() == viewer
        scene = observe(env)
        assert hand_counts(env, scene) == expected_hand
        assert {
            printing(names, scene, i): node.count
            for i, node in enumerate(scene.nodes)
            if object_in(node, "pool") and not columns(scene, i)["viewer_owns"]
        } == expected_pool

        batch = managym.encode_observation_batch([env], space.layout)
        selection = ObservationSelection.from_batch(space, batch)
        opponent = selection.project("decklists")[0, 1]
        # V11 discounts remembered hand minima. Telepathy reveals exact cards
        # without adding those minima, so the published count stays the same.
        assert {
            names[int(row[definition]) - 1]: int(row[unseen])
            for row in opponent
            if row[definition]
        } == {"Island": 20, "Telepathy": 20}

    assert_counts({None: 7}, {"Island": 20, "Telepathy": 20})
    choose(env, "(Telepathy)")
    resolve(env)
    assert_counts({"Island": 5, "Telepathy": 2}, {"Island": 15, "Telepathy": 18})


def _stack_and_expansion(
    source: str, card_frames: bool
) -> tuple[_Scene, PackedScenes, PackedScenes]:
    if source == "battlefield":
        env = priority_root(
            ("Opt",), ("Island", "Island", "Island", "Hill Giant", "Hare Apparent")
        )
        printing_name = "Island"
    else:
        env = managym.Env(seed=23, skip_trivial=False)
        printing_name = "Combustion Technique"
        deck = {"Island": 37, "Pop Quiz": 3}
        actor = reset_to_first_main(
            env,
            managym.GameSetup(
                [
                    managym.PlayerConfig("a", deck, {printing_name: 3}),
                    managym.PlayerConfig("b", deck, {printing_name: 3}),
                ],
                decklists="closed",
            ),
        )
        env.scenario_clear_hand(actor)
        env.scenario_force_card_in_hand(actor, "Pop Quiz")
        for _ in range(3):
            env.scenario_force_battlefield(actor, "Island", ready=True)
        env.scenario_refresh()
    scene = observe(env, card_frames=card_frames)
    packed = PackedScenes.from_scenes([scene])
    definition = next(
        key for key, name in definition_names(env).items() if name == printing_name
    )
    zone = "permanent" if source == "battlefield" else "card"
    stacks = [
        i
        for i, node in enumerate(scene.nodes)
        if object_in(node, zone) and node.definition == definition
    ]
    assert sum(scene.nodes[i].count for i in stacks) == 3
    stack = next(i for i in stacks if scene.nodes[i].count > 1)
    assert all(stack not in (edge.source, edge.target) for edge in scene.edges)
    # Add one committed edge so the test also exercises count-weighted
    # messages to the chooser and the reverse message to each copy.
    link = packed.edges[-1:].copy()
    link["source"], link["target"], link["offered"] = 0, stack, -1
    link["program"] = -1
    bounds = packed.scenes.copy()
    bounds["edge_end"] += 1
    packed = replace_packed(
        packed, edges=np.concatenate((packed.edges, link)), scenes=bounds
    )

    copies = int(packed.nodes["count"][stack]) - 1
    nodes = np.concatenate(
        (packed.nodes, np.repeat(packed.nodes[stack : stack + 1], copies))
    )
    nodes["count"][stack] = 1
    nodes["count"][-copies:] = 1
    links = np.repeat(link, copies)
    links["target"] = np.arange(len(packed.nodes), len(nodes))
    bounds = packed.scenes.copy()
    bounds["node_end"] += copies
    bounds["edge_end"] += copies
    expanded = replace_packed(
        packed, nodes=nodes, edges=np.concatenate((packed.edges, links)), scenes=bounds
    )
    return scene, packed, expanded


@pytest.mark.parametrize("source", ["battlefield", "sideboard"])
@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize(
    ("encoder", "backbone"),
    [
        ("gru", "layernorm_relu"),
        ("transformer", "layernorm_relu"),
        ("transformer", "rmsnorm_swiglu"),
    ],
)
def test_native_stacks_expand_to_same_logits_value_and_gradients(
    source: str,
    card_frames: bool,
    encoder: Encoder,
    backbone: Backbone,
) -> None:
    scene, packed, expanded = _stack_and_expansion(source, card_frames)
    torch.manual_seed(609)
    # float64: a ReLU input within float32 rounding of its kink would split the
    # two gradients however the catalog's size shifts the initial weights.
    policy = (
        ScenePolicy(
            32, 4, depth=2, encoder=encoder, card_frames=card_frames, backbone=backbone
        )
        .eval()
        .double()
    )
    enable_messages(policy)

    def tensor(array: np.ndarray) -> torch.Tensor:
        dtype = torch.float64 if np.issubdtype(array.dtype, np.floating) else None
        return torch.as_tensor(array, dtype=dtype)

    stacked, separate = prepare(
        [packed.row(0), expanded.row(0)],
        policy.vocabulary,
        tensor,
        encoder=policy.config.encoder,
    )
    scores = policy.forward_many([stacked, separate])
    assert scores[0][0].dtype == torch.float64
    torch.testing.assert_close(*scores, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(policy(stacked), scores[0], atol=2e-6, rtol=1e-5)
    object_kind = list(dict(scene.columns(card_frames))).index(
        word("NodeKind", "Object")
    )
    weights = (
        policy.blocks[0].qkv.weight,
        policy.blocks[0].forward_message.weight,
        policy.blocks[0].reverse_message.weight,
        policy.value_node.weight,
        policy.value[0].weight,
        policy.columns[object_kind].projection[0].weight,
        policy.transformer[0].qkv.weight
        if policy.gru is None
        else policy.gru.weight_ih_l0,
        policy.words.weight,
    )
    grads = [
        torch.autograd.grad(logits.sum() + value, weights, retain_graph=True)
        for logits, value in scores
    ]
    assert all(grad.count_nonzero() for grad in grads[0])
    if source == "battlefield":
        cycle_marker = policy.vocabulary.catalog.words[TOKEN_KINDS["definition_ref"], 0]
        assert grads[0][-1][cycle_marker].count_nonzero()
    torch.testing.assert_close(*grads, atol=4e-6, rtol=1e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="CUDA BF16 required",
)
def test_compiled_cuda_scene_multiplicity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANABOT_TORCH_COMPILE", "1")
    monkeypatch.setenv("MANABOT_COMPILE_CACHE", "0")
    _, packed, expanded = _stack_and_expansion("battlefield", card_frames=True)
    rows = [SceneRows((tables.row(0),), 64) for tables in (packed, expanded)]

    torch.manual_seed(609)
    policy = ScenePolicy(
        64, 4, depth=1, program_depth=1, card_frames=True, backbone="rmsnorm_swiglu"
    )
    enable_messages(policy)
    learner = Learner(policy, "cuda", minibatch_rows=1, precision="bf16")
    session = CollectionSession(device="cuda", precision="bf16", seed=609)

    with session.scope(policy) as collection:
        assert isinstance(collection.inference, SceneInference)
        assert collection.inference.compiled
        # Keep the encoded card rules fixed while expanding the stack.
        first, second = (
            collection._forward_rows(collection._prepare(row), Profiler())
            for row in rows
        )
        assert first.health and second.health
        torch.testing.assert_close(first.logs, second.logs, atol=2e-3, rtol=0)
        torch.testing.assert_close(first.values, second.values, atol=1e-2, rtol=0)

    assert policy._compile_programs
    weights = (
        policy.blocks[0].forward_message.weight,
        policy.blocks[0].reverse_message.weight,
        policy.transformer[0].qkv.weight,
        policy.words.weight,
    )
    scores, grads = [], []
    for row in rows:
        obs = on_device(policy.prepare_admitted(row), "cuda")
        with learner.forward_precision():
            logits, values = policy.forward_distribution(obs)
        logs = policy_logs(logits.float(), obs.legal)[obs.legal]
        scores.append((logs, values))
        grads.append(torch.autograd.grad(logits.float().sum() + values.sum(), weights))
    torch.testing.assert_close(scores[0][0], scores[1][0], atol=2e-3, rtol=0)
    torch.testing.assert_close(scores[0][1], scores[1][1], atol=1e-2, rtol=0)
    for stacked, separate in zip(*grads, strict=True):
        assert stacked.count_nonzero() and separate.count_nonzero()
        torch.testing.assert_close(stacked, separate, atol=2e-3, rtol=1e-2)


def test_fractional_count_adds_log_mass_to_attention() -> None:
    q, k, v = torch.randn(
        3, 2, 8, generator=torch.Generator().manual_seed(609)
    ).unbind()
    q, k, v = (part[:, None, :] for part in (q, k, v))
    log_count = torch.tensor([0.25, 3.5]).log()
    expected = torch.softmax(q[:, 0] @ k[:, 0].T / 8**0.5 + log_count, dim=-1) @ v[:, 0]
    a, b, c = multiplicity_keys(q, k, v, log_count)
    actual = torch.nn.functional.scaled_dot_product_attention(
        a.transpose(0, 1), b.transpose(0, 1), c.transpose(0, 1)
    )[0, :, :8]
    torch.testing.assert_close(actual, expected)
