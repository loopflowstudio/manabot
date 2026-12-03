"""Project and score Scene stacks through the packed native row contract."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy, multiplicity_keys
from manabot.scene.rows import PackedScenes
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import columns, enable_messages, hand_counts, object_in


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


def test_native_stacks_expand_to_same_logits_value_and_gradients() -> None:
    env = priority_root(
        ("Opt",), ("Island", "Island", "Island", "Hill Giant", "Hare Apparent")
    )
    scene = observe(env)
    packed = PackedScenes.from_scenes([scene])
    island = next(
        key for key, name in definition_names(env).items() if name == "Island"
    )
    stacks = [
        i
        for i, node in enumerate(scene.nodes)
        if object_in(node, "permanent") and node.definition == island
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
    packed = replace(packed, edges=np.concatenate((packed.edges, link)), scenes=bounds)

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
    expanded = replace(
        packed, nodes=nodes, edges=np.concatenate((packed.edges, links)), scenes=bounds
    )

    torch.manual_seed(609)
    policy = ScenePolicy(32, 4, depth=2).eval()
    enable_messages(policy)
    stacked, separate = policy.prepare_many([packed.row(0), expanded.row(0)])
    scores = policy.forward_many([stacked, separate])
    torch.testing.assert_close(*scores, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(policy(stacked), scores[0], atol=2e-6, rtol=1e-5)
    weights = (
        policy.blocks[0].qkv.weight,
        policy.blocks[0].forward_message.weight,
        policy.blocks[0].reverse_message.weight,
        policy.value_node.weight,
        policy.value[0].weight,
        policy.columns[0].projection[0].weight,
        policy.words.weight,
    )
    grads = [
        torch.autograd.grad(logits.sum() + value, weights, retain_graph=True)
        for logits, value in scores
    ]
    assert all(grad.count_nonzero() for grad in grads[0])
    cycle_marker = policy.vocabulary.words[TOKEN_KINDS["definition_ref"], 0]
    assert grads[0][-1][cycle_marker].count_nonzero()
    torch.testing.assert_close(*grads, atol=4e-6, rtol=1e-4)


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
