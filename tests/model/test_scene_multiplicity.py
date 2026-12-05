"""Project and score Scene stacks through the packed native row contract."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from manabot.backends.torch.scene_policy import (
    ScenePolicy,
    ValueProjection,
    multiplicity_keys,
)
from manabot.env.observation import ObservationSpace, column
from manabot.policy.spans import ObservationSelection
from manabot.scene.config import Encoder
from manabot.scene.input import prepare
from manabot.scene.rows import PackedScenes
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    columns,
    enable_messages,
    hand_counts,
    object_in,
    printing,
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


@pytest.mark.parametrize("source", ["battlefield", "sideboard"])
@pytest.mark.parametrize("card_frames", [False, True])
@pytest.mark.parametrize("encoder", ["gru", "transformer"])
def test_native_stacks_expand_to_same_logits_value_and_gradients(
    source: str,
    card_frames: bool,
    encoder: Encoder,
) -> None:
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
    # float64: a ReLU input within float32 rounding of its kink would split the
    # two gradients however the catalog's size shifts the initial weights.
    policy = (
        ScenePolicy(32, 4, depth=2, encoder=encoder, card_frames=card_frames)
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
        prepare_cards=True,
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


def test_critic_projection_reuses_checkpoint_parameters_when_regrouped() -> None:
    generator = torch.Generator().manual_seed(609)
    values = torch.randn(16, 384, generator=generator, requires_grad=True)
    linear = torch.nn.Linear(384, 1)
    projection = ValueProjection(384, 1)
    projection.load_state_dict(linear.state_dict(), strict=True)
    indices = [13, 3, 8, 1, 15]
    full = projection(values)
    regrouped = projection(values[indices])
    torch.testing.assert_close(full[indices], regrouped, atol=0, rtol=0)
    torch.testing.assert_close(regrouped, linear(values[indices]))
    inputs = (values, projection.weight, projection.bias)
    expected = torch.autograd.grad(full[indices].sum(), inputs)
    actual = torch.autograd.grad(regrouped.sum(), inputs)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right)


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
