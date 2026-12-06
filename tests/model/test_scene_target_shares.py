"""Play native divided-target offers through Torch, copying, and resolution."""

from dataclasses import replace
import json

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    amount_on,
    answer,
    ask_text,
    columns,
    enable_messages,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    resolve,
    word,
)


def target_amounts(
    names: dict[int, str], scene: _Scene, node: int, role: str = "Target"
) -> dict[str, int | None]:
    edges = [
        edge
        for edge in scene.edges
        if edge.source == node
        and answer(
            edge,
            {
                "Target": "target",
                "Selected": "selected",
                "InheritedTarget": "inherited",
            }[role],
        )
    ]
    assert all(edge.span is not None for edge in edges)
    return {printing(names, scene, edge.target): amount_on(edge) for edge in edges}


def division_actions(
    names: dict[int, str], scene: _Scene, target: str, remaining: int
) -> dict[int, int]:
    assert ask_text(scene)[0] == word("field", "division")
    integer = TOKEN_KINDS["integer"]
    prompt = scene.ask.holder
    assert scene.ask.remaining == remaining
    [focus] = [
        edge.target
        for edge in scene.edges
        if edge.source == prompt and answer(edge, "recipient")
    ]
    assert printing(names, scene, focus) == target
    actions = {}
    for offer in offer_edges(scene):
        assert offer.source == offer.target == prompt
        (share,) = literal_parts(offer)
        assert share.word is None
        [(kind, amount)] = share.text
        assert kind == integer
        actions[amount] = offer.offered
    return actions


@torch.no_grad()
def test_biogenic_upgrade_keeps_unequal_shares_by_slot_when_copy_retargets() -> None:
    env = priority_root(
        ("Teach by Example", "Biogenic Upgrade"),
        ("Island", "Mountain")
        + ("Forest",) * 6
        + ("Gray Ogre", "Hill Giant", "Wind Drake", "Llanowar Elves"),
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, "(Teach by Example)")
    choose(env, "Choose {U} for {U/R}")
    resolve(env)
    choose(env, "(Biogenic Upgrade)")
    choose(env, "(Gray Ogre)")
    choose(env, "(Hill Giant)")
    choose(env, "Decline / finish")

    first = observe(env)
    amounts = division_actions(names, first, "Gray Ogre", 3)
    assert set(amounts) == {1, 2}
    assert target_amounts(names, first, about(first)) == {
        "Gray Ogre": None,
        "Hill Giant": None,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
        enable_messages(policy)
    prepared = policy.prepare(first)
    logits, value = policy(prepared)
    assert prepared.actions == tuple(amounts.values())
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert not torch.isclose(logits[0], logits[1])
    originals = []
    for share in (1, 2):
        branch = env.clone_env()
        branch.step(amounts[share])
        other = 3 - share
        payment = observe(branch)
        assert json.loads(branch.decision_context_json(actor))["stage"] == "payment"
        expected = {"Gray Ogre": share, "Hill Giant": other}
        assert target_amounts(names, payment, about(payment)) == expected
        pay(branch)
        original = observe(branch)
        [spell] = [
            node for node, row in enumerate(original.nodes) if object_in(row, "spell")
        ]
        assert target_amounts(names, original, spell) == expected
        originals.append(original)
        resolve(branch)  # Teach by Example's triggered effect opens retargeting.

        draft = observe(branch)
        copy = about(draft)
        assert columns(draft, copy)["is_copy"] == 1
        assert target_amounts(names, draft, copy, "InheritedTarget") == {
            "Gray Ogre": share
        }
        choose(branch, "(Wind Drake)")
        draft = observe(branch)
        copy = about(draft)
        assert target_amounts(names, draft, copy, "Selected") == {"Wind Drake": share}
        assert target_amounts(names, draft, copy, "InheritedTarget") == {
            "Hill Giant": other
        }
        choose(branch, "(Llanowar Elves)")
        stacked = observe(branch)
        by_copy = {
            columns(stacked, node)["is_copy"]: target_amounts(names, stacked, node)
            for node, row in enumerate(stacked.nodes)
            if object_in(row, "spell")
        }
        assert by_copy == {
            0: expected,
            1: {"Wind Drake": share, "Llanowar Elves": other},
        }
        resolve(branch)
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert not after.stack_objects
        assert {
            permanent.characteristics.name: permanent.plus1_counters
            for permanent in after.agent_permanents
            if permanent.plus1_counters
        } == {
            "Gray Ogre": 2 * share,
            "Hill Giant": 2 * other,
            "Wind Drake": 2 * share,
            "Llanowar Elves": 2 * other,
        }

    left, right = policy.prepare_many(originals)
    assert torch.equal(left.edge_span, right.edge_span)
    assert not torch.equal(left.edge_literal, right.edge_literal)
    amounts_blank = [
        replace(p, edge_literal=torch.zeros_like(p.edge_literal)) for p in (left, right)
    ]
    programs = policy.encode_programs(left.programs)
    a, b = policy.encode_scenes([left, right], programs)
    assert not torch.allclose(a.nodes, b.nodes)
    a_blank, b_blank = policy.encode_scenes(amounts_blank, programs)
    torch.testing.assert_close(a_blank.nodes, b_blank.nodes)


def test_rolling_thunder_reuses_announced_x_while_dividing_damage() -> None:
    env = priority_root(
        ("Rolling Thunder",), ("Mountain",) * 7 + ("Hill Giant", "Wind Drake")
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, "(Rolling Thunder)")
    choose(env, "X = 5")
    choose(env, "(Wind Drake)")
    choose(env, "(Hill Giant)")
    choose(env, "Target Opponent")
    choose(env, "Decline / finish")

    first = observe(env)
    assert columns(first, about(first))["x"] == 5
    initial = division_actions(names, first, "Wind Drake", 5)
    assert set(initial) == {1, 2, 3}
    env.step(initial[1])
    second = observe(env)
    assert columns(second, about(second))["x"] == 5
    context = json.loads(env.decision_context_json(actor))
    assert context["stage"] == "divide"
    assert any("1 assigned to Wind Drake" in fact for fact in context["pending"])
    assert not any("0 assigned" in fact for fact in context["pending"])
    next_shares = division_actions(names, second, "Hill Giant", 4)
    assert set(next_shares) == {1, 2, 3}
    env.step(next_shares[2])
    resolve(env)
    after = env.observation_for_player(actor)
    assert after.opponent.life == 18
    assert {
        permanent.characteristics.name: permanent.damage
        for permanent in after.agent_permanents
        if permanent.damage
    } == {"Wind Drake": 1, "Hill Giant": 2}


def test_chandra_divides_activation_damage_between_existing_target_slots() -> None:
    env = priority_root((), ("Chandra, Flameshaper", "Hill Giant", "Wind Drake"))
    root = env.decision_observation()
    actor = root.agent.player_index
    [chandra] = [
        permanent.id
        for permanent in root.agent_permanents
        if permanent.characteristics.name == "Chandra, Flameshaper"
    ]
    env.edit_game_state([managym.GameStateEdit.set_counters(chandra, "loyalty", 4)])
    names = definition_names(env)
    [activate] = [
        i
        for i, action in enumerate(env.decision_observation().action_space.actions)
        if action.ability_index == 2
    ]
    env.step(activate)
    choose(env, "(Hill Giant)")
    choose(env, "(Wind Drake)")
    choose(env, "Decline / finish")

    scene = observe(env)
    context = json.loads(env.decision_context_json(actor))
    assert context["stage"] == "divide"
    assert context["announcing"] == "activated_ability"
    assert scene.nodes[about(scene)].kind == word("NodeKind", "Effect")
    amounts = division_actions(names, scene, "Hill Giant", 8)
    assert set(amounts) == set(range(1, 8))
    env.step(amounts[7])
    stacked = observe(env)
    assert target_amounts(names, stacked, about(stacked)) == {
        "Hill Giant": 7,
        "Wind Drake": 1,
    }
    resolve(env)
    after = env.observation_for_player(actor)
    assert all(p.characteristics.name != "Hill Giant" for p in after.agent_permanents)
    [drake] = [
        p for p in after.agent_permanents if p.characteristics.name == "Wind Drake"
    ]
    assert drake.damage == 1
