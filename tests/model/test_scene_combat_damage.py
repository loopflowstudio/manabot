"""Follow the attacker's split from the Scene offers through simultaneous damage."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import columns, word


def blocked_attack(blocks: dict[str, tuple[str, ...]]) -> managym.Env:
    blockers = tuple(creature for group in blocks.values() for creature in group)
    env = priority_root((), tuple(blocks), opponent=blockers)
    for _ in range(len(blocks) + len(blockers) + 16):
        labels = choices(env)
        if "assigns" in labels[0]:
            return env
        if "Pass priority" in labels:
            env.step(labels.index("Pass priority"))
        elif labels[0].startswith("Attack with "):
            env.step(0)
        else:
            matches = [
                i
                for i, label in enumerate(labels)
                if label.startswith("Block ")
                and any(
                    f"({attacker}) with " in label and label.endswith(f"({creature})")
                    for attacker, group in blocks.items()
                    for creature in group
                )
            ]
            (block,) = matches
            env.step(block)
    raise AssertionError("combat failed to reach a damage split")


def damage_offers(scene: _Scene, total: int, minimum: int = 0) -> dict[int, int]:
    assert scene.prompt_kind == word("PromptKind", "AssignCombatDamage")
    integer = TOKEN_KINDS["integer"]
    assert scene.nodes[-1].programs == [[(integer, total)]]
    (target,) = [
        a.target
        for a in scene.edges
        if a.source == len(scene.nodes) - 1 and a.role == word("EdgeRole", "Target")
    ]
    actions = {}
    for offer in scene.offers:
        assert offer.focus == [target]
        assign, rest = offer.operands
        assert assign.role == word("OfferRole", "AssignDamage")
        assert rest.role == word("OfferRole", "Remaining")
        ((kind, amount),) = assign.program
        assert kind == integer and rest.program == [(integer, total - amount)]
        actions[amount] = offer.action
    assert sorted(actions) == list(range(minimum, total + 1))
    return actions


@pytest.mark.parametrize(
    "order", [("Vampire Spawn", "Gray Ogre"), ("Gray Ogre", "Vampire Spawn")]
)
def test_regrower_preserves_each_blockers_assigned_damage(
    order: tuple[str, str],
) -> None:
    env = blocked_attack({"Elvish Regrower": ("Hill Giant", "Helpful Hunter", *order)})
    attacker = env.current_agent_index()
    assert attacker is not None
    names = definition_names(env)
    scenes = []
    branches = []
    for first_amount in (0, 1):
        branch = env.clone_env()
        shares = dict(
            zip(reversed(order), (first_amount, 1 - first_amount), strict=True)
        )
        for remaining, (name, amount) in zip(
            (4, 4 - first_amount), shares.items(), strict=True
        ):
            scene = observe(branch)
            actions = damage_offers(scene, remaining)
            assert f"assigns {amount} to {name}," in choices(branch)[actions[amount]]
            branch.step(actions[amount])

        scene = observe(branch)
        scenes.append(scene)
        source = scene.about
        assert (
            source is not None
            and names[scene.nodes[source].definition] == "Elvish Regrower"
        )
        blockers = {
            names[scene.nodes[a.source].definition]: a.source
            for a in scene.edges
            if a.target == source and a.role == word("EdgeRole", "Blocks")
        }
        assert set(blockers) == {*order, "Helpful Hunter", "Hill Giant"}
        assigned = {
            names[scene.nodes[a.target].definition]: a.amount
            for a in scene.edges
            if a.source == source and a.role == word("EdgeRole", "AssignedDamage")
        }
        assert assigned == shares
        assert all(columns(scene, node)["damage"] == 0 for node in blockers.values())
        actions = damage_offers(scene, 3)
        assert scene.offers[actions[1]].focus == [blockers["Helpful Hunter"]]
        assert not any(a.role == word("EdgeRole", "RemainderTo") for a in scene.edges)
        branches.append((branch, actions[1], shares))

    # All four remaining offers are identical across the two branches. Only
    # the source-to-recipient amounts distinguish their boards before attention.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4).eval()
        left, right = policy.prepare_many(scenes)
        programs = policy.encode_programs(left.programs)
        left_nodes, right_nodes = (policy.encode_nodes(p, programs) for p in (left, right))
        for name in order:
            assert not torch.equal(
                left_nodes[blockers[name]], right_nodes[blockers[name]]
            )
        scores = policy.forward_many([left, right])
        for (branch, action, shares), position, (logits, value) in zip(
            branches, (left, right), scores, strict=True
        ):
            assert (
                logits.unique().numel() == 4
                and logits.isfinite().all()
                and value.isfinite()
            )
            branch.step(position.actions[action])
            board = branch.observation_for_player(attacker)
            assert {
                p.characteristics.name: p.damage for p in board.opponent_permanents
            } == {**shares, "Hill Giant": 2}
            assert board.opponent.life == 20


def test_trample_remainder_reaches_the_defender() -> None:
    env = blocked_attack({"War Mammoth": ("Llanowar Elves",)})
    attacker = env.current_agent_index()
    assert attacker is not None
    scene = observe(env)
    actions = damage_offers(scene, 3, minimum=1)
    (defender,) = [
        a.target for a in scene.edges if a.role == word("EdgeRole", "RemainderTo")
    ]
    assert scene.nodes[defender].kind == word("NodeKind", "Player")
    assert columns(scene, defender)["is_viewer"] == 0
    assert any(
        a.source == scene.about
        and a.target == defender
        and a.role == word("EdgeRole", "Attacks")
        for a in scene.edges
    )
    for amount, index in actions.items():
        branch = env.clone_env()
        branch.step(index)
        assert branch.observation_for_player(attacker).opponent.life == 20 - (
            3 - amount
        )


def test_second_attacker_sees_first_attackers_split() -> None:
    blocks = {
        "Hippo-Cows": ("Helpful Hunter",),
        "War Mammoth": ("Llanowar Elves",),
    }
    power = {"Hippo-Cows": 5, "War Mammoth": 3}
    env = blocked_attack(blocks)
    attacker = env.current_agent_index()
    assert attacker is not None
    names = definition_names(env)
    first = observe(env)
    assert first.about is not None
    name = names[first.nodes[first.about].definition]
    env.step(damage_offers(first, power[name], minimum=1)[1])
    second = observe(env)
    assert second.about is not None
    other = names[second.nodes[second.about].definition]
    assert other != name
    (previous,) = [
        i
        for i, node in enumerate(second.nodes)
        if node.kind == word("NodeKind", "Permanent") and names[node.definition] == name
    ]
    assigned = {
        a.target: a.amount
        for a in second.edges
        if a.source == previous and a.role == word("EdgeRole", "AssignedDamage")
    }
    (blocker,) = [
        a.source
        for a in second.edges
        if a.target == previous and a.role == word("EdgeRole", "Blocks")
    ]
    (defender,) = [
        a.target
        for a in second.edges
        if a.source == previous and a.role == word("EdgeRole", "Attacks")
    ]
    assert assigned == {blocker: 1, defender: power[name] - 1}
    assert env.observation_for_player(attacker).opponent.life == 20
    env.step(damage_offers(second, power[other], minimum=1)[1])
    board = env.observation_for_player(attacker)
    assert board.opponent.life == 14 and not board.opponent_permanents
