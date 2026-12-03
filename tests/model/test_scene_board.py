from dataclasses import fields, replace

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    columns,
    enable_messages,
    printing,
    resolve,
    word,
)


def test_hand_nodes_include_unplayable_cards_and_conceal_opponent_printings() -> None:
    env = priority_root(("Gray Ogre", "Island"), ("Forest",))
    viewer = env.current_agent_index()
    assert viewer is not None
    policy = ScenePolicy(32, 4).eval()
    positions = []
    for hidden in ("Forest", "Gray Ogre"):
        branch = env.clone_env()
        branch.scenario_clear_hand(1 - viewer)
        branch.scenario_force_card_in_hand(1 - viewer, hidden)
        branch.scenario_refresh()
        scene = observe(branch)
        offers = choices(branch)
        assert not any("Gray Ogre" in offer for offer in offers)
        (land,) = scene.offers[
            next(i for i, label in enumerate(offers) if "Island" in label)
        ].focus
        hand = [
            i
            for i, node in enumerate(scene.nodes)
            if node.kind == word("NodeKind", "Card")
            and columns(scene, i)["zone"] == int(managym.ZoneEnum.HAND) + 1
        ]
        own = [i for i in hand if columns(scene, i)["viewer_owns"]]
        (back,) = set(hand) - set(own)
        assert land in own and len(own) == 2 and scene.nodes[back].definition is None
        expected = branch.observation_for_player(viewer).agent_cards
        assert sorted(scene.nodes[i].definition for i in own) == sorted(
            c.registry_key for c in expected if c.zone == managym.ZoneEnum.HAND
        )
        positions.append(policy.prepare(scene))
    for field in fields(SceneInput):
        torch.testing.assert_close(
            getattr(positions[0], field.name), getattr(positions[1], field.name)
        )


def test_pass_and_declarations_describe_the_combat_that_follows() -> None:
    env = priority_root((), ("Armasaur Guide",), opponent=("Youthful Knight",))
    policy = ScenePolicy(32, 4).eval()
    scene = observe(env)
    prompt = columns(scene, -1)
    assert prompt["phase"] == int(managym.PhaseEnum.PRECOMBAT_MAIN) + 1
    assert prompt["step"] == int(managym.StepEnum.PRECOMBAT_MAIN_STEP) + 1
    assert prompt["step_after_passes"] == int(managym.StepEnum.COMBAT_BEGIN) + 1
    for _ in range(2):
        choose(env, "Pass priority")
    assert columns(observe(env), -1)["step"] == prompt["step_after_passes"]

    for declaring, acting, role, target in [
        ("DeclareAttacker", "Armasaur Guide", "Attack", "Player"),
        ("DeclareBlocker", "Youthful Knight", "Block", "Permanent"),
    ]:
        while "Pass priority" in choices(env):
            choose(env, "Pass priority")
        scene = observe(env)
        assert scene.prompt_kind == word("PromptKind", declaring)
        assert scene.nodes[about(scene)].kind == word("NodeKind", "Permanent")
        (act,) = [
            offer
            for offer in scene.offers
            if offer.operands[0].role == word("OfferRole", role)
        ]
        assert acting in choices(env)[act.action]
        (focus,) = act.focus
        assert scene.nodes[focus].kind == word("NodeKind", target)
        if role == "Block":
            assert (
                columns(scene, focus)["attacking"] == 1
                and columns(scene, focus)["tapped"] == 0
            )
        (decline,) = [
            offer
            for offer in scene.offers
            if offer.operands[0].role == word("OfferRole", "Decline")
        ]
        assert not decline.focus
        prepared = policy.prepare(scene)
        scores, _ = policy(prepared)
        assert torch.isfinite(scores).all()
        env.step(prepared.actions[act.action])

    scene = observe(env)
    combatants = [
        columns(scene, i)
        for i, node in enumerate(scene.nodes)
        if node.kind == word("NodeKind", "Permanent")
    ]
    assert sorted(
        (c["attacking"], c["tapped"], c["blocking"], c["blocked"]) for c in combatants
    ) == [(0, 0, 1, 0), (1, 0, 0, 1)]
    for step in (
        managym.StepEnum.COMBAT_FIRST_STRIKE_DAMAGE,
        managym.StepEnum.COMBAT_DAMAGE,
    ):
        assert columns(scene, -1)["step_after_passes"] == int(step) + 1
        for _ in range(2):
            choose(env, "Pass priority")
        scene = observe(env)
        assert columns(scene, -1)["step"] == int(step) + 1


def test_foretold_cards_keep_their_printing_only_for_the_owner() -> None:
    cards = ("Sozin's Comet", "Dwarven Reinforcements")
    env = priority_root(cards, ("Mountain",) * 2)
    policy = ScenePolicy(32, 4).eval()
    positions = []
    faces = []
    for card in cards:
        branch = env.clone_env()
        choose(branch, f"Foretell {card}")
        for owner in (True, False):
            scene = observe(branch)
            (exiled,) = [
                node
                for i, node in enumerate(scene.nodes)
                if node.kind == word("NodeKind", "Card")
                and columns(scene, i)["zone"] == int(managym.ZoneEnum.EXILE) + 1
            ]
            if owner:
                assert exiled.definition is not None
                faces.append(exiled.definition)
                choose(branch, "Pass priority")
            else:
                assert exiled.definition is None
                positions.append(policy.prepare(scene))
    assert faces[0] != faces[1]
    for field in fields(SceneInput):
        torch.testing.assert_close(
            getattr(positions[0], field.name), getattr(positions[1], field.name)
        )


@pytest.fixture(scope="module")
def local_policy() -> ScenePolicy:
    # Isolate a single message step: global attention could also carry identity.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
        enable_messages(policy)
        policy.blocks[0].output.weight.zero_()
        return policy


@torch.no_grad()
def test_entering_attacker_chooses_its_own_defender(local_policy: ScenePolicy) -> None:
    kaito = "Kaito, Cunning Infiltrator"
    suki = "Suki, Kyoshi Warrior"
    ally = "Ally Token"
    env = priority_root((kaito,), ("Island",) * 3, opponent=(suki,))
    defending_seat = env.decision_observation().agent.player_index
    choose(env, kaito)
    resolve(env)
    for _ in range(32):
        labels = choices(env)
        if any(label.startswith("Attack with ") and suki in label for label in labels):
            choose(env, "Attack with ")
            break
        choose(
            env, "Pass priority" if "Pass priority" in labels else "Do not block with "
        )
    else:
        pytest.fail("Suki never received an attack declaration offer")
    resolve(env)

    names = definition_names(env)
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "EnterAttacking")
    assert printing(names, scene, about(scene)) == ally
    assert word("EventWord", "EntersTapped") in scene.nodes[-1].programs[0]
    position = local_policy.prepare(scene)
    logits, value = local_policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 2

    outcomes = {}
    for action, offer in zip(position.actions, scene.offers, strict=True):
        assert action == offer.action
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", "Attack")
        (focus,) = offer.focus
        attacks_player = scene.nodes[focus].kind == word("NodeKind", "Player")
        if attacks_player:
            assert columns(scene, focus)["is_viewer"] == 0
        else:
            assert scene.nodes[focus].kind == word("NodeKind", "Permanent")
            assert printing(names, scene, focus) == kaito

        branch = env.clone_env()
        branch.step(action)
        entered = observe(branch)
        (token,) = [
            i
            for i, node in enumerate(entered.nodes)
            if node.kind == word("NodeKind", "Permanent")
            and node.definition is not None
            and names[node.definition] == ally
        ]
        assert (
            columns(entered, token)["tapped"]
            == columns(entered, token)["attacking"]
            == 1
        )
        (link,) = [
            edge
            for edge in entered.edges
            if edge.source == token and edge.role == word("EdgeRole", "Attacks")
        ]
        if attacks_player:
            assert entered.nodes[link.target].kind == word("NodeKind", "Player")
            assert columns(entered, link.target)["is_viewer"] == 0
        else:
            assert printing(names, entered, link.target) == kaito

        for _ in range(4):
            choose(branch, "Pass priority")
        after = branch.observation_for_player(defending_seat)
        assert after.turn.step == managym.StepEnum.COMBAT_DAMAGE
        (walker,) = [
            p for p in after.agent_permanents if p.characteristics.name == kaito
        ]
        outcomes[attacks_player] = (after.agent.life, walker.counters["loyalty"])

    assert outcomes == {True: (17, 3), False: (18, 2)}


def test_pacifism_attaches_to_the_selected_creature(local_policy: ScenePolicy) -> None:
    creatures = ("Gray Ogre", "Hill Giant")
    env = priority_root(("Pacifism",), ("Plains",) * 2, opponent=creatures)
    names = definition_names(env)
    choose(env, "(Pacifism)")
    positions = []
    endpoints = []
    for creature in creatures:
        branch = env.clone_env()
        choose(branch, f"({creature})")
        resolve(branch)
        scene = observe(branch)
        (link,) = [e for e in scene.edges if e.role == word("EdgeRole", "AttachedTo")]
        assert names[scene.nodes[link.source].definition] == "Pacifism"
        assert names[scene.nodes[link.target].definition] == creature
        positions.append(scene)
        endpoints.append((link.source, link.target))

    (aura, first), (same_aura, second) = endpoints
    assert aura == same_aura and first != second
    pair = local_policy.prepare_many(positions)
    programs = local_policy.encode_programs(pair[0].programs)
    torch.testing.assert_close(*(local_policy.encode_nodes(s, programs) for s in pair))
    left, right = local_policy.attend_nodes(pair, programs)
    for node in (aura, first, second):
        assert not torch.allclose(left[node], right[node])


def test_banishing_light_holds_the_exiled_card_until_it_leaves(
    local_policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Banishing Light", "Disenchant"), ("Plains",) * 5, opponent=("Gray Ogre",)
    )
    names = definition_names(env)
    choose(env, "(Banishing Light)")
    resolve(env)
    choose(env, "(Gray Ogre)")
    resolve(env)
    scene = observe(env)
    (link,) = [e for e in scene.edges if e.role == word("EdgeRole", "Holds")]
    assert names[scene.nodes[link.source].definition] == "Banishing Light"
    assert names[scene.nodes[link.target].definition] == "Gray Ogre"
    assert columns(scene, link.target)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    position = local_policy.prepare(scene)
    cards = position.node_cards.clone()
    cards[link.target] = 0
    programs = local_policy.encode_programs(position.programs)
    intact, blank = local_policy.attend_nodes(
        [position, replace(position, node_cards=cards)], programs
    )
    assert not torch.allclose(intact[link.source], blank[link.source])

    choose(env, "(Disenchant)")
    choose(env, "(Banishing Light)")
    resolve(env)
    scene = observe(env)
    assert not any(e.role == word("EdgeRole", "Holds") for e in scene.edges)
    assert any(
        node.kind == word("NodeKind", "Permanent")
        and names[node.definition] == "Gray Ogre"
        for node in scene.nodes
    )


def test_ty_lee_sustains_the_untap_effect_on_its_selected_creature() -> None:
    card = "Ty Lee, Chi Blocker"
    env = priority_root((card,), ("Island",) * 3, opponent=("Hill Giant",))
    choose(env, f"({card})")
    resolve(env)
    choose(env, "(Hill Giant)")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    (link,) = [e for e in scene.edges if e.role == word("EdgeRole", "Sustains")]
    assert names[scene.nodes[link.source].definition] == card
    assert names[scene.nodes[link.target].definition] == "Hill Giant"
