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
from tests.fixtures.representation import advance_to_next_turn
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    enable_messages,
    focused_target,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    relation,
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
        land = focused_target(
            offer_edges(scene)[
                next((i for i, label in enumerate(offers) if "Island" in label))
            ]
        )
        hand = [
            i
            for i, node in enumerate(scene.nodes)
            if object_in(node, "card")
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


def test_empty_combat_passes_predict_end_of_combat() -> None:
    env = priority_root(("Opt",), ("Island",))
    for _ in range(4):  # Pass through first main and beginning of combat.
        choose(env, "Pass priority")

    scene = observe(env)
    turn = columns(scene, scene.turn)
    assert turn["step"] == int(managym.StepEnum.COMBAT_DECLARE_ATTACKERS) + 1
    assert turn["step_after_passes"] == int(managym.StepEnum.COMBAT_END) + 1
    for _ in range(2):
        choose(env, "Pass priority")

    scene = observe(env)
    assert columns(scene, scene.turn)["step"] == turn["step_after_passes"]


def test_pass_and_declarations_describe_the_combat_that_follows() -> None:
    env = priority_root((), ("Armasaur Guide",), opponent=("Youthful Knight",))
    policy = ScenePolicy(32, 4).eval()
    scene = observe(env)
    prompt = columns(scene, scene.turn)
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
        assert ask_text(scene)[0] == word(
            "variant",
            "Rule::Attackers" if declaring == "DeclareAttacker" else "Rule::Blockers",
        )
        assert object_in(scene.nodes[about(scene)], "permanent")
        (act,) = [offer for offer in offer_edges(scene) if offer.target != offer.source]
        assert acting in choices(env)[act.offered]
        focus = focused_target(act)
        assert scene.nodes[focus].kind == word(
            "NodeKind", "Object" if target == "Permanent" else target
        )
        if role == "Block":
            assert (
                columns(scene, focus)["attacking"] == 1
                and columns(scene, focus)["tapped"] == 0
            )
        (decline,) = [
            offer
            for offer in offer_edges(scene)
            if literal_parts(offer)[0].word == word("variant", "Action::Decline")
        ]
        assert decline.target == decline.source
        prepared = policy.prepare(scene)
        scores, _ = policy(prepared)
        assert torch.isfinite(scores).all()
        env.step(prepared.actions[act.offered])

    scene = observe(env)
    combatants = [
        columns(scene, i)
        for i, node in enumerate(scene.nodes)
        if object_in(node, "permanent")
    ]
    assert sorted(
        (c["attacking"], c["tapped"], c["blocking"], c["blocked"]) for c in combatants
    ) == [(0, 0, 1, 0), (1, 0, 0, 1)]
    for step in (
        managym.StepEnum.COMBAT_FIRST_STRIKE_DAMAGE,
        managym.StepEnum.COMBAT_DAMAGE,
    ):
        assert columns(scene, scene.turn)["step_after_passes"] == int(step) + 1
        for _ in range(2):
            choose(env, "Pass priority")
        scene = observe(env)
        assert columns(scene, scene.turn)["step"] == int(step) + 1


@torch.no_grad()
def test_suspend_is_offered_and_leaves_a_public_card_with_time_counters() -> None:
    lands = ("Swamp", "Swamp", "Swamp", "Swamp")
    env = priority_root(("Living End",), lands, mana_floats="all")
    chooser = env.decision_observation().agent.player_index
    for land in lands:
        choose(env, f"({land})")

    scene = observe(env)
    (offer,) = [
        offer
        for offer in offer_edges(scene)
        if literal_parts(offer)[0].word == word("variant", "Action::Suspend")
    ]
    labels = choices(env)
    assert labels[offer.offered].endswith("Suspend Living End")
    env.step(ScenePolicy(32, 4).eval().prepare(scene).actions[offer.offered])
    while not any(c.name == "Living End" for c in _exiled(env, chooser)):
        env.step(0)
    (card,) = _exiled(env, 1 - chooser, opponent=True)
    assert card.name == "Living End"
    (own,) = [
        c
        for c in env.observation_for_player(chooser).agent_cards
        if c.zone == managym.ZoneEnum.EXILE
    ]
    assert own.counters == {"time": 3}


def _exiled(env: managym.Env, viewer: int, *, opponent: bool = False) -> list:
    observation = env.observation_for_player(viewer)
    cards = observation.opponent_cards if opponent else observation.agent_cards
    return [c.characteristics for c in cards if c.zone == managym.ZoneEnum.EXILE]


@torch.no_grad()
def test_foretold_cards_keep_their_printing_only_for_the_owner() -> None:
    cast_costs = {"Sozin's Comet": 3, "Dwarven Reinforcements": 2}
    lands = ("Mountain", "Mountain", "Forest")
    env = priority_root(tuple(cast_costs), lands, mana_floats="all")
    chooser = env.decision_observation().agent.player_index
    env.scenario_clear_hand(1 - chooser)
    env.scenario_refresh()
    names = definition_names(env)
    for land in lands:
        choose(env, f"({land})")

    policy = ScenePolicy(32, 4).eval()
    scene = observe(env)
    foretell = {
        printing(names, scene, focused_target(offer)): offer
        for offer in offer_edges(scene)
        if literal_parts(offer)[0].word == word("variant", "Action::Foretell")
    }
    assert foretell.keys() == cast_costs.keys()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (len(offer_edges(scene)),) and logits.isfinite().all()
    assert value.isfinite()
    assert len({logits[offer.offered].item() for offer in foretell.values()}) == 2
    labels = choices(env)
    cases: dict[str, list[SceneInput[torch.Tensor]]] = {"R": [], "G": []}
    for card, offer in foretell.items():
        assert labels[offer.offered].endswith(f"Foretell {card}")
        branch = env.clone_env()
        branch.step(prepared.actions[offer.offered])
        spending = observe(branch)
        assert ask_text(spending)[0] == word("variant", "CostComponent::Mana")
        assert ask_terms(spending) == literal_parts(offer)[0].text
        subject = about(spending)
        assert printing(names, spending, subject) == card
        assert columns(spending, subject)["zone"] == int(managym.ZoneEnum.HAND) + 1
        opponent = branch.observation_for_player(1 - chooser)
        assert all(c.characteristics.name != card for c in opponent.opponent_cards)
        assert not opponent.action_space.actions
        payment = policy.prepare(spending)
        scores, value = policy(payment)
        assert scores.shape == (2,) and scores.isfinite().all() and value.isfinite()
        assert scores[0] != scores[1]

        spend_labels = choices(branch)
        for color, outcome, remaining in (
            ("R", branch.clone_env(), (0, 0, 0, 0, 1, 0)),
            ("G", branch, (0, 0, 0, 1, 0, 0)),
        ):
            (spend,) = [
                i for i in payment.actions if f"Spend {{{color}}}" in spend_labels[i]
            ]
            after = outcome.step(spend)[0]
            if color == "R":
                second = observe(outcome)
                assert printing(names, second, about(second)) == card
                choose(outcome, "Spend {R}")
                after = outcome.decision_observation()
            assert tuple(after.agent.mana) == remaining and not after.stack_objects
            (exiled,) = [
                c for c in after.agent_cards if c.zone == managym.ZoneEnum.EXILE
            ]
            assert exiled.characteristics.name == card and exiled.face_down
            (grant,) = exiled.cast_permissions
            assert grant.foretold and grant.after_turn == after.turn.turn_number
            assert grant.cost is not None and grant.cost.mana_value == cast_costs[card]
            assert not any("using foretell" in label for label in choices(outcome))

            choose(outcome, "Pass priority")
            assert outcome.current_agent_index() == 1 - chooser
            hidden = observe(outcome)
            (back,) = [
                i
                for i, node in enumerate(hidden.nodes)
                if object_in(node, "card")
                and columns(hidden, i)["zone"] == int(managym.ZoneEnum.EXILE) + 1
            ]
            assert (
                hidden.nodes[back].definition is None
                and not hidden.nodes[back].programs
            )
            assert not any(edge.source == back for edge in hidden.edges)
            cases[color].append(policy.prepare(hidden))

        for _ in range(2):
            advance_to_next_turn(branch)
        for _ in range(8):
            if any("using foretell" in label for label in choices(branch)):
                break
            choose(branch, "Pass priority")
        else:
            pytest.fail("Foretell cast was never offered on the owner's next turn")
        for land in lands:
            choose(branch, f"({land})")
        cast = observe(branch)
        (cast_offer,) = [
            offer_edges(cast)[i]
            for i, label in enumerate(choices(branch))
            if label.endswith(f"using foretell for {{{cast_costs[card] - 1}}}{{R}}")
        ]
        focus = focused_target(cast_offer)
        assert printing(names, cast, focus) == card
        (permission,) = [
            part
            for part in literal_parts(cast_offer)
            if part.word == word("field", "permission")
        ]
        (may_cast,) = [
            edge
            for edge in cast.edges
            if edge.source == focus and answer(edge, "grantee")
        ]
        assert may_cast.span is not None
        assert (
            permission.text
            == cast.nodes[focus].programs[0][
                slice(may_cast.span.start, may_cast.span.end)
            ]
        )
        ready = policy.prepare(cast)
        cast_scores, _ = policy(ready)
        assert cast_scores.isfinite().all()
        after = branch.step(ready.actions[cast_offer.offered])[0]
        if cast_costs[card] == 2:
            choose(branch, "Spend {G}")
            after = branch.decision_observation()
        (spell,) = after.stack_objects
        assert spell.characteristics is not None and spell.characteristics.name == card
        assert (
            sum(branch.observation_for_player(chooser).agent.mana)
            == 3 - cast_costs[card]
        )
        choose(branch, "Pass priority")
        assert branch.current_agent_index() == 1 - chooser
        revealed = observe(branch)
        assert printing(names, revealed, about(revealed)) == card

    for left, right in cases.values():
        for field in fields(SceneInput):
            torch.testing.assert_close(
                getattr(left, field.name), getattr(right, field.name)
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
    assert ask_text(scene)[0] == word("variant", "Rule::Attackers")
    assert printing(names, scene, about(scene)) == ally
    assert word("EventWord", "EntersTapped") in ask_terms(scene)
    position = local_policy.prepare(scene)
    logits, value = local_policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 2

    outcomes = {}
    for action, offer in zip(position.actions, offer_edges(scene), strict=True):
        assert action == offer.offered
        (operand,) = literal_parts(offer)
        assert operand.word is None
        focus = focused_target(offer)
        attacks_player = scene.nodes[focus].kind == word("NodeKind", "Player")
        if attacks_player:
            assert columns(scene, focus)["is_viewer"] == 0
        else:
            assert object_in(scene.nodes[focus], "permanent")
            assert printing(names, scene, focus) == kaito

        branch = env.clone_env()
        branch.step(action)
        entered = observe(branch)
        (token,) = [
            i
            for i, node in enumerate(entered.nodes)
            if object_in(node, "permanent")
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
            if edge.source == token and relation(edge, "Attacks")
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
        (link,) = [e for e in scene.edges if relation(e, "Attached")]
        assert names[scene.nodes[link.source].definition] == "Pacifism"
        assert names[scene.nodes[link.target].definition] == creature
        positions.append(scene)
        endpoints.append((link.source, link.target))

    (aura, first), (same_aura, second) = endpoints
    assert aura == same_aura and first != second
    pair = local_policy.prepare_many(positions)
    programs = local_policy.encode_programs(pair[0].programs)
    torch.testing.assert_close(*(local_policy.encode_nodes(s, programs) for s in pair))
    left, right = local_policy.encode_scenes(pair, programs)
    for node in (aura, first, second):
        assert not torch.allclose(left.nodes[node], right.nodes[node])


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
    (link,) = [e for e in scene.edges if answer(e, "exiled_object")]
    assert names[scene.nodes[link.source].definition] == "Banishing Light"
    assert names[scene.nodes[link.target].definition] == "Gray Ogre"
    assert columns(scene, link.target)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    position = local_policy.prepare(scene)
    card_rows = position.node_card.clone()
    card_rows[link.target] = 0
    programs = local_policy.encode_programs(position.programs)
    intact, blank = local_policy.encode_scenes(
        [position, replace(position, node_card=card_rows)], programs
    )
    assert not torch.allclose(intact.nodes[link.source], blank.nodes[link.source])

    choose(env, "(Disenchant)")
    choose(env, "(Banishing Light)")
    resolve(env)
    scene = observe(env)
    assert not any(answer(e, "exiled_object") for e in scene.edges)
    assert any(
        object_in(node, "permanent") and names[node.definition] == "Gray Ogre"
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
    (link,) = [e for e in scene.edges if relation(e, "Affects")]
    assert names[scene.nodes[link.source].definition] == card
    assert names[scene.nodes[link.target].definition] == "Hill Giant"
