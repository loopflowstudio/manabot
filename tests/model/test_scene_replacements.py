"""Choose the first replacement by its rule and play the resulting event."""

from dataclasses import replace

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names, serialize_observation
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    relation,
    resolve,
    seeded_policy,
    word,
)


def source_node(scene: _Scene, role: str) -> int:
    (node,) = [
        edge.target
        for edge in scene.edges
        if edge.source == scene.ask.holder
        and (
            relation(edge, "Source")
            if role == "Source"
            else answer(
                edge,
                {
                    "PlacedBy": "by",
                    "DiscardController": "discard_controller",
                    "EntersUnder": "controller",
                }[role],
            )
        )
    ]
    return node


policy = pytest.fixture(scope="module")(seeded_policy)


def bolt_replacements() -> managym.Env:
    env = priority_root(
        ("Fated Firepower", "Lightning Bolt"),
        ("Mountain",) * 5 + ("Twinflame Tyrant",),
        mana_floats="all",
    )
    choose(env, "Fated Firepower")
    choose(env, "X = 1")
    resolve(env)
    choose(env, "Lightning Bolt")
    choose(env, "Target Opponent")
    resolve(env)
    return env


def test_bolt_replacement_offers_bind_source_recipient_and_effect(
    policy: ScenePolicy,
) -> None:
    env = bolt_replacements()
    names = definition_names(env)
    viewer = env.current_agent_index()
    assert viewer is not None
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Rule::Replacements")
    assert columns(scene, about(scene))["is_viewer"] == 1
    assert printing(names, scene, source_node(scene, "Source")) == "Lightning Bolt"
    event = ask_terms(scene)
    assert event[0] == word("EventWord", "Damage")
    assert (TOKEN_KINDS["integer"], 3) in event and (TOKEN_KINDS["boolean"], 0) in event
    assert env.observation_for_player(viewer).agent.life == 20

    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits[0] != logits[1]
    # Both offers see the same focus in the control. Their effect words alone
    # must still distinguish adding a fire counter's worth of damage from doubling.
    targets = position.edge_target.clone()
    targets[position.offer_edges] = targets[position.offer_edges[0]].item()
    logits, _ = policy(replace(position, edge_target=targets))
    assert logits[0] != logits[1]
    dealt = {}
    for offer in offer_edges(scene):
        (rule,) = literal_parts(offer)
        source = focused_target(offer)
        assert rule.word is None
        name = printing(names, scene, source)
        if name == "Fated Firepower":
            assert word("variant", "DamageTransform::Add") in rule.text
            (counters,) = [
                text
                for text in scene.nodes[source].programs
                if word("variant", "CounterKind::fire") in text
                and (TOKEN_KINDS["integer"], 1) in text
            ]
            assert (
                word("variant", "CounterKind::fire") in counters
                and (TOKEN_KINDS["integer"], 1) in counters
            )
        else:
            assert word("variant", "DamageTransform::Double") in rule.text
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        dealt[name] = 20 - branch.observation_for_player(viewer).agent.life
    assert dealt == {"Fated Firepower": 8, "Twinflame Tyrant": 7}


def test_counter_order_retains_cause_and_current_amount(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Snakeskin Veil",),
        (
            "Forest",
            "Gray Ogre",
            "Caradora, Heart of Alacria",
            "Yoshimaru, Beloved Companion",
            "Doubling Season",
        ),
    )
    choose(env, "Snakeskin Veil")
    choose(env, "Gray Ogre")
    resolve(env)
    names = definition_names(env)
    viewer = env.current_agent_index()
    assert viewer is not None
    for modified in (False, True):
        scene = observe(env)
        assert printing(names, scene, about(scene)) == "Gray Ogre"
        assert printing(names, scene, source_node(scene, "Source")) == "Snakeskin Veil"
        assert columns(scene, source_node(scene, "PlacedBy"))["is_viewer"] == 1
        event = ask_terms(scene)
        assert event[0] == word("EventWord", "CounterChange")
        assert word("variant", "CounterKind::plus_one_plus_one") in event
        assert word("variant", "EventCause::Effect") in event
        assert (TOKEN_KINDS["integer"], 2 if modified else 1) in event
        assert (TOKEN_KINDS["boolean"], int(modified)) in event
        position = policy.prepare(scene)
        logits, _ = policy(position)
        assert logits.numel() == 2
        name = "Doubling Season" if modified else "Caradora, Heart of Alacria"
        first = next(
            o
            for o in offer_edges(scene)
            if printing(names, scene, focused_target(o)) == name
        )
        env.step(position.actions[first.offered])
    ogre = next(
        p
        for p in env.observation_for_player(viewer).agent_permanents
        if p.characteristics.name == "Gray Ogre"
    )
    assert ogre.plus1_counters == 5


def test_resolved_shield_and_printed_prevention_on_the_same_blocker(
    policy: ScenePolicy,
) -> None:
    blocker_name = "Anti-Venom, Horrifying Healer"
    env = priority_root(
        ("Fleeting Flight",), ("Plains", "Gray Ogre"), opponent=(blocker_name,)
    )
    actor = env.current_agent_index()
    assert actor is not None
    choose(env, "Fleeting Flight")
    choose(env, blocker_name)
    resolve(env)
    projection = serialize_observation(
        env.observation_for_player(1 - actor), include_details=True
    )
    (blocker,) = projection["agent"]["battlefield"]
    (shield,) = (
        effect
        for effect in blocker["effects"]
        if effect["modification"] == "ModifyDamage"
    )
    assert (
        shield["description"] == "Prevent all combat damage that would be dealt to this"
    )
    assert (shield["source"], shield["duration"]) == ("Fleeting Flight", "EndOfTurn")
    # Leave main, begin combat, attack, block and enter the damage step.
    resolve(env)
    resolve(env)
    choose(env, "Attack with")
    resolve(env)
    choose(env, "Block ")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    assert printing(names, scene, about(scene)) == blocker_name
    assert printing(names, scene, source_node(scene, "Source")) == "Gray Ogre"
    event = ask_terms(scene)
    assert (TOKEN_KINDS["integer"], 2) in event and (TOKEN_KINDS["boolean"], 1) in event
    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits[0] != logits[1]
    printed, shield = sorted(offer_edges(scene), key=lambda o: len(literal_parts(o)))
    assert printed.target == shield.target == about(scene)
    (prevention,) = literal_parts(printed)
    assert word("variant", "DamageTransform::PreventAndAddCounters") in prevention.text
    prevention, origin = literal_parts(shield)
    assert word("variant", "ReplacementEffect::ModifyDamage") in prevention.text
    assert word("variant", "DamageRecipient::This") in prevention.text
    assert word("variant", "DamageTransform::PreventAll") in prevention.text
    ((kind, definition),) = origin.text
    assert (
        origin.word == word("field", "source") and kind == TOKEN_KINDS["definition_ref"]
    )
    assert names[definition] == "Fleeting Flight"
    viewer = env.current_agent_index()
    assert viewer is not None
    for offer, expected_counters in ((printed, 3), (shield, 1)):
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        (blocker,) = branch.observation_for_player(viewer).agent_permanents
        assert blocker.characteristics.name == blocker_name
        assert blocker.damage == 0
        assert blocker.plus1_counters == expected_counters


def test_sacrificed_damage_source_keeps_its_last_printing(policy: ScenePolicy) -> None:
    env = priority_root(
        (), ("Fanatical Firebrand", "Twinflame Tyrant", "Tomik, Izzet Sparkmage")
    )
    choose(env, "Fanatical Firebrand")
    choose(env, "Target Opponent")
    resolve(env)
    scene = observe(env)
    source = source_node(scene, "Source")
    assert printing(definition_names(env), scene, source) == "Fanatical Firebrand"
    assert columns(scene, source)["zone"] == 0
    assert any(
        object_in(node, "card")
        and node.definition == scene.nodes[source].definition
        and columns(scene, i)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
        for i, node in enumerate(scene.nodes)
    )
    viewer = env.current_agent_index()
    assert viewer is not None
    position = policy.prepare(scene)
    life_totals = []
    for offer in offer_edges(scene):
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        life_totals.append(branch.observation_for_player(viewer).agent.life)
    assert sorted(life_totals) == [16, 17]


def test_simultaneous_damage_names_each_pending_recipient() -> None:
    env = priority_root(
        ("Pyroclasm",),
        ("Mountain", "Mountain", "Twinflame Tyrant"),
        opponent=("Crystal Barricade", "Savannah Lions", "Gray Ogre"),
    )
    choose(env, "Pyroclasm")
    resolve(env)
    names = definition_names(env)
    viewer = env.current_agent_index()
    assert viewer is not None
    recipients = set()
    for _ in range(2):
        scene = observe(env)
        recipients.add(printing(names, scene, about(scene)))
        assert columns(scene, about(scene))["damage"] == 0
        prevent = next(
            o
            for o in offer_edges(scene)
            if word("variant", "DamageTransform::PreventAll")
            in literal_parts(o)[0].text
        )
        env.step(prevent.offered)
    survivors = env.observation_for_player(viewer).agent_permanents
    assert (
        recipients
        == {p.characteristics.name for p in survivors}
        == {"Savannah Lions", "Gray Ogre"}
    )
    assert all(p.damage == 0 for p in survivors)


def test_discard_order_names_the_cost_and_both_militants(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Seize the Spoils", "Lightning Bolt"),
        ("Mountain",) * 3 + ("Dryad Militant",),
        opponent=("Dryad Militant",),
    )
    choose(env, "Seize the Spoils")
    choose(env, "Lightning Bolt")
    scene = observe(env)
    names = definition_names(env)
    assert printing(names, scene, about(scene)) == "Lightning Bolt"
    assert columns(scene, about(scene))["zone"] == int(managym.ZoneEnum.HAND) + 1
    assert printing(names, scene, source_node(scene, "Source")) == "Seize the Spoils"
    assert columns(scene, source_node(scene, "DiscardController"))["is_viewer"] == 1
    event = ask_terms(scene)
    assert event[0] == word("EventWord", "ZoneMove")
    assert event.index(word("variant", "ZoneType::Hand")) < event.index(
        word("variant", "ZoneType::Graveyard")
    )
    assert (
        word("EventWord", "Discard") in event
        and word("variant", "EventCause::Cost") in event
    )

    position = policy.prepare(scene)
    scores, _ = policy(position)
    assert scores.numel() == 2 and torch.isfinite(scores).all()
    assert {
        columns(scene, focused_target(o))["viewer_controls"] for o in offer_edges(scene)
    } == {
        0,
        1,
    }
    for offer in offer_edges(scene):
        assert printing(names, scene, focused_target(offer)) == "Dryad Militant"
        assert (
            word("variant", "ReplacementEffect::GraveyardInstead")
            in literal_parts(offer)[0].text
        )
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        view = branch.observation_for_player(0)
        assert any(
            c.zone == managym.ZoneEnum.EXILE
            and c.characteristics.name == "Lightning Bolt"
            for c in view.agent_cards
        )


@pytest.mark.parametrize("creatures", [1, 2])
def test_pending_rat_count_and_entry_match_the_created_tokens(
    policy: ScenePolicy, creatures: int
) -> None:
    env = priority_root(
        ("Revenge of the Rats",),
        ("Swamp",) * 4
        + ("Gray Ogre",) * creatures
        + ("Doubling Season", "Quina, Qu Gourmet"),
    )
    edits = [
        managym.GameStateEdit.move_permanent(p.id)
        for p in env.observation_for_player(0).agent_permanents
        if p.characteristics.name == "Gray Ogre"
    ]
    env = env.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=edits))
    choose(env, "Revenge of the Rats")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    assert columns(scene, about(scene))["is_viewer"] == 1
    assert printing(names, scene, source_node(scene, "Source")) == "Revenge of the Rats"
    event = ask_terms(scene)
    assert event[0] == word("EventWord", "CreateTokens")
    (token,) = [value for kind, value in event if kind == TOKEN_KINDS["definition_ref"]]
    assert names[token] == "Rat Token"
    assert (TOKEN_KINDS["integer"], creatures) in event
    assert word("EventWord", "EntersTapped") in event
    position = policy.prepare(scene)
    scores, _ = policy(position)
    assert scores.numel() == 2 and torch.isfinite(scores).all()
    assert {printing(names, scene, focused_target(o)) for o in offer_edges(scene)} == {
        "Doubling Season",
        "Quina, Qu Gourmet",
    }
    frogs_seen = set()
    for offer in offer_edges(scene):
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        tokens = [
            p for p in branch.observation_for_player(0).agent_permanents if p.is_token
        ]
        rats = [p for p in tokens if p.characteristics.name == "Rat Token"]
        frogs = [p for p in tokens if p.characteristics.name == "Frog Token"]
        assert len(rats) == 2 * creatures
        assert all(p.tapped for p in rats)
        assert len(rats) + len(frogs) == len(tokens)
        frogs_seen.add(len(frogs))
    assert frogs_seen == {1, 2}


def test_each_lifelink_gain_names_its_own_damage_source(policy: ScenePolicy) -> None:
    env = priority_root(
        (),
        ("Healer's Hawk", "Vampire Nighthawk")
        + ("Angel of Vitality", "The Wind Crystal"),
    )
    env.scenario_set_life(0, 24)
    env.scenario_refresh()
    resolve(env)
    resolve(env)
    names = definition_names(env)
    for _ in range(3):
        scene = observe(env)
        choose(
            env,
            "Do not attack"
            if printing(names, scene, about(scene)) == "Angel of Vitality"
            else "Attack with",
        )
    resolve(env)
    resolve(env)

    gains = {}
    expected_life = 24
    for _ in range(2):
        scene = observe(env)
        assert columns(scene, about(scene))["life"] == 24
        assert env.observation_for_player(0).opponent.life == 20
        source = printing(names, scene, source_node(scene, "Source"))
        event = ask_terms(scene)
        assert (
            event[0] == word("EventWord", "LifeChange")
            and word("EventWord", "Lifelink") in event
        )
        (amount,) = [value for kind, value in event if kind == TOKEN_KINDS["integer"]]
        gains[source] = amount
        position = policy.prepare(scene)
        scores, _ = policy(position)
        assert scores.numel() == 2 and torch.isfinite(scores).all()
        assert len({focused_target(o) for o in offer_edges(scene)}) == 2
        offers = offer_edges(scene)
        assert {printing(names, scene, focused_target(o)) for o in offers} == {
            "Angel of Vitality",
            "The Wind Crystal",
        }
        for offer in offers:
            assert (
                word("variant", "ReplacementEffect::ModifyLifeGain")
                in literal_parts(offer)[0].text
            )
        chosen = offers[0]
        angel_first = (
            printing(names, scene, focused_target(chosen)) == "Angel of Vitality"
        )
        expected_life += (amount + 1) * 2 if angel_first else amount * 2 + 1
        env.step(position.actions[chosen.offered])
    assert gains == {"Healer's Hawk": 1, "Vampire Nighthawk": 2}
    view = env.observation_for_player(0)
    assert (view.agent.life, view.opponent.life) == (expected_life, 17)


def test_creation_of_copies_keeps_the_creature_and_copy_exceptions(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Electroduplicate",),
        ("Mountain",) * 3 + ("Gray Ogre",) + ("Doubling Season", "Quina, Qu Gourmet"),
    )
    choose(env, "Electroduplicate")
    choose(env, "Gray Ogre")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    event = ask_terms(scene)
    assert event[0] == word("EventWord", "CreateTokens")
    assert [
        names[value] for kind, value in event if kind == TOKEN_KINDS["definition_ref"]
    ] == ["Gray Ogre"]
    assert word("variant", "Modification::AddKeywords") in event
    assert word("variant", "Modification::GrantTriggered") in event
    position = policy.prepare(scene)
    scores, _ = policy(position)
    env.step(position.actions[int(scores.argmax())])
    tokens = [p for p in env.observation_for_player(0).agent_permanents if p.is_token]
    copies = [p for p in tokens if p.characteristics.name == "Gray Ogre"]
    assert len(copies) == 2
    assert all(p.characteristics.keywords.haste for p in copies)
    frogs = [p for p in tokens if p.characteristics.name == "Frog Token"]
    assert len(frogs) in (1, 2) and len(copies) + len(frogs) == len(tokens)


def test_direct_life_gain_keeps_the_resolving_ability_as_source(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        (),
        ("Vampire Neonate", "Swamp", "Swamp")
        + ("Angel of Vitality", "The Wind Crystal"),
    )
    choose(env, "Vampire Neonate")
    resolve(env)
    scene = observe(env)
    assert columns(scene, about(scene))["is_viewer"] == 1
    assert (
        printing(definition_names(env), scene, source_node(scene, "Source"))
        == "Vampire Neonate"
    )
    event = ask_terms(scene)
    assert event == [word("EventWord", "LifeChange"), (TOKEN_KINDS["integer"], 1)]
    position = policy.prepare(scene)
    outcomes = []
    for offer in offer_edges(scene):
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        view = branch.observation_for_player(0)
        outcomes.append((view.agent.life, view.opponent.life))
    assert sorted(outcomes) == [(23, 19), (24, 19)]
