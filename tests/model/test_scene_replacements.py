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
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import columns, resolve, word


def variant(name: str) -> tuple[int, int]:
    return TOKEN_KINDS["variant"], managym.catalog_token_value(name)


def printing(names: dict[int, str], scene: _Scene, node: int) -> str:
    definition = scene.nodes[node].definition
    assert definition is not None
    return names[definition]


def source_node(scene: _Scene, role: str) -> int:
    (node,) = [
        edge.target
        for edge in scene.edges
        if edge.source == len(scene.nodes) - 1 and edge.role == word("EdgeRole", role)
    ]
    return node


@pytest.fixture(scope="module")
def policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4).eval()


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
    assert scene.prompt_kind == word("PromptKind", "OrderReplacement")
    assert scene.about is not None and columns(scene, scene.about)["is_viewer"] == 1
    assert printing(names, scene, source_node(scene, "Source")) == "Lightning Bolt"
    (event,) = scene.nodes[-1].programs
    assert event[0] == word("EventWord", "Damage")
    assert (TOKEN_KINDS["integer"], 3) in event and (TOKEN_KINDS["boolean"], 0) in event
    assert env.observation_for_player(viewer).agent.life == 20

    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits[0] != logits[1]
    # Both offers see the same focus in the control. Their effect words alone
    # must still distinguish adding a fire counter's worth of damage from doubling.
    logits, _ = policy(replace(position, focus_node=position.focus_node[:1].expand(2)))
    assert logits[0] != logits[1]
    dealt = {}
    for offer in scene.offers:
        (rule,) = offer.operands
        (source,) = offer.focus
        assert rule.role == word("OfferRole", "ApplyReplacement")
        name = printing(names, scene, source)
        if name == "Fated Firepower":
            assert variant("DamageTransform::Add") in rule.program
            (counters,) = scene.nodes[source].programs
            assert (
                variant("CounterKind::fire") in counters
                and (TOKEN_KINDS["integer"], 1) in counters
            )
        else:
            assert variant("DamageTransform::Double") in rule.program
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        dealt[name] = 20 - branch.observation_for_player(viewer).agent.life
    assert dealt == {"Fated Firepower": 8, "Twinflame Tyrant": 7}


def test_counter_order_retains_cause_and_current_amount(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Snakeskin Veil",),
        (
            "Forest",
            "Gray Ogre",
            "Caradora, Heart of Alacria",
            "Doubling Season",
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
        assert (
            scene.about is not None
            and printing(names, scene, scene.about) == "Gray Ogre"
        )
        assert printing(names, scene, source_node(scene, "Source")) == "Snakeskin Veil"
        assert columns(scene, source_node(scene, "PlacedBy"))["is_viewer"] == 1
        (event,) = scene.nodes[-1].programs
        assert event[0] == word("EventWord", "CounterChange")
        assert variant("CounterKind::plus_one_plus_one") in event
        assert variant("EventCause::Effect") in event
        assert (TOKEN_KINDS["integer"], 2 if modified else 1) in event
        assert (TOKEN_KINDS["boolean"], int(modified)) in event
        position = policy.prepare(scene)
        logits, _ = policy(position)
        assert logits.numel() == (2 if modified else 3)
        name = "Doubling Season" if modified else "Caradora, Heart of Alacria"
        first = next(
            o for o in scene.offers if printing(names, scene, o.focus[0]) == name
        )
        env.step(position.actions[first.action])
    ogre = next(
        p
        for p in env.observation_for_player(viewer).agent_permanents
        if p.characteristics.name == "Gray Ogre"
    )
    assert ogre.plus1_counters == 8


def test_resolved_shield_and_printed_prevention_on_the_same_blocker(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Fleeting Flight",), ("Plains", "Gray Ogre"), opponent=("Fog Bank",)
    )
    choose(env, "Fleeting Flight")
    choose(env, "Fog Bank")
    resolve(env)
    # Leave main, begin combat, attack, block and enter the damage step.
    resolve(env)
    resolve(env)
    choose(env, "Attack with")
    resolve(env)
    choose(env, "Block ")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    assert scene.about is not None and printing(names, scene, scene.about) == "Fog Bank"
    assert printing(names, scene, source_node(scene, "Source")) == "Gray Ogre"
    (event,) = scene.nodes[-1].programs
    assert (TOKEN_KINDS["integer"], 2) in event and (TOKEN_KINDS["boolean"], 1) in event
    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits[0] != logits[1]
    printed, shield = sorted(scene.offers, key=lambda o: len(o.operands))
    assert printed.focus == shield.focus == [scene.about]
    (prevention,) = printed.operands
    assert variant("DamageTransform::PreventAll") in prevention.program
    prevention, origin = shield.operands
    assert variant("ReplacementEffect::PreventCombatDamage") in prevention.program
    ((kind, definition),) = origin.program
    assert (
        origin.role == word("OfferRole", "CreatedBy")
        and kind == TOKEN_KINDS["definition_ref"]
    )
    assert names[definition] == "Fleeting Flight"
    viewer = env.current_agent_index()
    assert viewer is not None
    for offer in scene.offers:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        (blocker,) = branch.observation_for_player(viewer).agent_permanents
        assert blocker.characteristics.name == "Fog Bank" and blocker.damage == 0


def test_sacrificed_damage_source_keeps_its_last_printing(policy: ScenePolicy) -> None:
    env = priority_root(
        (), ("Fanatical Firebrand", "Twinflame Tyrant", "Twinflame Tyrant")
    )
    choose(env, "Fanatical Firebrand")
    choose(env, "Target Opponent")
    resolve(env)
    scene = observe(env)
    source = source_node(scene, "Source")
    assert printing(definition_names(env), scene, source) == "Fanatical Firebrand"
    assert columns(scene, source)["zone"] == 0
    assert any(
        node.kind == word("NodeKind", "Card")
        and node.definition == scene.nodes[source].definition
        and columns(scene, i)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
        for i, node in enumerate(scene.nodes)
    )
    viewer = env.current_agent_index()
    assert viewer is not None
    position = policy.prepare(scene)
    for offer in scene.offers:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        assert branch.observation_for_player(viewer).agent.life == 16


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
        assert scene.about is not None
        recipients.add(printing(names, scene, scene.about))
        assert columns(scene, scene.about)["damage"] == 0
        prevent = next(
            o
            for o in scene.offers
            if variant("DamageTransform::PreventAll") in o.operands[0].program
        )
        env.step(prevent.action)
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
    assert (
        scene.about is not None
        and printing(names, scene, scene.about) == "Lightning Bolt"
    )
    assert columns(scene, scene.about)["zone"] == int(managym.ZoneEnum.HAND) + 1
    assert printing(names, scene, source_node(scene, "Source")) == "Seize the Spoils"
    assert columns(scene, source_node(scene, "DiscardController"))["is_viewer"] == 1
    (event,) = scene.nodes[-1].programs
    assert event[0] == word("EventWord", "ZoneMove")
    assert event.index(variant("ZoneType::Hand")) < event.index(
        variant("ZoneType::Graveyard")
    )
    assert (
        word("EventWord", "Discard") in event and variant("EventCause::Cost") in event
    )

    position = policy.prepare(scene)
    scores, _ = policy(position)
    assert scores.numel() == 2 and torch.isfinite(scores).all()
    assert {columns(scene, o.focus[0])["viewer_controls"] for o in scene.offers} == {
        0,
        1,
    }
    for offer in scene.offers:
        assert printing(names, scene, offer.focus[0]) == "Dryad Militant"
        assert (
            variant("ReplacementEffect::GraveyardInstead") in offer.operands[0].program
        )
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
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
        ("Swamp",) * 4 + ("Gray Ogre",) * creatures + ("Doubling Season",) * 2,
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
    assert scene.about is not None and columns(scene, scene.about)["is_viewer"] == 1
    assert printing(names, scene, source_node(scene, "Source")) == "Revenge of the Rats"
    (event,) = scene.nodes[-1].programs
    assert event[0] == word("EventWord", "CreateTokens")
    (token,) = [value for kind, value in event if kind == TOKEN_KINDS["definition_ref"]]
    assert names[token] == "Rat Token"
    assert (TOKEN_KINDS["integer"], creatures) in event
    assert word("EventWord", "EntersTapped") in event
    position = policy.prepare(scene)
    scores, _ = policy(position)
    assert scores.numel() == 2 and torch.isfinite(scores).all()
    for offer in scene.offers:
        assert printing(names, scene, offer.focus[0]) == "Doubling Season"
        assert variant("ReplacementEffect::MultiplyTokens") in offer.operands[0].program
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        rats = [
            p for p in branch.observation_for_player(0).agent_permanents if p.is_token
        ]
        assert len(rats) == 4 * creatures
        assert all(p.tapped and p.characteristics.name == "Rat Token" for p in rats)


def test_each_lifelink_gain_names_its_own_damage_source(policy: ScenePolicy) -> None:
    env = priority_root(
        (), ("Healer's Hawk", "Vampire Nighthawk") + ("Angel of Vitality",) * 2
    )
    env.scenario_set_life(0, 24)
    env.scenario_refresh()
    resolve(env)
    resolve(env)
    names = definition_names(env)
    for _ in range(4):
        scene = observe(env)
        assert scene.about is not None
        choose(
            env,
            "Do not attack"
            if printing(names, scene, scene.about) == "Angel of Vitality"
            else "Attack with",
        )
    resolve(env)
    resolve(env)

    gains = {}
    for _ in range(2):
        scene = observe(env)
        assert scene.about is not None and columns(scene, scene.about)["life"] == 24
        assert env.observation_for_player(0).opponent.life == 20
        source = printing(names, scene, source_node(scene, "Source"))
        (event,) = scene.nodes[-1].programs
        assert (
            event[0] == word("EventWord", "LifeChange")
            and word("EventWord", "Lifelink") in event
        )
        (amount,) = [value for kind, value in event if kind == TOKEN_KINDS["integer"]]
        gains[source] = amount
        position = policy.prepare(scene)
        scores, _ = policy(position)
        assert scores.numel() == 2 and torch.isfinite(scores).all()
        assert len({o.focus[0] for o in scene.offers}) == 2
        for offer in scene.offers:
            assert printing(names, scene, offer.focus[0]) == "Angel of Vitality"
            assert (
                variant("ReplacementEffect::ModifyLifeGain")
                in offer.operands[0].program
            )
        env.step(position.actions[int(scores.argmax())])
    assert gains == {"Healer's Hawk": 1, "Vampire Nighthawk": 2}
    view = env.observation_for_player(0)
    assert (view.agent.life, view.opponent.life) == (31, 17)


def test_creation_of_copies_keeps_the_creature_and_copy_exceptions(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Electroduplicate",),
        ("Mountain",) * 3 + ("Gray Ogre",) + ("Doubling Season",) * 2,
    )
    choose(env, "Electroduplicate")
    choose(env, "Gray Ogre")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    (event,) = scene.nodes[-1].programs
    assert event[0] == word("EventWord", "CreateTokens")
    assert [
        names[value] for kind, value in event if kind == TOKEN_KINDS["definition_ref"]
    ] == ["Gray Ogre"]
    assert variant("Modification::AddKeywords") in event
    assert variant("Modification::GrantTriggered") in event
    position = policy.prepare(scene)
    scores, _ = policy(position)
    env.step(position.actions[int(scores.argmax())])
    copies = [p for p in env.observation_for_player(0).agent_permanents if p.is_token]
    assert len(copies) == 4
    assert all(
        p.characteristics.name == "Gray Ogre" and p.characteristics.keywords.haste
        for p in copies
    )


def test_direct_life_gain_keeps_the_resolving_ability_as_source(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        (), ("Vampire Neonate", "Swamp", "Swamp") + ("Angel of Vitality",) * 2
    )
    choose(env, "Vampire Neonate")
    resolve(env)
    scene = observe(env)
    assert scene.about is not None and columns(scene, scene.about)["is_viewer"] == 1
    assert (
        printing(definition_names(env), scene, source_node(scene, "Source"))
        == "Vampire Neonate"
    )
    (event,) = scene.nodes[-1].programs
    assert event == [word("EventWord", "LifeChange"), (TOKEN_KINDS["integer"], 1)]
    position = policy.prepare(scene)
    for offer in scene.offers:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        view = branch.observation_for_player(0)
        assert (view.agent.life, view.opponent.life) == (23, 19)
