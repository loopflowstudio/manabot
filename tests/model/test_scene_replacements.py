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
from tests.fixtures.scene_rows import columns, resolve, word


def variant(name: str) -> tuple[int, int]:
    return TOKEN_KINDS["variant"], managym.catalog_token_value(name)


def printing(names: dict[int, str], scene: _Scene, row: int) -> str:
    definition = scene.rows[row].definition
    assert definition is not None
    return names[definition]


def source_row(scene: _Scene, role: str) -> int:
    (row,) = [
        arrow.target
        for arrow in scene.arrows
        if arrow.source == len(scene.rows) - 1 and arrow.role == word("ArrowRole", role)
    ]
    return row


@pytest.fixture(scope="module")
def policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4)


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
    assert printing(names, scene, source_row(scene, "Source")) == "Lightning Bolt"
    (event,) = scene.rows[-1].programs
    assert event[0] == word("EventWord", "Damage")
    assert (TOKEN_KINDS["integer"], 3) in event and (TOKEN_KINDS["boolean"], 0) in event
    assert env.observation_for_player(viewer).agent.life == 20

    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits[0] != logits[1]
    # Both offers see the same focus in the control. Their effect words alone
    # must still distinguish adding a fire counter's worth of damage from doubling.
    logits, _ = policy(replace(position, focus_row=position.focus_row[:1].expand(2)))
    assert logits[0] != logits[1]
    dealt = {}
    for offer in scene.offers:
        (rule,) = offer.operands
        (source,) = offer.focus
        assert rule.role == word("OfferRole", "ApplyReplacement")
        name = printing(names, scene, source)
        if name == "Fated Firepower":
            assert variant("DamageTransform::Add") in rule.program
            (counters,) = scene.rows[source].programs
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
        assert printing(names, scene, source_row(scene, "Source")) == "Snakeskin Veil"
        assert columns(scene, source_row(scene, "PlacedBy"))["is_viewer"] == 1
        (event,) = scene.rows[-1].programs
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
    assert printing(names, scene, source_row(scene, "Source")) == "Gray Ogre"
    (event,) = scene.rows[-1].programs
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
    source = source_row(scene, "Source")
    assert printing(definition_names(env), scene, source) == "Fanatical Firebrand"
    assert columns(scene, source)["zone"] == 0
    assert any(
        row.kind == word("RowKind", "Card")
        and row.definition == scene.rows[source].definition
        and columns(scene, i)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
        for i, row in enumerate(scene.rows)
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
