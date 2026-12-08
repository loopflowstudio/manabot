"""Score paid casts from resolving abilities and follow their native payment."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import (
    capture_text_decision,
    priority_root,
    reset_to_first_main,
)
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    offer_edges,
    printing,
    relation,
    resolve,
    seeded_policy,
    word,
)

policy = pytest.fixture(scope="module")(seeded_policy)


@torch.no_grad()
def score(policy: ScenePolicy, scene: _Scene) -> tuple[int, ...]:
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert prepared.actions == tuple(range(len(offer_edges(scene))))
    assert logits.shape == (len(offer_edges(scene)),)
    assert logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == len(offer_edges(scene))
    return prepared.actions


def pay_and_stack(
    env: managym.Env,
    policy: ScenePolicy,
    price: list[tuple[int, int]],
    name: str,
    paid: int,
) -> tuple[_Scene, _Scene]:
    paying = observe(env)
    assert ask_text(paying)[0] == word("variant", "CostComponent::Mana")
    assert ask_terms(paying) == price
    (payment,) = [
        o
        for o in offer_edges(paying)
        if literal_parts(o)[0].word == word("variant", "Action::PayCost")
    ]
    env.step(score(policy, paying)[payment.offered])
    (spell,) = env.decision_observation().stack_objects
    assert spell.characteristics is not None and spell.characteristics.name == name
    assert spell.mana_spent == paid
    stacked = observe(env)
    assert columns(stacked, about(stacked))["stack_depth"] == 1
    return paying, stacked


def enter_combat(env: managym.Env) -> None:
    for _ in range(4):
        choose(env, "Pass priority")


def test_chandra_scores_paid_exile_cast_or_damage(policy: ScenePolicy) -> None:
    chandra, ogre = "Chandra, Torch of Defiance", "Gray Ogre"
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {chandra: 1, ogre: 40, "Mountain": 3}
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [managym.PlayerConfig(name, deck) for name in ("a", "b")],
            mana_floats=("all", "all"),
        ),
    )
    for name in (chandra, "Mountain", "Mountain", "Mountain"):
        env.scenario_force_battlefield(actor, name, ready=True)
    env.scenario_refresh()
    names = definition_names(env)
    choose(env, "Exile the top 1 cards")
    resolve(env)

    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    assert printing(names, scene, about(scene)) == chandra
    cast, decline = offer_edges(scene)
    card = focused_target(cast)
    assert printing(names, scene, card) == ogre
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    assert any(
        answer(e, "from") and e.source == scene.ask.holder and e.target == card
        for e in scene.edges
    )
    body, price = literal_parts(cast)
    assert body.word == word("variant", "Action::CastSpell")
    assert price.word == word("variant", "Action::PayCost")
    (outcome,) = literal_parts(decline)
    assert outcome.word == word("variant", "Action::Decline")
    assert word("variant", "Effect::DealDamageToPlayer") in outcome.text
    assert (TOKEN_KINDS["integer"], 2) in outcome.text
    actions = score(policy, scene)

    branch = env.clone_env()
    branch.step(actions[decline.offered])
    after = branch.observation_for_player(actor)
    assert after.opponent.life == 18 and not after.stack_objects
    assert any(
        c.characteristics.name == ogre and c.zone == managym.ZoneEnum.EXILE
        for c in after.agent_cards
    )

    env.step(actions[cast.offered])
    pay_and_stack(env, policy, price.text, ogre, 3)
    resolve(env)
    after = env.observation_for_player(actor)
    assert after.opponent.life == 20
    assert any(p.characteristics.name == ogre for p in after.agent_permanents)


def test_bilbo_scores_reduced_adventure_and_retains_exile_replacement(
    policy: ScenePolicy,
) -> None:
    bilbo, smaug, ogre = (
        "Bilbo, Thief in the Night",
        "Smaug, the Great Calamity",
        "Gray Ogre",
    )
    env = priority_root(
        (), (bilbo, smaug) + ("Mountain",) * 4, opponent=(ogre,), mana_floats="all"
    )
    root = env.decision_observation()
    actor = root.agent.player_index
    (dragon,) = [p.id for p in root.agent_permanents if p.characteristics.name == smaug]
    env.edit_game_state([managym.GameStateEdit.move_permanent(dragon)])
    enter_combat(env)
    choose(env, "Attack with")
    resolve(env)

    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    assert printing(names, scene, about(scene)) == bilbo
    assert word("variant", "ZoneType::Graveyard") in ask_terms(scene)
    cast, decline = offer_edges(scene)
    card = focused_target(cast)
    assert printing(names, scene, card) == smaug
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
    body, face, price, replacement = literal_parts(cast)
    assert [p.word for p in literal_parts(cast)] == [
        word("variant", "Action::CastSpell"),
        word("field", "face"),
        word("variant", "Action::PayCost"),
        word("field", "permission"),
    ]
    assert face.text == [
        (TOKEN_KINDS["field"], managym.catalog_token_value("adventure"))
    ]
    assert word("variant", "ReplacementEffect::GraveyardInstead") in replacement.text
    assert word("variant", "Redirect::Exile") in replacement.text
    actions = score(policy, scene)

    branch = env.clone_env()
    branch.step(actions[decline.offered])
    after = branch.observation_for_player(actor)
    assert not after.stack_objects
    assert any(
        c.characteristics.name == smaug and c.zone == managym.ZoneEnum.GRAVEYARD
        for c in after.agent_cards
    )

    env.step(actions[cast.offered])
    target = observe(env)
    assert ask_text(target)
    choose(env, ogre)
    paying, stacked = pay_and_stack(env, policy, price.text, "Spew Flame", 4)
    for view in (target, paying, stacked):
        assert view.nodes[about(view)].programs[:3] == [
            body.text,
            face.text,
            replacement.text,
        ]
    resolve(env)
    choose(env, "Exile instead")
    after = env.observation_for_player(actor)
    assert not after.opponent_permanents and not after.stack_objects
    (exiled,) = [c for c in after.agent_cards if c.characteristics.name == smaug]
    assert exiled.zone == managym.ZoneEnum.EXILE and not exiled.cast_permissions


def test_rioter_scores_only_the_ally_linked_to_the_attacker(
    policy: ScenePolicy,
) -> None:
    rioter, ty_lee, suki = (
        "Boiling Rock Rioter",
        "Ty Lee, Chi Blocker",
        "Suki, Courageous Rescuer",
    )
    env = priority_root(
        (), (rioter, rioter, ty_lee, suki, "Island", "Mountain"), mana_floats="all"
    )
    root = env.decision_observation()
    actor = root.agent.player_index
    rioters = [p.id for p in root.agent_permanents if p.characteristics.name == rioter]
    env.edit_game_state(
        [
            managym.GameStateEdit.move_permanent(p.id)
            for p in root.agent_permanents
            if p.characteristics.name in (ty_lee, suki)
        ]
    )
    for pid, ally in zip(rioters, (ty_lee, suki), strict=True):
        (activate,) = [
            i
            for i, a in enumerate(env.decision_observation().action_space.actions)
            if a.ability_index == 0 and a.focus == [pid]
        ]
        env.step(activate)
        choose(env, ally)
        choose(env, f"({rioter})")  # Tap an Ally to pay.
        resolve(env)
        env.edit_game_state(
            [managym.GameStateEdit.set_tapped(p, False) for p in rioters]
        )
    enter_combat(env)
    for _ in rioters:
        (attack,) = [
            i
            for i, a in enumerate(env.decision_observation().action_space.actions)
            if a.declared == (a.focus == rioters[:1])
        ]
        env.step(attack)
    choose(env, "You may cast a Ally")  # Stack the cast trigger below Firebending.
    resolve(env)
    resolve(env)

    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    assert word("variant", "ZoneType::Exile") in ask_terms(scene)
    (attacker,) = [
        e.target
        for e in scene.edges
        if e.source == about(scene) and relation(e, "Source")
    ]
    assert printing(names, scene, attacker) == rioter
    holds = {
        printing(names, scene, e.target): e.source
        for e in scene.edges
        if answer(e, "exiled_object")
    }
    assert holds.keys() == {ty_lee, suki}
    assert holds[ty_lee] == attacker and holds[suki] != attacker
    cast, decline = offer_edges(scene)
    card = focused_target(cast)
    assert printing(names, scene, card) == ty_lee
    assert decline.target == decline.source and literal_parts(decline)[0].word == word(
        "variant", "Action::Decline"
    )
    _, price = literal_parts(cast)
    assert price.word == word("variant", "Action::PayCost")
    actions = score(policy, scene)

    branch = env.clone_env()
    branch.step(actions[decline.offered])
    after = branch.observation_for_player(actor)
    assert not after.stack_objects
    assert {
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.EXILE
    } == {ty_lee, suki}

    env.step(actions[cast.offered])
    pay_and_stack(env, policy, price.text, ty_lee, 3)
    resolve(env)
    after = env.observation_for_player(actor)
    assert any(p.characteristics.name == ty_lee for p in after.agent_permanents)
    assert {
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.EXILE
    } == {suki}


def test_turtles_forever_candidates_keep_their_library_zone_and_stay_private() -> None:
    legends = (
        "Leonardo, Leader in Blue",
        "Dark Leo & Shredder",
        "Kenrith, the Returned King",
        "Bilbo, Thief in the Night",
    )
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {name: 5 for name in legends} | {"Plains": 30, "Turtles Forever": 1}
    actor = reset_to_first_main(
        env, managym.GameSetup([managym.PlayerConfig(n, deck) for n in "ab"])
    )
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, "Turtles Forever")
    for _ in range(4):
        env.scenario_force_battlefield(actor, "Plains", ready=True)
    env.scenario_refresh()
    choose(env, "Cast")
    while capture_text_decision(env).actions[0].description == "Pass priority":
        choose(env, "Pass priority")

    scene = observe(env)
    *candidates, _decline = offer_edges(scene)
    assert len(candidates) == 20
    library = int(managym.ZoneEnum.LIBRARY) + 1
    assert {columns(scene, focused_target(o))["zone"] for o in candidates} == {library}
    seen = env.observation_for_player(1 - actor)
    assert not [c for c in seen.opponent_cards if c.zone == managym.ZoneEnum.LIBRARY]


def test_turtles_forever_searches_library_and_outside_game_together() -> None:
    inside = ("Leonardo, Leader in Blue", "Dark Leo & Shredder")
    outside = ("Kenrith, the Returned King", "Bilbo, Thief in the Night")
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {name: 5 for name in inside} | {"Plains": 30, "Turtles Forever": 1}
    sideboard = {name: 5 for name in outside}
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [managym.PlayerConfig(n, deck, sideboard) for n in "ab"]
        ),
    )
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, "Turtles Forever")
    for _ in range(4):
        env.scenario_force_battlefield(actor, "Plains", ready=True)
    env.scenario_refresh()
    choose(env, "Cast")
    while capture_text_decision(env).actions[0].description == "Pass priority":
        choose(env, "Pass priority")

    scene = observe(env)
    *candidates, _decline = offer_edges(scene)
    # Library copies are distinct objects; outside-game copies collapse to one
    # candidate per printing.
    assert len(candidates) == 12
    zones = [columns(scene, focused_target(o))["zone"] for o in candidates]
    library = int(managym.ZoneEnum.LIBRARY) + 1
    assert zones.count(library) == 10
    assert zones.count(0) == 2
    seen = env.observation_for_player(1 - actor)
    assert not [c for c in seen.opponent_cards if c.zone == managym.ZoneEnum.LIBRARY]
