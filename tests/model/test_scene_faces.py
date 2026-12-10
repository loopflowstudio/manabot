"""Follow alternate faces from a legal offer to the zone their spell reaches."""

from dataclasses import fields, replace
import json

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.observation import ObservationSpace, column
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.semantic.text_observation import capture_text_decision
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.observation_rows import observation_arrays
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
    tokens_in_program,
    word,
)
from tests.model.scene_reference import reference_catalog

CAST_FROM_EXILE = [word("field", "cast_from"), word("variant", "ZoneType::Exile")]


def programs_about(scene: _Scene) -> list[list[tuple[int, int]]]:
    return scene.nodes[about(scene)].programs


policy = pytest.fixture(scope="module")(seeded_policy)


def test_disturb_mana_value_at_target_payment_and_stack() -> None:
    env = priority_root(
        ("Lightning Bolt",),
        ("Drogskol Infantry", "Gray Ogre", "Mountain")
        + ("Plains",) * 2
        + ("Island",) * 3,
        mana_floats="all",
    )
    choose(env, "Lightning Bolt")
    choose(env, "Drogskol Infantry")
    resolve(env)

    for land in ("Plains", "Plains", "Island", "Island", "Island"):
        choose(env, f"({land})")
    choose(env, "Drogskol Armaments")
    targeting = observe(env, card_frames=True)
    choose(env, "Gray Ogre")
    payment = observe(env, card_frames=True)
    for _ in range(3):
        choose(env, "Spend {U}")
    stacked = observe(env, card_frames=True)

    names = definition_names(env)
    # The spell is on top of the stack from its announcement (CR 601.2a).
    for scene, depth in ((targeting, 1), (payment, 1), (stacked, 1)):
        node = about(scene)
        assert printing(names, scene, node) == "Drogskol Armaments"
        frame = columns(scene, node)
        assert frame["mana_value"] == 2
        assert frame["stack_depth"] == depth
        assert frame["is_enchantment"] == 1

    space = ObservationSpace()
    for viewer in (0, 1):
        observation = env.observation_for_player(viewer)
        [spell] = observation.stack_objects
        assert spell.characteristics is not None
        assert spell.characteristics.name == "Drogskol Armaments"
        assert spell.characteristics.mana_cost.mana_value == 0
        assert spell.effective_mana_value == 2
        row = observation_arrays(space, observation)["stack"][0]
        assert row[column("stack", "mana_value")] == 0.0
        assert row[column("stack", "effective_mana_value")] == pytest.approx(0.2)

        wire = observation.toJSON()
        data = json.loads(wire)
        [entry] = data["stack_objects"]
        assert entry["effective_mana_value"] == 2
        restored = managym.Observation.from_json(wire)
        assert restored.stack_objects[0].effective_mana_value == 2
        assert restored.toJSON() == wire
        del entry["effective_mana_value"]
        legacy = managym.Observation.from_json(json.dumps(data))
        assert legacy.stack_objects[0].effective_mana_value == 0
        assert json.loads(legacy.toJSON()) == data

    first = env.current_agent_index()
    assert first is not None
    for viewer in (first, 1 - first):
        assert env.current_agent_index() == viewer
        lines = capture_text_decision(env).text.splitlines()
        [spell_line] = [
            line for line in lines if line.startswith("S1 (Drogskol Armaments):")
        ]
        [definition] = [line for line in lines if " — Drogskol Armaments." in line]
        assert "mana value 2" in spell_line and "; cost " not in spell_line
        assert "no mana cost" in definition
        if viewer == first:
            choose(env, "Pass priority")


def test_cascade_offers_both_faces_of_regent_and_declining(policy: ScenePolicy) -> None:
    # Regent is the only nonland in the library cheaper than Torrent.
    env = priority_root(("Volcanic Torrent", "Scavenger Regent"), ("Mountain",) * 5)
    actor = env.current_agent_index()
    assert actor is not None
    before = env.observation_for_player(actor).agent.zone_counts[
        managym.ZoneEnum.LIBRARY
    ]
    choose(env, "Volcanic Torrent")
    resolve(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    assert (TOKEN_KINDS["integer"], 5) in ask_terms(scene)
    native = choices(env)
    front, omen, decline = (
        offer_edges(scene)[next(i for i, label in enumerate(native) if name in label)]
        for name in ("Select", "Exude Toxin", "Decline")
    )
    assert (
        literal_parts(front)[0].word
        == literal_parts(omen)[0].word
        == word("field", "free")
    )
    assert literal_parts(decline)[0].word == word("variant", "Action::Decline")
    assert (
        focused_target(front) == focused_target(omen)
        and decline.target == decline.source
    )
    assert (
        columns(scene, focused_target(front))["zone"] == int(managym.ZoneEnum.EXILE) + 1
    )
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("LibraryEnd::Bottom"),
    ) in literal_parts(decline)[0].text
    assert literal_parts(front)[0].text != literal_parts(omen)[0].text
    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits.shape == (3,) and logits.unique().numel() == 3

    for offer, face in [
        (front, "Scavenger Regent"),
        (omen, "Exude Toxin"),
        (decline, None),
    ]:
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        if face is not None:
            stacked = observe(branch)
            assert programs_about(stacked) == [
                *(operand.text for operand in literal_parts(offer)),
                CAST_FROM_EXILE,
            ]
            spell = branch.observation_for_player(actor).stack_objects[0]
            assert (
                spell.characteristics is not None and spell.characteristics.name == face
            )
            assert spell.mana_spent == 0
            if face == "Exude Toxin":
                assert spell.announced_x == 0 and spell.effective_mana_value == 2
            resolve(branch)
        # Torrent still waits below the cast, or directly after declining.
        after = branch.observation_for_player(actor)
        (torrent,) = after.stack_objects
        assert (
            torrent.characteristics is not None
            and torrent.characteristics.name == "Volcanic Torrent"
        )
        creature = face == "Scavenger Regent"
        assert (
            any(
                p.characteristics.name == "Scavenger Regent"
                for p in after.agent_permanents
            )
            == creature
        )
        assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == before - int(
            creature
        )


@torch.no_grad()
def test_yue_scores_private_hand_casts_and_decline(policy: ScenePolicy) -> None:
    yue = "Yue, the Moon Spirit"
    hand = {"Lightning Strike", "Opt", "Gray Ogre"}
    env = priority_root(
        ("Lightning Strike", "Opt", "Gray Ogre"), (yue,) + ("Island",) * 5
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, f"({yue})")
    choose(env, "Pay the offered cost")
    resolve(env)

    other = env.observation_for_player(1 - actor)
    assert not other.action_space.actions
    assert not other.opponent.known_hand
    assert not any(card.zone == managym.ZoneEnum.HAND for card in other.opponent_cards)

    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    source = about(scene)
    (permanent,) = [
        edge.target
        for edge in scene.edges
        if edge.source == source and relation(edge, "Source")
    ]
    assert printing(names, scene, permanent) == yue
    assert columns(scene, permanent)["tapped"] == 1
    prompt = ask_terms(scene)
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Hand"),
    ) in prompt
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert prepared.actions == (0, 1, 2)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 3

    offered = set()
    for offer in offer_edges(scene):
        branch = env.clone_env()
        branch.step(prepared.actions[offer.offered])
        (operand,) = literal_parts(offer)
        if operand.word == word("variant", "Action::Decline"):
            assert offer.target == offer.source and not operand.text
            assert not branch.decision_observation().stack_objects
            left = hand
        else:
            assert operand.word == word("field", "free")
            focus = focused_target(offer)
            assert columns(scene, focus)["zone"] == int(managym.ZoneEnum.HAND) + 1
            name = printing(names, scene, focus)
            offered.add(name)
            if name == "Lightning Strike":
                target = observe(branch)
                assert ask_text(target)
                assert printing(names, target, about(target)) == name
                assert programs_about(target) == [operand.text]
                choose(branch, "Target Opponent")
            (spell,) = branch.decision_observation().stack_objects
            assert (
                spell.characteristics is not None and spell.characteristics.name == name
            )
            assert spell.mana_spent == 0
            assert programs_about(observe(branch)) == [operand.text]
            left = hand - {name}
            if name == "Lightning Strike":
                resolve(branch)
                assert branch.observation_for_player(actor).opponent.life == 17
        assert {
            card.characteristics.name
            for card in branch.observation_for_player(actor).agent_cards
            if card.zone == managym.ZoneEnum.HAND
        } == left
    assert offered == {"Lightning Strike", "Opt"}


@torch.no_grad()
def test_solstice_scores_public_omen_and_return_to_hand(policy: ScenePolicy) -> None:
    solstice, dragon, ogre = "Solstice Revelations", "Twinmaw Stormbrood", "Gray Ogre"
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {solstice: 1, dragon: 20, "Mountain": 20, ogre: 1}
    actor = reset_to_first_main(
        env,
        managym.GameSetup([managym.PlayerConfig(name, deck) for name in ("a", "b")]),
    )
    env.scenario_clear_hand(actor)
    for card in (solstice, ogre):
        env.scenario_force_card_in_hand(actor, card)
    for _ in range(3):
        env.scenario_force_battlefield(actor, "Mountain", ready=True)
    env.scenario_force_battlefield(1 - actor, ogre, ready=True)
    env.scenario_refresh()
    names = definition_names(env)
    choose(env, f"({solstice})")
    resolve(env)

    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
    assert printing(names, scene, about(scene)) == solstice
    assert (TOKEN_KINDS["integer"], 3) in ask_terms(scene)
    cast, decline = offer_edges(scene)
    body, face = literal_parts(cast)
    assert body.word == word("field", "free")
    assert face.word == word("field", "face")
    assert face.text == [(TOKEN_KINDS["field"], managym.catalog_token_value("omen"))]
    card = focused_target(cast)
    assert decline.source == decline.target == scene.ask.holder
    assert any(answer(edge, "from") and edge.target == card for edge in scene.edges)
    assert printing(names, scene, card) == dragon
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    (outcome,) = literal_parts(decline)
    assert outcome.word == word("variant", "Action::Decline")
    assert outcome.text == [
        (TOKEN_KINDS["variant"], managym.catalog_token_value("ZoneType::Hand"))
    ]
    other = env.observation_for_player(1 - actor)
    assert any(
        card.characteristics.name == dragon and card.zone == managym.ZoneEnum.EXILE
        for card in other.opponent_cards
    )
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert logits[0] != logits[1]

    branch = env.clone_env()
    branch.step(prepared.actions[decline.offered])
    assert branch.observation_for_player(1 - actor).opponent.known_hand == {
        scene.nodes[card].definition: 1
    }
    assert not branch.decision_observation().stack_objects

    env.step(prepared.actions[cast.offered])
    target = observe(env)
    assert ask_text(target)
    assert programs_about(target) == [body.text, face.text, CAST_FROM_EXILE]
    assert printing(names, target, focused_target(offer_edges(target)[0])) == ogre
    env.step(policy.prepare(target).actions[0])
    (spell,) = env.decision_observation().stack_objects
    assert (
        spell.characteristics is not None
        and spell.characteristics.name == "Charring Bite"
    )
    assert spell.mana_spent == 0
    assert programs_about(observe(env)) == [body.text, face.text, CAST_FROM_EXILE]
    resolve(env)
    after = env.observation_for_player(actor)
    assert not after.opponent_permanents
    assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == (
        other.opponent.zone_counts[managym.ZoneEnum.LIBRARY] + 1
    )


@torch.no_grad()
def test_etali_scores_remaining_exile_casts_after_charring_bite(
    policy: ScenePolicy,
) -> None:
    etali, dragon, ogre = "Etali, Primal Storm", "Twinmaw Stormbrood", "Gray Ogre"
    env = managym.Env(seed=23, skip_trivial=False)
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [
                managym.PlayerConfig("a", {etali: 1, dragon: 32}),
                managym.PlayerConfig("b", {ogre: 32}),
            ]
        ),
    )
    env.scenario_force_battlefield(actor, etali, ready=True)
    env.scenario_refresh()
    for _ in range(4):
        choose(env, "Pass priority")
    choose(env, "Attack with ")
    resolve(env)

    names = definition_names(env)

    def score_group(remaining: set[str], count: int) -> tuple[_Scene, tuple[int, ...]]:
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
        assert printing(names, scene, about(scene)) == etali
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("ZoneType::Exile"),
        ) in ask_terms(scene)
        group = {
            edge.target: printing(names, scene, edge.target)
            for edge in scene.edges
            if edge.source == scene.ask.holder and answer(edge, "from")
        }
        assert set(group.values()) == remaining
        assert all(
            columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
            for card in group
        )
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert prepared.actions == tuple(range(count))
        assert logits.shape == (count,) and logits.isfinite().all() and value.isfinite()
        assert logits.unique().numel() == count
        labels = choices(env)
        for offer in offer_edges(scene):
            if offer.target != offer.source:
                assert literal_parts(offer)[0].word == word("field", "free")
                card = focused_target(offer)
                assert group[card] in labels[offer.offered]
        return scene, prepared.actions

    first, first_actions = score_group({ogre, dragon}, 4)
    (bite,) = [o for o in offer_edges(first) if len(literal_parts(o)) == 2]
    assert printing(names, first, focused_target(bite)) == dragon
    assert literal_parts(bite)[1].text == [
        (TOKEN_KINDS["field"], managym.catalog_token_value("omen"))
    ]
    env.step(first_actions[bite.offered])
    target = observe(env)
    assert ask_text(target)
    assert programs_about(target) == [
        literal_parts(bite)[0].text,
        literal_parts(bite)[1].text,
        CAST_FROM_EXILE,
    ]
    assert printing(names, target, focused_target(offer_edges(target)[0])) == etali
    env.step(policy.prepare(target).actions[0])

    second, second_actions = score_group({ogre}, 2)
    for offer in offer_edges(second):
        branch = env.clone_env()
        branch.step(second_actions[offer.offered])
        raw = branch.observation_for_player(1 - actor)
        stack = [s.characteristics.name for s in raw.stack_objects if s.characteristics]
        assert all(spell.mana_spent == 0 for spell in raw.stack_objects)
        if literal_parts(offer)[0].word == word("variant", "Action::Decline"):
            assert offer.target == offer.source
            assert stack == ["Charring Bite"]
            assert any(
                card.zone == managym.ZoneEnum.EXILE
                and card.characteristics.name == ogre
                for card in raw.agent_cards
            )
        else:
            assert stack == [ogre, "Charring Bite"]
            resolve(branch)
            assert any(
                p.characteristics.name == ogre
                for p in branch.observation_for_player(actor).agent_permanents
            )


@torch.no_grad()
def test_planetarium_scores_private_top_and_uses_cast_once_per_turn(
    policy: ScenePolicy,
) -> None:
    planetarium = "Planetarium of Wan Shi Tong"
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {planetarium: 1, "Island": 1, "Gray Ogre": 20, "Hill Giant": 20}
    actor = reset_to_first_main(
        env,
        managym.GameSetup([managym.PlayerConfig(name, deck) for name in ("a", "b")]),
    )
    for card in (planetarium, "Island"):
        env.scenario_force_battlefield(actor, card, ready=True)
    root = env.scenario_refresh()
    names = definition_names(env)
    untap = [
        managym.GameStateEdit.set_tapped(p.id, False) for p in root.agent_permanents
    ]

    def scry(branch: managym.Env) -> None:
        choose(branch, f"({planetarium})")
        resolve(branch)

    scry(env)
    top = [names[env.decision_observation().agent.known_library[i]] for i in range(2)]
    assert top[0] != top[1]
    concealed = []
    for final_top, other in (top, top[::-1]):
        branch = env.clone_env()
        for name in (final_top, other):
            choose(
                branch,
                next(
                    label
                    for label in choices(branch)
                    if label.startswith("Keep on top") and f"({name})" in label
                ),
            )
        resolve(branch)

        scene = observe(branch)
        assert ask_text(scene)[0] == word("variant", "Effect::CastSpell")
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("ZoneType::Library"),
        ) in ask_terms(scene)
        subject = about(scene)
        assert printing(names, scene, subject) == planetarium
        (card,) = [
            edge.target
            for edge in scene.edges
            if edge.source == subject and answer(edge, "looked")
        ]
        assert printing(names, scene, card) == final_top
        assert columns(scene, card)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
        cast, decline = offer_edges(scene)
        assert focused_target(cast) == card and literal_parts(cast)[0].word == word(
            "field", "free"
        )
        assert decline.target == decline.source and literal_parts(decline)[
            0
        ].word == word("variant", "Action::Decline")
        rival = branch.observation_for_player(1 - actor)
        assert branch.decision(1 - actor) is None and not rival.opponent.known_library
        assert all(c.zone != managym.ZoneEnum.LIBRARY for c in rival.opponent_cards)
        prepared = policy.prepare(scene)
        scores, value = policy(prepared)
        assert scores.shape == (2,) and scores.isfinite().all() and value.isfinite()
        assert scores[0] != scores[1]

        branch.step(prepared.actions[decline.offered])
        own = branch.observation_for_player(actor)
        assert names[own.agent.known_library[0]] == final_top
        assert not own.stack_objects
        rival_priority = branch.clone_env()
        choose(rival_priority, "Pass priority")
        assert rival_priority.current_agent_index() == 1 - actor
        concealed.append(policy.prepare(observe(rival_priority)))

        branch.edit_game_state(untap)
        scry(branch)
        for _ in range(2):
            choose(branch, "Keep on top")
        resolve(branch)
        reopened = observe(branch)
        cast = offer_edges(reopened)[0]
        assert printing(names, reopened, focused_target(cast)) == final_top
        branch.step(policy.prepare(reopened).actions[cast.offered])
        (spell,) = branch.observation_for_player(1 - actor).stack_objects
        assert (
            spell.characteristics is not None
            and spell.characteristics.name == final_top
        )
        assert spell.mana_spent == 0
        resolve(branch)
        branch.edit_game_state(untap)
        scry(branch)
        for _ in range(2):
            choose(branch, "Keep on top")
        if branch.decision_observation().stack_objects:
            resolve(branch)
        assert ask_text(observe(branch))[0] == word("variant", "Rule::Priority")
        own = branch.observation_for_player(actor)
        assert names[own.agent.known_library[0]] == other
        assert own.turn.turn_number == root.turn.turn_number

    for field in fields(SceneInput):
        torch.testing.assert_close(
            getattr(concealed[0], field.name), getattr(concealed[1], field.name)
        )


def test_paid_omen_announces_x_and_applies_it_on_resolution(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Scavenger Regent",),
        ("Swamp",) * 4,
        opponent=("Gray Ogre",),
        mana_floats="all",
    )
    actor = env.current_agent_index()
    assert actor is not None
    offers = offer_edges(observe(env))
    offer = offers[choose(env, "Exude Toxin")]
    texts = [o.text for o in literal_parts(offer)]
    assert texts[1] == [(TOKEN_KINDS["field"], managym.catalog_token_value("omen"))]
    announcing = observe(env)
    assert programs_about(announcing)[: len(texts)] == texts
    assert ask_text(announcing)[0] == word("field", "x")
    amounts = {
        literal_parts(o)[0].text[0][1]: o.offered
        for o in offer_edges(announcing)
        if literal_parts(o)[0].word is None
        and literal_parts(o)[0].text[0][0] == TOKEN_KINDS["integer"]
    }
    assert sorted(amounts) == [0, 1, 2]
    position = policy.prepare(announcing)
    logits, _ = policy(position)
    assert logits.unique().numel() == len(amounts)
    env.step(position.actions[amounts[2]])
    paying = observe(env, card_frames=True)
    assert ask_text(paying)[0] == word("variant", "CostComponent::Mana")
    assert programs_about(paying)[: len(texts)] == texts
    assert columns(paying, about(paying))["x"] == 2
    assert columns(paying, about(paying))["mana_value"] == 4
    pay(env)
    stacked = observe(env, card_frames=True)
    assert programs_about(stacked) == texts
    assert columns(stacked, about(stacked))["x"] == 2
    assert columns(stacked, about(stacked))["mana_value"] == 4
    resolve(env)
    after = env.observation_for_player(actor)
    assert any(
        c.characteristics.name == "Gray Ogre" and c.zone == managym.ZoneEnum.GRAVEYARD
        for c in after.opponent_cards
    )
    assert not after.opponent_permanents


def test_spew_flame_binds_its_target_and_returns_smaug_as_a_cast_offer(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Smaug, the Great Calamity",),
        ("Mountain",) * 12,
        opponent=("Gray Ogre",),
        mana_floats="all",
    )
    scene = observe(env)
    adventure = offer_edges(scene)[choose(env, "Spew Flame")]
    (creature,) = [
        o
        for o in offer_edges(scene)
        if o.target == focused_target(adventure) and o.offered != adventure.offered
    ]
    body, inset = [o.text for o in literal_parts(adventure)]
    assert inset == [(TOKEN_KINDS["field"], managym.catalog_token_value("adventure"))]
    target = observe(env)
    assert programs_about(target) == [body, inset] and [ask_text(target)] == [body]
    choose(env, "Gray Ogre")
    paying = observe(env)
    assert programs_about(paying)[:2] == [body, inset]
    position = policy.prepare(paying)
    logits, _ = policy(position)
    (payment,) = [
        o
        for o in offer_edges(paying)
        if literal_parts(o)[0].word == word("variant", "Action::PayCost")
    ]
    assert logits.shape == (len(offer_edges(paying)),)
    env.step(position.actions[payment.offered])
    stacked = observe(env)
    assert programs_about(stacked) == [body, inset]
    for view in (paying, stacked):
        (edge,) = [
            e for e in view.edges if answer(e, "target") and e.source != view.turn
        ]
        assert view.nodes[edge.source].programs[0][
            slice(edge.span.start, edge.span.end)
        ] == body and edge.source == about(view)
        assert (
            view.nodes[edge.target].definition
            == target.nodes[focused_target(offer_edges(target)[0])].definition
        )
    resolve(env)
    exile = observe(env)
    (recast,) = [
        o
        for o in offer_edges(exile)
        if literal_parts(o)[0].word == word("variant", "Action::CastSpell")
    ]
    assert (
        columns(exile, focused_target(recast))["zone"]
        == int(managym.ZoneEnum.EXILE) + 1
    )
    face, permission, price = literal_parts(recast)
    assert face.text == literal_parts(creature)[0].text
    assert permission.word == word("field", "permission")
    assert price.word == word("variant", "Action::PayCost")
    assert (TOKEN_KINDS["integer"], 7) in price.text
    env.step(recast.offered)
    resolve(env)
    actor = env.current_agent_index()
    assert actor is not None
    assert any(
        p.characteristics.name == "Smaug, the Great Calamity"
        for p in env.observation_for_player(actor).agent_permanents
    )


def test_modal_creature_faces_with_empty_spell_text_score_differently(
    policy: ScenePolicy,
) -> None:
    env = priority_root(
        ("Monica Rambeau",), ("Plains",) * 4 + ("Mountain",), mana_floats="all"
    )
    scene = observe(env)
    back = offer_edges(scene)[
        next(i for i, label in enumerate(choices(env)) if "Photon" in label)
    ]
    (front,) = [
        o
        for o in offer_edges(scene)
        if o.target == focused_target(back) and o.offered != back.offered
    ]
    assert literal_parts(front)[0].text == literal_parts(back)[0].text
    ((kind, back_id),) = literal_parts(back)[1].text
    assert (
        kind == TOKEN_KINDS["definition_ref"]
        and back_id != scene.nodes[focused_target(back)].definition
    )
    position = policy.prepare(scene)
    numbers = position.programs.numbers.detach().requires_grad_()
    table = position.programs._replace(numbers=numbers)
    position = replace(position, programs=table)
    logits, _ = policy(position)
    difference = logits[back.offered] - logits[front.offered]
    assert difference != 0
    # Photon appears only inside the back-face offer. Verify that its expanded
    # printed text is present there and receives gradient through the scorer.
    row = position.edge_literal[position.offer_edges[back.offered]]
    tokens = tokens_in_program(table, int(row))
    catalog = reference_catalog(policy.vocabulary.catalog)
    printed = catalog.expand_word((kind, back_id))
    words = torch.tensor(catalog.bind(printed).words)
    starts = (table.words[tokens].unfold(0, len(words), 1) == words).all(1)
    (start,) = starts.nonzero().flatten()
    (gradient,) = torch.autograd.grad(difference, numbers)
    assert gradient[tokens[start : start + len(words)]].count_nonzero()
    env.step(position.actions[back.offered])
    paying = observe(env, card_frames=True)
    assert paying.nodes[about(paying)].definition == back_id
    assert columns(paying, about(paying))["mana_value"] == 5
    pay(env)
    stacked = observe(env, card_frames=True)
    assert stacked.nodes[about(stacked)].definition == back_id
    assert columns(stacked, about(stacked))["mana_value"] == 5
    resolve(env)
    actor = env.current_agent_index()
    assert actor is not None
    photon = next(
        p
        for p in env.observation_for_player(actor).agent_permanents
        if p.characteristics.name == "Photon, Living Light"
    )
    assert photon.registry_key == back_id


def test_tidal_haven_land_offer_names_the_face_that_enters() -> None:
    env = priority_root(("Tidal Errand",), ("Island",) * 2)
    scene = observe(env)
    land = offer_edges(scene)[choose(env, "Tidal Haven")]
    (front,) = [
        o
        for o in offer_edges(scene)
        if o.target == focused_target(land) and o.offered != land.offered
    ]
    assert literal_parts(front)[0].word == word("variant", "Action::CastSpell")
    assert literal_parts(land)[0].word == word("variant", "Action::PlayLand")
    actor = env.current_agent_index()
    assert actor is not None
    after = env.observation_for_player(actor)
    haven = next(
        p for p in after.agent_permanents if p.characteristics.name == "Tidal Haven"
    )
    assert literal_parts(land)[1].text == [
        (TOKEN_KINDS["definition_ref"], haven.registry_key)
    ]
    assert not after.stack_objects
