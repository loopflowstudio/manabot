"""Follow alternate faces from a legal offer to the zone their spell reaches."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


def programs_about(scene: _Scene) -> list[list[tuple[int, int]]]:
    return scene.nodes[about(scene)].programs


@pytest.fixture(scope="module")
def policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4).eval()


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
    assert scene.prompt_kind == word("PromptKind", "CastDuringResolution")
    assert (TOKEN_KINDS["integer"], 5) in scene.nodes[-1].programs[0]
    native = choices(env)
    front, omen, decline = (
        scene.offers[next(i for i, label in enumerate(native) if name in label)]
        for name in ("Select", "Exude Toxin", "Decline")
    )
    assert (
        front.operands[0].role == omen.operands[0].role == word("OfferRole", "CastFree")
    )
    assert decline.operands[0].role == word("OfferRole", "Decline")
    assert front.focus == omen.focus == [about(scene)] and not decline.focus
    assert columns(scene, about(scene))["zone"] == int(managym.ZoneEnum.EXILE) + 1
    assert front.operands[0].program != omen.operands[0].program
    position = policy.prepare(scene)
    logits, _ = policy(position)
    assert logits.shape == (3,) and logits.unique().numel() == 3

    for offer, face in [
        (front, "Scavenger Regent"),
        (omen, "Exude Toxin"),
        (decline, None),
    ]:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        if face is not None:
            stacked = observe(branch)
            assert programs_about(stacked) == [
                operand.program for operand in offer.operands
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
    assert scene.prompt_kind == word("PromptKind", "CastDuringResolution")
    source = about(scene)
    (permanent,) = [
        edge.target
        for edge in scene.edges
        if edge.source == source and edge.role == word("EdgeRole", "Source")
    ]
    assert printing(names, scene, permanent) == yue
    assert columns(scene, permanent)["tapped"] == 1
    (prompt,) = scene.nodes[-1].programs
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
    for offer in scene.offers:
        branch = env.clone_env()
        branch.step(prepared.actions[offer.action])
        (operand,) = offer.operands
        if operand.role == word("OfferRole", "Decline"):
            assert not offer.focus and not operand.program
            assert not branch.decision_observation().stack_objects
            left = hand
        else:
            assert operand.role == word("OfferRole", "CastFree")
            (focus,) = offer.focus
            assert columns(scene, focus)["zone"] == int(managym.ZoneEnum.HAND) + 1
            name = printing(names, scene, focus)
            offered.add(name)
            if name == "Lightning Strike":
                target = observe(branch)
                assert target.prompt_kind == word("PromptKind", "Target")
                assert printing(names, target, about(target)) == name
                assert programs_about(target) == [operand.program]
                choose(branch, "Target Opponent")
            (spell,) = branch.decision_observation().stack_objects
            assert (
                spell.characteristics is not None and spell.characteristics.name == name
            )
            assert spell.mana_spent == 0
            assert programs_about(observe(branch)) == [operand.program]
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
    assert scene.prompt_kind == word("PromptKind", "CastDuringResolution")
    assert printing(names, scene, about(scene)) == solstice
    assert (TOKEN_KINDS["integer"], 3) in scene.nodes[-1].programs[0]
    cast, decline = scene.offers
    body, face = cast.operands
    assert body.role == word("OfferRole", "CastFree")
    assert face.role == word("OfferRole", "Face")
    assert face.program == [(TOKEN_KINDS["field"], managym.catalog_token_value("omen"))]
    (card,) = cast.focus
    assert decline.focus == [card]
    assert printing(names, scene, card) == dragon
    assert columns(scene, card)["zone"] == int(managym.ZoneEnum.EXILE) + 1
    (outcome,) = decline.operands
    assert outcome.role == word("OfferRole", "Decline")
    assert outcome.program == [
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
    branch.step(prepared.actions[decline.action])
    assert branch.observation_for_player(1 - actor).opponent.known_hand == {
        scene.nodes[card].definition: 1
    }
    assert not branch.decision_observation().stack_objects

    env.step(prepared.actions[cast.action])
    target = observe(env)
    assert target.prompt_kind == word("PromptKind", "Target")
    assert programs_about(target) == [body.program, face.program]
    assert printing(names, target, target.offers[0].focus[0]) == ogre
    env.step(policy.prepare(target).actions[0])
    (spell,) = env.decision_observation().stack_objects
    assert (
        spell.characteristics is not None
        and spell.characteristics.name == "Charring Bite"
    )
    assert spell.mana_spent == 0
    assert programs_about(observe(env)) == [body.program, face.program]
    resolve(env)
    after = env.observation_for_player(actor)
    assert not after.opponent_permanents
    assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == (
        other.opponent.zone_counts[managym.ZoneEnum.LIBRARY] + 1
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
    offers = observe(env).offers
    offer = offers[choose(env, "Exude Toxin")]
    texts = [o.program for o in offer.operands]
    assert texts[1] == [(TOKEN_KINDS["field"], managym.catalog_token_value("omen"))]
    announcing = observe(env)
    assert programs_about(announcing) == texts
    assert announcing.prompt_kind == word("PromptKind", "AnnounceX")
    amounts = {
        o.operands[0].program[0][1]: o.action
        for o in announcing.offers
        if o.operands[0].role == word("OfferRole", "X")
        and o.operands[0].program[0][0] == TOKEN_KINDS["integer"]
    }
    assert sorted(amounts) == [0, 1, 2]
    position = policy.prepare(announcing)
    logits, _ = policy(position)
    assert logits.unique().numel() == len(amounts)
    env.step(position.actions[amounts[2]])
    paying = observe(env)
    assert paying.prompt_kind == word("PromptKind", "PayMana")
    assert programs_about(paying) == texts
    assert columns(paying, about(paying))["x"] == 2
    pay(env)
    stacked = observe(env)
    assert programs_about(stacked) == texts
    assert columns(stacked, about(stacked))["x"] == 2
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
    adventure = scene.offers[choose(env, "Spew Flame")]
    (creature,) = [
        o
        for o in scene.offers
        if o.focus == adventure.focus and o.action != adventure.action
    ]
    body, inset = [o.program for o in adventure.operands]
    assert inset == [(TOKEN_KINDS["field"], managym.catalog_token_value("adventure"))]
    target = observe(env)
    assert programs_about(target) == [body, inset] and target.nodes[-1].programs == [
        body
    ]
    choose(env, "Gray Ogre")
    paying = observe(env)
    assert programs_about(paying) == [body, inset]
    position = policy.prepare(paying)
    logits, _ = policy(position)
    (payment,) = [
        o for o in paying.offers if o.operands[0].role == word("OfferRole", "Pay")
    ]
    assert logits.shape == (len(paying.offers),)
    env.step(position.actions[payment.action])
    stacked = observe(env)
    assert programs_about(stacked) == [body, inset]
    for view in (paying, stacked):
        (edge,) = [e for e in view.edges if e.role == word("EdgeRole", "Target")]
        assert view.nodes[edge.source].programs[0][
            slice(*edge.span)
        ] == body and edge.source == about(view)
        assert (
            view.nodes[edge.target].definition
            == target.nodes[target.offers[0].focus[0]].definition
        )
    resolve(env)
    exile = observe(env)
    (recast,) = [
        o for o in exile.offers if o.operands[0].role == word("OfferRole", "Cast")
    ]
    assert columns(exile, recast.focus[0])["zone"] == int(managym.ZoneEnum.EXILE) + 1
    # The adventure's exile grants the creature cast; the offer names that permission.
    face, permission = recast.operands
    assert face.program == creature.operands[0].program
    assert permission.role == word("OfferRole", "Permission")
    env.step(recast.action)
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
    back = scene.offers[
        next(i for i, label in enumerate(choices(env)) if "Photon" in label)
    ]
    (front,) = [
        o for o in scene.offers if o.focus == back.focus and o.action != back.action
    ]
    assert front.operands[0].program == back.operands[0].program
    ((kind, back_id),) = back.operands[1].program
    assert (
        kind == TOKEN_KINDS["definition_ref"]
        and back_id != scene.nodes[back.focus[0]].definition
    )
    position = policy.prepare(scene)
    logits, _ = policy(position)
    difference = logits[back.action] - logits[front.action]
    assert difference != 0
    # Photon is present only in the offer. Its catalog embedding must affect
    # the choice even though both casts have the same focus and effect text.
    (gradient,) = torch.autograd.grad(difference, policy.cards.weight)
    assert gradient[policy.vocabulary.cards[back_id]].norm() > 0
    env.step(position.actions[back.action])
    paying = observe(env)
    assert paying.nodes[about(paying)].definition == back_id
    pay(env)
    stacked = observe(env)
    assert stacked.nodes[about(stacked)].definition == back_id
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
    land = scene.offers[choose(env, "Tidal Haven")]
    (front,) = [
        o for o in scene.offers if o.focus == land.focus and o.action != land.action
    ]
    assert front.operands[0].role == word("OfferRole", "Cast")
    assert land.operands[0].role == word("OfferRole", "Land")
    actor = env.current_agent_index()
    assert actor is not None
    after = env.observation_for_player(actor)
    haven = next(
        p for p in after.agent_permanents if p.characteristics.name == "Tidal Haven"
    )
    assert land.operands[1].program == [
        (TOKEN_KINDS["definition_ref"], haven.registry_key)
    ]
    assert not after.stack_objects
