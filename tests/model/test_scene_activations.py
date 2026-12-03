"""Activate a token and a granted ability through their live Scene offers."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import columns, printing, resolve, word


@torch.no_grad()
def test_clue_uses_its_printed_program_and_pays_before_drawing() -> None:
    env = priority_root(("Forecasting Fortune Teller",), ("Island",) * 4)
    choose(env, "Forecasting Fortune Teller")
    resolve(env)
    resolve(env)
    scene = observe(env)
    activate, passed = scene.offers
    assert activate.operands[0].role == word("OfferRole", "Activate")
    assert passed.operands[0].role == word("OfferRole", "Pass")
    (source,) = activate.focus
    clue = scene.rows[source].definition
    assert clue is not None and definition_names(env)[clue] == "Clue Token"
    policy = ScenePolicy(32, 4).eval()
    _, printed = policy.vocabulary.printed[clue]
    assert tuple(activate.operands[0].program) == printed
    position = policy.prepare(scene)
    assert (
        position.offer_text[activate.action]
        in position.row_text[position.text_row == source]
    )
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()

    before = env.decision_observation()
    seat = before.agent.player_index
    hand = before.agent.zone_counts[managym.ZoneEnum.HAND]
    env.step(position.actions[activate.action])
    paid = env.observation_for_player(seat)
    assert paid.agent.zone_counts[managym.ZoneEnum.HAND] == hand
    assert all(p.registry_key != clue for p in paid.agent_permanents)
    assert sum(p.tapped for p in paid.agent_permanents) == 2 + sum(
        p.tapped for p in before.agent_permanents
    )
    stacked = observe(env)
    assert stacked.about is not None
    ability = stacked.rows[stacked.about]
    assert ability.kind == word("RowKind", "Ability") and ability.definition == clue
    (body,) = ability.programs
    assert any(printed[i : i + len(body)] == tuple(body) for i in range(len(printed)))
    resolve(env)
    after = env.observation_for_player(seat)
    assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand + 1
    assert after.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == 0


def test_granted_activation_focuses_both_permanents_it_taps() -> None:
    env = priority_root((), ("Gray Ogre", "Fishing Pole") + ("Forest",) * 3)
    choose(env, "(Fishing Pole)")
    choose(env, "(Gray Ogre)")
    resolve(env)
    actor = env.decision_observation().agent.player_index
    scene = observe(env)
    names = definition_names(env)
    (offer,) = (
        o for o in scene.offers if o.operands[0].role == word("OfferRole", "Activate")
    )
    assert [printing(names, scene, row) for row in offer.focus] == [
        "Gray Ogre",
        "Fishing Pole",
    ]
    env.step(offer.action)
    resolve(env)
    permanents = env.observation_for_player(actor).agent_permanents
    assert all(p.tapped for p in permanents)
    (pole,) = (p for p in permanents if p.characteristics.name == "Fishing Pole")
    assert pole.counters["bait"] == 1


@torch.no_grad()
def test_canyon_crawler_swampcycling_pays_and_offers_its_search() -> None:
    crawler = "Canyon Crawler"
    env = priority_root((crawler,), ("Mountain", "Mountain"), opponent=("Swamp",))
    before = env.decision_observation()
    seat = before.agent.player_index
    scene = observe(env)
    names = definition_names(env)
    (activate,) = [
        offer
        for offer in scene.offers
        if offer.operands[0].role == word("OfferRole", "Activate")
    ]
    (source,) = activate.focus
    assert printing(names, scene, source) == crawler
    assert columns(scene, source)["zone"] == int(managym.ZoneEnum.HAND) + 1
    definition = scene.rows[source].definition
    assert definition is not None
    policy = ScenePolicy(32, 4).eval()
    assert tuple(activate.operands[0].program) in policy.vocabulary.printed[definition]
    position = policy.prepare(scene)
    assert (
        position.offer_text[activate.action]
        in position.row_text[position.text_row == source]
    )
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )

    env.step(position.actions[activate.action])
    resolve(env)
    search = observe(env)
    assert search.prompt_kind == word("PromptKind", "SearchLibrary")
    assert search.about is not None and printing(names, search, search.about) == crawler
    raw = env.decision_observation()
    assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert all(p.tapped for p in raw.agent_permanents)
    assert [
        c.characteristics.name
        for c in raw.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    ] == [crawler]
    assert {printing(names, search, o.focus[0]) for o in search.offers if o.focus} == {
        "Swamp"
    }
    pick = next(o for o in search.offers if o.focus)
    (decline,) = [o for o in search.offers if not o.focus]
    swamp = search.rows[pick.focus[0]].definition
    assert swamp is not None
    position = policy.prepare(search)
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )
    for offer, found in ((pick, 1), (decline, 0)):
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        own = branch.observation_for_player(seat)
        other = branch.observation_for_player(1 - seat)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == found
        assert other.opponent.known_hand.get(swamp, 0) == found
        assert not own.stack_objects


@torch.no_grad()
def test_kaito_binds_the_optional_target_then_draws_and_discards() -> None:
    kaito = "Kaito, Cunning Infiltrator"
    creatures = ("Strix Lookout", "Elementalist Adept")
    env = priority_root(("Mountain", "Forest"), (kaito, *creatures))
    choose(env, "[+1]")
    scene = observe(env)
    names = definition_names(env)
    assert scene.prompt_kind == word("PromptKind", "Target")
    assert scene.about is not None and printing(names, scene, scene.about) == kaito
    (source,) = [
        edge.target
        for edge in scene.arrows
        if edge.source == scene.about and edge.role == word("ArrowRole", "Source")
    ]
    assert scene.rows[source].kind == word("RowKind", "Permanent")
    assert printing(names, scene, source) == kaito
    body = scene.rows[scene.about].programs[0]
    assert scene.rows[-1].programs == [body]
    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    targets = []
    for offer in scene.offers:
        if offer.focus:
            assert offer.operands[0].role == word("OfferRole", "Target")
            target = printing(names, scene, offer.focus[0])
        else:
            assert offer.operands[0].role == word("OfferRole", "Finish")
            target = None
        targets.append(target)
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        stacked = observe(branch)
        assert stacked.about is not None
        bound = [
            edge
            for edge in stacked.arrows
            if edge.source == stacked.about and edge.role == word("ArrowRole", "Target")
        ]
        assert [printing(names, stacked, e.target) for e in bound] == (
            [target] if target else []
        )
        for edge in bound:
            assert edge.span == (0, len(body)) and edge.operand == 0
        resolve(branch)
        discard = observe(branch)
        assert discard.prompt_kind == word("PromptKind", "Discard")
        raw = branch.decision_observation()
        assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 3
        assert [
            p.characteristics.name
            for p in raw.agent_permanents
            if p.cant_be_blocked_this_turn
        ] == ([target] if target else [])
        affected = [
            edge for edge in discard.arrows if edge.role == word("ArrowRole", "Affects")
        ]
        assert [printing(names, discard, edge.target) for edge in affected] == (
            [target] if target else []
        )
        for edge in affected:
            assert discard.rows[edge.source].kind == word("RowKind", "Effect")
            assert printing(names, discard, edge.source) == kaito
            (effect,) = discard.rows[edge.source].programs
            for token in ("Modification::CantBeBlocked", "EffectDuration::EndOfTurn"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(token),
                ) in effect
        selected = next(
            o
            for o in discard.offers
            if printing(names, discard, o.focus[0]) == "Mountain"
        )
        assert selected.operands[0].role == word("OfferRole", "SelectCard")
        branch.step(policy.prepare(discard).actions[selected.action])
        after = branch.observation_for_player(raw.agent.player_index)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 2
        assert [
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ["Mountain"]
    assert set(targets) == {*creatures, None}
