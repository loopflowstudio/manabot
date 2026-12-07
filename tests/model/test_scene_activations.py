"""Score live activation offers and follow native ability payment."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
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
    object_in,
    offer_edges,
    printing,
    relation,
    resolve,
    seeded_policy,
    word,
)

activation_policy = pytest.fixture(scope="module")(seeded_policy)


@torch.no_grad()
def tap_offers(
    policy: ScenePolicy,
    scene: _Scene,
    names: dict[int, str],
    remaining: int,
) -> dict[str, int]:
    assert ask_text(scene)[0] == word("variant", "CostComponent::Tap")
    terms = ask_terms(scene)
    assert [value for kind, value in terms if kind == TOKEN_KINDS["integer"]] == [
        remaining
    ]
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (len(offer_edges(scene)),)
    assert logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == len(offer_edges(scene))
    offers = {}
    for offer in offer_edges(scene):
        permanent = focused_target(offer)
        (tap,) = literal_parts(offer)
        assert tap.word == word("variant", "Effect::Tap")
        offers[printing(names, scene, permanent)] = prepared.actions[offer.offered]
    return offers


def cost_taps(names: dict[int, str], scene: _Scene) -> set[str]:
    subject = about(scene)
    return {
        printing(names, scene, edge.target)
        for edge in scene.edges
        if edge.source == subject and answer(edge, "tapped")
    }


@torch.no_grad()
def test_katara_announces_each_payable_x_and_resolves_at_that_size(
    activation_policy: ScenePolicy,
) -> None:
    katara = "Katara, Water Tribe's Hope"
    payers = ("Gray Ogre", "Hill Giant", katara)
    env = priority_root((), payers, opponent=("Craw Wurm",))
    caster = env.decision_observation().agent.player_index
    names = definition_names(env)
    priority = observe(env)
    activated = choose(env, f"({katara})")
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "x")
    subject = about(scene)
    assert scene.nodes[subject].kind == word("NodeKind", "Effect")
    assert columns(scene, subject)["stack_depth"] == 0
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and relation(edge, "Source")
    ]
    assert object_in(scene.nodes[source], "permanent")
    assert printing(names, scene, source) == katara
    terms = scene.nodes[subject].programs[0]
    assert terms == literal_parts(offer_edges(priority)[activated])[0].text

    native = env.decision_observation().action_space.actions
    assert [action.mode_index for action in native] == [1, 2, 3]
    prepared = activation_policy.prepare(scene)
    logits, value = activation_policy(prepared)
    assert logits.shape == (3,)
    assert logits.isfinite().all() and logits.unique().numel() == 3
    assert value.isfinite()
    for offer, x in zip(offer_edges(scene), [1, 2, 3], strict=True):
        (amount,) = literal_parts(offer)
        assert amount.word is None
        assert amount.text == [(TOKEN_KINDS["integer"], x)]
        branch = env.clone_env()
        branch.step(prepared.actions[offer.offered])
        payment = observe(branch)
        assert columns(payment, about(payment))["x"] == x
        for payer in payers[:x]:
            choose(branch, f"({payer})")
        stacked = observe(branch)
        assert columns(stacked, about(stacked))["x"] == x
        resolve(branch)
        board = branch.observation_for_player(caster)
        assert {
            (
                p.characteristics.name,
                p.characteristics.power,
                p.characteristics.toughness,
            )
            for p in board.agent_permanents
        } == {(name, x, x) for name in payers}
        assert {
            p.characteristics.name for p in board.agent_permanents if p.tapped
        } == set(payers[:x])
        (opponent,) = board.opponent_permanents
        assert (opponent.characteristics.power, opponent.characteristics.toughness) == (
            6,
            4,
        )


def test_rioter_taps_an_ally_and_exiles_the_announced_target(
    activation_policy: ScenePolicy,
) -> None:
    rioter, ally, ogre = "Boiling Rock Rioter", "Suki, Courageous Rescuer", "Gray Ogre"
    env = priority_root((), (rioter, ally, ogre))
    before = env.decision_observation()
    actor = before.agent.player_index
    (target,) = [
        p.id for p in before.agent_permanents if p.characteristics.name == ogre
    ]
    env.edit_game_state([managym.GameStateEdit.move_permanent(target)])
    choose(env, f"({rioter})")
    choose(env, ogre)

    scene = observe(env)
    names = definition_names(env)
    subject = about(scene)
    assert printing(names, scene, subject) == rioter
    (bound,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and answer(edge, "target")
    ]
    assert printing(names, scene, bound) == ogre
    assert columns(scene, bound)["zone"] == int(managym.ZoneEnum.GRAVEYARD) + 1
    offers = tap_offers(activation_policy, scene, names, 1)
    assert offers.keys() == {rioter, ally}

    for payer, action in offers.items():
        branch = env.clone_env()
        branch.step(action)
        stacked = observe(branch)
        assert columns(stacked, about(stacked))["stack_depth"] == 1
        assert cost_taps(names, stacked) == {payer}
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert {p.characteristics.name for p in after.agent_permanents if p.tapped} == {
            payer
        }
        assert any(
            card.characteristics.name == ogre and card.zone == managym.ZoneEnum.EXILE
            for card in after.agent_cards
        )
        resolved = observe(branch)
        assert any(
            answer(e, "exiled_object")
            and printing(names, resolved, e.source) == rioter
            and printing(names, resolved, e.target) == ogre
            for e in resolved.edges
        )


def test_harmonized_trio_keeps_paid_taps_and_prepares_brainstorm(
    activation_policy: ScenePolicy,
) -> None:
    trio = "Harmonized Trio"
    creatures = {"Gray Ogre", "Hill Giant", "Llanowar Elves"}
    env = priority_root(
        (), (trio, *sorted(creatures), "Island"), opponent=("Strix Lookout",)
    )
    choose(env, f"({trio})")
    scene = observe(env)
    names = definition_names(env)
    assert printing(names, scene, about(scene)) == trio
    assert not cost_taps(names, scene)
    first = tap_offers(activation_policy, scene, names, 2)
    assert first.keys() == creatures

    for payer, action in first.items():
        branch = env.clone_env()
        branch.step(action)
        scene = observe(branch)
        assert cost_taps(names, scene) == {payer}
        second = tap_offers(activation_policy, scene, names, 1)
        assert second.keys() == creatures - {payer}
        for other, action in second.items():
            paid = branch.clone_env()
            paid.step(action)
            stacked = observe(paid)
            assert columns(stacked, about(stacked))["stack_depth"] == 1
            assert cost_taps(names, stacked) == {payer, other, trio}
            resolve(paid)
            assert any("Brainstorm" in label for label in choices(paid))
            prepared = observe(paid)
            (cast,) = [
                offer
                for offer in offer_edges(prepared)
                if literal_parts(offer)[0].word == word("field", "prepared")
            ]
            assert any(
                e.source == focused_target(cast)
                and relation(e, "Source")
                and printing(names, prepared, e.target) == trio
                for e in prepared.edges
            )


def check_discard_receipt(
    scene: _Scene,
    names: dict[int, str],
    subject_name: str,
    card_name: str,
    zone: managym.ZoneEnum = managym.ZoneEnum.GRAVEYARD,
) -> None:
    subject = about(scene)
    assert printing(names, scene, subject) == subject_name
    (paid,) = [
        edge.target
        for edge in scene.edges
        if edge.source == subject and answer(edge, "discarded")
    ]
    assert printing(names, scene, paid) == card_name
    assert columns(scene, paid)["zone"] == int(zone) + 1


@pytest.mark.parametrize(
    ("name", "legendary_only"),
    [("Professor Zei, Anthropologist", False), ("Solitary Cell", True)],
)
@torch.no_grad()
def test_discard_activation_pays_before_drawing(
    activation_policy: ScenePolicy, name: str, legendary_only: bool
) -> None:
    legends = {"Mabel, Valley Hero", "Aang, Swift Savior"}
    hand = (*sorted(legends), "Gray Ogre")
    lands = ("Mountain", "Island") if legendary_only else ()
    env = priority_root(hand, (name, *lands), mana_floats="all")
    actor = env.decision_observation().agent.player_index
    if legendary_only:
        choose(env, "(Mountain)")
    choose(env, f"({name})")

    scene = observe(env)
    names = definition_names(env)
    subject = about(scene)
    assert printing(names, scene, subject) == name
    assert columns(scene, subject)["stack_depth"] == 0
    assert ask_text(scene)[0] == word("variant", "Effect::Discard")
    terms = ask_terms(scene)
    assert (TOKEN_KINDS["integer"], 1) in terms
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Hand"),
    ) in terms
    legend_filter = (TOKEN_KINDS["text"], managym.catalog_token_value("legendary"))
    assert (legend_filter in terms) == legendary_only

    prepared = activation_policy.prepare(scene)
    logits, value = activation_policy(prepared)
    assert logits.shape == (env.action_count(),)
    assert logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == env.action_count()
    picked = set()
    for offer in offer_edges(scene):
        row = focused_target(offer)
        (operand,) = literal_parts(offer)
        assert operand.word is None
        assert columns(scene, row)["zone"] == int(managym.ZoneEnum.HAND) + 1
        card = printing(names, scene, row)
        picked.add(card)
        branch = env.clone_env()
        branch.step(prepared.actions[offer.offered])
        # The chosen card is discarded once mana abilities are done (CR
        # 601.2g-h, 602.2b); with no mana owed that is at once.
        assert branch.observation_for_player(actor).agent.zone_counts[
            managym.ZoneEnum.HAND
        ] == (3 if legendary_only else 2)
        if legendary_only:
            paying = observe(branch)
            assert ask_text(paying)[0] == word("variant", "CostComponent::Mana")
            assert (
                paying.nodes[about(paying)].programs[0]
                == scene.nodes[subject].programs[0]
            )
            check_discard_receipt(paying, names, name, card, managym.ZoneEnum.HAND)
            choose(branch, "(Island)")
            spending = observe(branch)
            assert ask_text(spending)[0] == word("variant", "CostComponent::Mana")
            check_discard_receipt(spending, names, name, card, managym.ZoneEnum.HAND)
            position = activation_policy.prepare(spending)
            spend_logits, _ = activation_policy(position)
            assert spend_logits.shape == (2,) and spend_logits.isfinite().all()
            branch.step(position.actions[int(spend_logits.argmax())])

        stacked = observe(branch)
        assert columns(stacked, about(stacked))["stack_depth"] == 1
        check_discard_receipt(stacked, names, name, card)
        before_draw = branch.observation_for_player(actor)
        assert before_draw.agent.zone_counts[managym.ZoneEnum.HAND] == 2
        assert next(
            p for p in before_draw.agent_permanents if p.characteristics.name == name
        ).tapped
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 3
        assert not after.stack_objects
    assert picked == (legends if legendary_only else set(hand))


@torch.no_grad()
def test_discarded_card_stays_linked_to_thrill_of_possibility(
    activation_policy: ScenePolicy,
) -> None:
    spell, card = "Thrill of Possibility", "Gray Ogre"
    env = priority_root((spell, card, "Island"), ("Mountain", "Plains"))
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, spell)
    discard = observe(env)
    assert ask_text(discard)[0] == word("variant", "Effect::Discard")
    assert printing(names, discard, about(discard)) == spell
    position = activation_policy.prepare(discard)
    logits, value = activation_policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    pick = next(
        o
        for o in offer_edges(discard)
        if printing(names, discard, focused_target(o)) == card
    )
    env.step(position.actions[pick.offered])
    stacked = observe(env)
    assert columns(stacked, about(stacked))["stack_depth"] == 1
    check_discard_receipt(stacked, names, spell, card)
    assert (
        env.observation_for_player(actor).agent.zone_counts[managym.ZoneEnum.HAND] == 1
    )
    choose(env, "Pass priority")
    assert env.current_agent_index() == 1 - actor
    check_discard_receipt(observe(env), names, spell, card)
    choose(env, "Pass priority")
    assert (
        env.observation_for_player(actor).agent.zone_counts[managym.ZoneEnum.HAND] == 3
    )


@torch.no_grad()
def test_clue_uses_its_card_rules_program_and_pays_before_drawing() -> None:
    env = priority_root(("Forecasting Fortune Teller",), ("Island",) * 4)
    choose(env, "Forecasting Fortune Teller")
    resolve(env)
    resolve(env)
    scene = observe(env)
    activate, passed = offer_edges(scene)
    assert literal_parts(activate)[0].word == word("variant", "Action::ActivateAbility")
    assert literal_parts(passed)[0].word == word("variant", "Action::PassPriority")
    source = focused_target(activate)
    clue = scene.nodes[source].definition
    assert clue is not None and definition_names(env)[clue] == "Clue Token"
    policy = ScenePolicy(32, 4).eval()
    _, rules = policy.vocabulary.catalog.card_rules[clue]
    assert tuple(literal_parts(activate)[0].text) == rules
    position = policy.prepare(scene)
    assert clue in position.programs.card_definitions
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()

    before = env.decision_observation()
    seat = before.agent.player_index
    hand = before.agent.zone_counts[managym.ZoneEnum.HAND]
    env.step(position.actions[activate.offered])
    paid = env.observation_for_player(seat)
    assert paid.agent.zone_counts[managym.ZoneEnum.HAND] == hand
    assert all(p.registry_key != clue for p in paid.agent_permanents)
    assert sum(p.tapped for p in paid.agent_permanents) == 2 + sum(
        p.tapped for p in before.agent_permanents
    )
    stacked = observe(env)

    ability = stacked.nodes[about(stacked)]
    assert ability.kind == word("NodeKind", "Effect") and ability.definition == clue
    (body,) = ability.programs
    assert any(rules[i : i + len(body)] == tuple(body) for i in range(len(rules)))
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
        o
        for o in offer_edges(scene)
        if literal_parts(o)[0].word == word("variant", "Action::ActivateAbility")
    )
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == offer.target and relation(edge, "Source")
    ]
    (grantor,) = [
        edge.target
        for edge in scene.edges
        if edge.source == offer.target and answer(edge, "grantor")
    ]
    assert printing(names, scene, source) == "Gray Ogre"
    assert printing(names, scene, grantor) == "Fishing Pole"
    env.step(offer.offered)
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
        for offer in offer_edges(scene)
        if literal_parts(offer)[0].word == word("variant", "Action::ActivateAbility")
    ]
    source = focused_target(activate)
    assert printing(names, scene, source) == crawler
    assert columns(scene, source)["zone"] == int(managym.ZoneEnum.HAND) + 1
    definition = scene.nodes[source].definition
    assert definition is not None
    policy = ScenePolicy(32, 4).eval()
    assert (
        tuple(literal_parts(activate)[0].text)
        in policy.vocabulary.catalog.card_rules[definition]
    )
    position = policy.prepare(scene)
    assert definition in position.programs.card_definitions
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )

    env.step(position.actions[activate.offered])
    resolve(env)
    search = observe(env)
    assert ask_text(search)[0] == word("variant", "ZoneType::Library")
    assert printing(names, search, about(search)) == crawler
    raw = env.decision_observation()
    assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 0
    assert all(p.tapped for p in raw.agent_permanents)
    assert [
        c.characteristics.name
        for c in raw.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    ] == [crawler]
    assert {
        printing(names, search, focused_target(o))
        for o in offer_edges(search)
        if o.target != o.source
    } == {"Swamp"}
    pick = next(o for o in offer_edges(search) if o.target != o.source)
    (decline,) = [o for o in offer_edges(search) if o.target == o.source]
    swamp = search.nodes[focused_target(pick)].definition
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
        branch.step(position.actions[offer.offered])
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
    assert ask_text(scene)
    assert printing(names, scene, about(scene)) == kaito
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == about(scene) and relation(edge, "Source")
    ]
    assert object_in(scene.nodes[source], "permanent")
    assert printing(names, scene, source) == kaito
    body = scene.nodes[about(scene)].programs[0]
    assert ask_text(scene) == body
    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    targets = []
    for offer in offer_edges(scene):
        if offer.target != offer.source:
            assert literal_parts(offer)[0].word is None
            target = printing(names, scene, focused_target(offer))
        else:
            assert literal_parts(offer)[0].word == word("variant", "Action::Decline")
            target = None
        targets.append(target)
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        stacked = observe(branch)

        bound = [
            edge
            for edge in stacked.edges
            if edge.source == about(stacked) and answer(edge, "target")
        ]
        assert [printing(names, stacked, e.target) for e in bound] == (
            [target] if target else []
        )
        for edge in bound:
            assert (edge.span.start, edge.span.end) == (0, len(body)) and edge.slot == 0
        resolve(branch)
        discard = observe(branch)
        assert ask_text(discard)[0] == word("variant", "Effect::Discard")
        raw = branch.decision_observation()
        assert raw.agent.zone_counts[managym.ZoneEnum.HAND] == 3
        assert [
            p.characteristics.name
            for p in raw.agent_permanents
            if p.cant_be_blocked_this_turn
        ] == ([target] if target else [])
        affected = [edge for edge in discard.edges if relation(edge, "Affects")]
        assert [printing(names, discard, edge.target) for edge in affected] == (
            [target] if target else []
        )
        for edge in affected:
            assert discard.nodes[edge.source].kind == word("NodeKind", "Effect")
            assert printing(names, discard, edge.source) == kaito
            (effect,) = discard.nodes[edge.source].programs
            for token in ("Modification::CantBeBlocked", "EffectDuration::EndOfTurn"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(token),
                ) in effect
        selected = next(
            o
            for o in offer_edges(discard)
            if printing(names, discard, focused_target(o)) == "Mountain"
        )
        assert literal_parts(selected)[0].word is None
        branch.step(policy.prepare(discard).actions[selected.offered])
        after = branch.observation_for_player(raw.agent.player_index)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 2
        assert [
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ["Mountain"]
    assert set(targets) == {*creatures, None}
