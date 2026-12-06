"""Play both branches of cast and resolution payments through their native outcomes."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose, pay as pay_mana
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
    hand_counts,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    relation,
    resolve,
    seeded_policy,
    word,
)

policy = pytest.fixture(scope="module")(seeded_policy)


def source_permanent(scene: _Scene) -> int:
    (source,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene) and relation(arrow, "Source")
    ]
    assert object_in(scene.nodes[source], "permanent")
    return source


def test_greatwurm_projects_counter_removal_objects_and_kinds() -> None:
    wurm, ogre, giant = "Quilled Greatwurm", "Gray Ogre", "Hill Giant"
    env = priority_root((), (wurm, ogre, giant) + ("Forest",) * 6)
    position = env.decision_observation()
    ids = {
        permanent.characteristics.name: permanent.id
        for permanent in position.agent_permanents
    }
    env.edit_game_state(
        [
            managym.GameStateEdit.move_permanent(ids[wurm]),
            managym.GameStateEdit.set_counters(ids[ogre], "plus_one_plus_one", 4),
            managym.GameStateEdit.set_counters(ids[ogre], "stun", 1),
            managym.GameStateEdit.set_counters(ids[giant], "plus_one_plus_one", 1),
        ]
    )
    names = definition_names(env)
    choose(env, wurm)
    objects = observe(env)
    assert objects.ask.remaining == 6
    assert {printing(names, objects, edge.target) for edge in offer_edges(objects)} == {
        ogre,
        giant,
    }

    choose(env, ogre)
    kinds = observe(env)
    assert kinds.ask.remaining == 6
    (selected,) = [edge for edge in kinds.edges if answer(edge, "selected")]
    assert printing(names, kinds, selected.target) == ogre
    assert {tuple(edge.literal) for edge in offer_edges(kinds)} == {
        (word("variant", "CounterKind::plus_one_plus_one"),),
        (word("variant", "CounterKind::stun"),),
    }

    choose(env, "Remove a stun counter")
    assert observe(env).ask.remaining == 5
    for name in (ogre, ogre, ogre, ogre, giant):
        choose(env, name)
    resolve(env)
    assert any(
        card.characteristics.name == wurm
        for card in env.decision_observation().agent_permanents
    )


def test_hopeful_initiate_tracks_counter_cost_across_two_creatures() -> None:
    initiate, trainee, ring = "Hopeful Initiate", "Parish-Blade Trainee", "Sol Ring"
    env = priority_root((), (initiate, trainee) + ("Plains",) * 3, opponent=(ring,))
    ids = {
        permanent.characteristics.name: permanent.id
        for permanent in env.decision_observation().agent_permanents
    }
    env.edit_game_state(
        [
            managym.GameStateEdit.set_counters(ids[trainee], "plus_one_plus_one", 2),
            managym.GameStateEdit.set_counters(ids[trainee], "stun", 1),
            managym.GameStateEdit.set_counters(ids[initiate], "plus_one_plus_one", 1),
        ]
    )
    names = definition_names(env)
    choose(env, initiate)
    choose(env, ring)

    for remaining, selected in ((2, trainee), (1, initiate)):
        position = observe(env)
        assert position.ask.remaining == remaining
        assert word("variant", "CounterKind::plus_one_plus_one") in ask_terms(position)
        offers = {
            printing(names, position, edge.target): edge.offered
            for edge in offer_edges(position)
        }
        assert offers.keys() == {initiate, trainee}
        env.step(offers[selected])

    resolve(env)
    board = env.decision_observation()
    assert all(p.characteristics.name != ring for p in board.opponent_permanents)
    survivors = {p.characteristics.name: p for p in board.agent_permanents}
    assert survivors[trainee].counters == {"stun": 1}
    assert survivors[trainee].characteristics.power == 2
    assert survivors[initiate].characteristics.power == 1


@torch.no_grad()
def test_burst_prices_both_casts_and_keeps_kicker_through_resolution(
    policy: ScenePolicy,
) -> None:
    env = priority_root(("Burst Lightning",), ("Mountain",) * 5)
    choose(env, "(Burst Lightning)")
    caster = env.decision_observation().agent.player_index
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "additional_costs")

    assert printing(definition_names(env), scene, about(scene)) == "Burst Lightning"
    assert word("variant", "AdditionalCost::Kicker") in ask_terms(scene)
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    assert {literal_parts(o)[0].word for o in offer_edges(scene)} == {
        word("variant", "Action::PayCost"),
        word("variant", "Action::Decline"),
    }
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        kicked = operand.word == word("variant", "Action::PayCost")
        mana = 5 if kicked else 1
        words = operand.text
        assert words[words.index(word("field", "mana_value")) + 1] == (
            TOKEN_KINDS["integer"],
            mana,
        )
        assert word("field", "purpose") not in words
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        target = observe(branch)
        assert columns(target, about(target))["kicked"] == kicked
        choose(branch, "Target Opponent")
        stacked = observe(branch)
        assert columns(stacked, about(stacked))["kicked"] == kicked
        (spell,) = branch.decision_observation().stack_objects
        assert spell.mana_spent == mana
        resolve(branch)
        assert branch.observation_for_player(caster).opponent.life == (
            16 if kicked else 18
        )


@torch.no_grad()
def test_drill_offers_the_reflexive_trigger_only_on_the_tap_branch(
    policy: ScenePolicy,
) -> None:
    drill = "The Fire Nation Drill"
    env = priority_root((drill,), ("Swamp",) * 4, opponent=("Gray Ogre", "Craw Wurm"))
    choose(env, drill)
    resolve(env)  # The Drill enters.
    resolve(env)  # Its triggered ability offers the tap.
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::MayPay")
    assert printing(names, scene, source_permanent(scene)) == drill
    pay, decline = offer_edges(scene)
    assert literal_parts(pay)[0].word == word("variant", "Action::PayCost")
    assert literal_parts(decline)[0].word == word("variant", "Action::Decline")
    for effect in ("Effect::Tap", "Effect::WhenYouDo", "Effect::Destroy"):
        assert word("variant", effect) in literal_parts(pay)[0].text
        assert word("variant", effect) not in literal_parts(decline)[0].text
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    for offer, tapped in [(decline, False), (pay, True)]:
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        if tapped:
            target = observe(branch)
            assert ask_text(target)
            assert printing(names, target, source_permanent(target)) == drill
            (ogre,) = offer_edges(target)
            assert printing(names, target, focused_target(ogre)) == "Gray Ogre"
            branch.step(policy.prepare(target).actions[ogre.offered])
            stacked = observe(branch)
            assert printing(names, stacked, source_permanent(stacked)) == drill
            (victim,) = [
                a.target
                for a in stacked.edges
                if a.source == about(stacked) and answer(a, "target")
            ]
            assert printing(names, stacked, victim) == "Gray Ogre"
            resolve(branch)
        board = branch.observation_for_player(actor)
        assert not board.stack_objects
        assert (
            next(
                p for p in board.agent_permanents if p.characteristics.name == drill
            ).tapped
            == tapped
        )
        assert {p.characteristics.name for p in board.opponent_permanents} == (
            {"Craw Wurm"} if tapped else {"Gray Ogre", "Craw Wurm"}
        )


def test_thirst_for_discovery_offers_only_basic_lands_and_decline() -> None:
    env = priority_root(
        ("Thirst for Discovery", "Island", "Gray Ogre"), ("Island",) * 3
    )
    choose(env, "(Thirst for Discovery)")
    resolve(env)

    scene = observe(env)
    assert word("variant", "PaymentCost::DiscardMatching") in ask_terms(scene)
    offers = offer_edges(scene)
    (decline,) = [offer for offer in offers if offer.target == offer.source]
    assert literal_parts(decline)[0].word == word("variant", "Action::Decline")
    names = definition_names(env)
    assert {
        printing(names, scene, offer.target) for offer in offers if offer != decline
    } == {"Island"}


def test_ward_decline_names_the_spell_it_counters(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Lightning Bolt",), ("Mountain",), opponent=("Sire of Seven Deaths",)
    )
    choose(env, "(Lightning Bolt)")
    choose(env, "(Sire of Seven Deaths)")
    pay_mana(env)
    priority = observe(env)
    names = definition_names(env)
    ward = about(priority)
    (cause,) = [
        edge.target
        for edge in priority.edges
        if edge.source == ward and answer(edge, "context")
    ]
    assert (
        printing(names, priority, source_permanent(priority)) == "Sire of Seven Deaths"
    )
    assert printing(names, priority, cause) == "Lightning Bolt"
    assert object_in(priority.nodes[cause], "spell")
    resolve(env)
    scene = observe(env)
    price = ask_terms(scene)
    assert (
        word("variant", "PaymentCost::Life") in price
        and (TOKEN_KINDS["integer"], 7) in price
    )
    pay, decline = offer_edges(scene)
    assert pay.target == pay.source
    assert literal_parts(decline)[1].word == word("field", "counters_on_decline")
    assert decline.source == decline.target
    (countered,) = [
        edge.target for edge in scene.edges if answer(edge, "counters_on_decline")
    ]
    assert printing(definition_names(env), scene, countered) == "Lightning Bolt"
    position = policy.prepare(scene)
    caster = env.decision_observation().agent.player_index
    for offer, paid in [(pay, True), (decline, False)]:
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        board = branch.observation_for_player(caster)
        assert board.agent.life == (13 if paid else 20)
        assert len(board.stack_objects) == int(paid)


def test_crew_shows_selected_creatures_until_the_finish_offer_commits() -> None:
    env = priority_root((), ("Cultivator's Caravan", "Hill Giant", "Gray Ogre"))
    choose(env, "Activate ability of")
    choose(env, "Tap Hill Giant to crew")
    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "CostComponent::TapPower")
    (selected,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene) and answer(arrow, "selected")
    ]
    assert printing(names, scene, selected) == "Hill Giant"
    assert columns(scene, selected)["tapped"] == 0
    tap, finish = offer_edges(scene)
    assert literal_parts(tap)[0].word == word("variant", "Effect::Tap")
    assert printing(names, scene, focused_target(tap)) == "Gray Ogre"
    assert literal_parts(finish)[0].word == word("variant", "Action::Decline")

    env.step(finish.offered)
    scene = observe(env)
    (paid,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene) and answer(arrow, "tapped")
    ]
    assert printing(names, scene, paid) == "Hill Giant"
    assert columns(scene, paid)["tapped"] == 1


def test_waterbend_taps_pay_down_the_remaining_cost(policy: ScenePolicy) -> None:
    env = priority_root(
        ("Waterbending Lesson",), ("Island",) * 4 + ("Gray Ogre", "Prophetic Prism")
    )
    choose(env, "(Waterbending Lesson)")
    resolve(env)
    names = definition_names(env)
    for name, remaining in [("Gray Ogre", 2), ("Prophetic Prism", 1)]:
        scene = observe(env)
        price = ask_terms(scene)
        assert word("variant", "PaymentCost::Waterbend") in price
        assert (TOKEN_KINDS["integer"], remaining) in price
        assert any(
            literal_parts(o)[0].word == word("variant", "Action::Decline")
            for o in offer_edges(scene)
        ) == (remaining == 2)
        tap = next(
            o
            for o in offer_edges(scene)
            if literal_parts(o)[0].word == word("field", "waterbend")
            and printing(names, scene, focused_target(o)) == name
        )
        env.step(policy.prepare(scene).actions[tap.offered])
    finish = observe(env)
    pay = next(
        o
        for o in offer_edges(finish)
        if literal_parts(o)[0].word == word("variant", "Action::PayCost")
    )
    env.step(policy.prepare(finish).actions[pay.offered])
    assert not env.decision_observation().stack_objects


def mana_value(program: list[tuple[int, int]]) -> int:
    kind, value = program[program.index(word("field", "mana_value")) + 1]
    assert kind == TOKEN_KINDS["integer"]
    return value


@torch.no_grad()
def test_wildborn_preserver_offers_payable_x_and_decline(policy: ScenePolicy) -> None:
    preserver = "Wildborn Preserver"
    env = priority_root(
        ("Gray Ogre",), (preserver, "Mountain", "Forest", "Forest", "Forest", "Forest")
    )
    actor = env.decision_observation().agent.player_index
    choose(env, "Gray Ogre")
    resolve(env)  # Cast the Ogre using the Mountain and two Forests.
    resolve(env)  # The Preserver's trigger now asks for X.

    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "x")
    assert printing(names, scene, source_permanent(scene)) == preserver
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (4,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 4

    seen: set[int | None] = set()
    for offer in offer_edges(scene):
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        first = literal_parts(offer)[0]
        if first.word == word("variant", "Action::Decline"):
            assert len(literal_parts(offer)) == 1 and not first.text
            x = None
        else:
            amount, paid = literal_parts(offer)
            assert amount.word is None
            ((kind, x),) = amount.text
            assert kind == TOKEN_KINDS["integer"]
            assert paid.word == word("variant", "Action::PayCost")
            assert word("variant", "Effect::WhenYouDo") in paid.text
            assert word("variant", "EffectValue::X") in paid.text
            payment = observe(branch)
            assert ask_text(payment)[0] == word("variant", "Effect::MayPay")
            assert printing(names, payment, source_permanent(payment)) == preserver
            price = ask_terms(payment)
            assert mana_value(price) == x
            (pay,) = [
                option
                for option in offer_edges(payment)
                if literal_parts(option)[0].word == paid.word
            ]
            assert literal_parts(pay)[0].text == paid.text
            branch.step(policy.prepare(payment).actions[pay.offered])
            stacked = observe(branch)
            assert printing(names, stacked, source_permanent(stacked)) == preserver
            assert columns(stacked, about(stacked))["x"] == x
            resolve(branch)
        seen.add(x)

        board = branch.observation_for_player(actor)
        assert not board.stack_objects
        (creature,) = [
            p for p in board.agent_permanents if p.characteristics.name == preserver
        ]
        assert creature.plus1_counters == (x or 0)
        assert sum(
            p.characteristics.name == "Forest" and p.tapped
            for p in board.agent_permanents
        ) == 2 + (x or 0)
    assert seen == {None, 0, 1, 2}


@torch.no_grad()
def test_deadly_precision_prices_sacrifice_or_mana_and_keeps_the_reserved_card(
    policy: ScenePolicy,
) -> None:
    spell, victim = "Deadly Precision", "Craw Wurm"
    candidates = {"Gray Ogre", "Prophetic Prism"}
    env = priority_root(
        (spell,), ("Swamp",) * 5 + ("Gray Ogre", "Prophetic Prism"), opponent=(victim,)
    )
    caster = env.decision_observation().agent.player_index
    choose(env, spell)
    names = definition_names(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "additional_costs")
    assert printing(names, scene, about(scene)) == spell
    assert len(offer_edges(scene)) == 2
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.unique().numel() == 2
    assert logits.isfinite().all() and value.isfinite()

    cast_branches: dict[str | None, managym.Env] = {}
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        assert operand.word == word("variant", "Action::PayCost")
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        choose(branch, victim)
        payment = observe(branch)
        announcement = about(payment)
        (target,) = [
            edge.target
            for edge in payment.edges
            if edge.source == announcement and answer(edge, "target")
        ]
        assert printing(names, payment, target) == victim
        if ask_text(payment)[0] == word("variant", "CostComponent::Mana"):
            assert mana_value(ask_terms(payment)) == 5
            cast_branches[None] = branch
            continue

        assert ask_text(payment)[0] == word("variant", "CostComponent::Sacrifice")
        position_for_sacrifice = policy.prepare(payment)
        for sacrifice_offer in offer_edges(payment):
            focus = focused_target(sacrifice_offer)
            (cost,) = literal_parts(sacrifice_offer)
            assert cost.word == word("variant", "CostComponent::Sacrifice")
            assert mana_value(cost.text) == 1
            sacrifice = printing(names, payment, focus)
            selected = branch.clone_env()
            selected.step(position_for_sacrifice.actions[sacrifice_offer.offered])
            cast_branches[sacrifice] = selected

    assert cast_branches.keys() == candidates | {None}
    for sacrifice, branch in cast_branches.items():
        paid = 5 if sacrifice is None else 1
        payment = observe(branch)
        assert ask_text(payment)[0] == word("variant", "CostComponent::Mana")
        assert mana_value(ask_terms(payment)) == paid
        announcement = about(payment)
        assert [
            printing(names, payment, edge.target)
            for edge in payment.edges
            if edge.source == announcement and answer(edge, "sacrificed")
        ] == ([] if sacrifice is None else [sacrifice])
        before = branch.observation_for_player(caster)
        assert candidates <= {p.characteristics.name for p in before.agent_permanents}
        for _ in range(paid):
            choose(branch, "Tap Swamp for {B}")
        (stacked,) = branch.decision_observation().stack_objects
        assert stacked.mana_spent == paid
        resolve(branch)
        after = branch.observation_for_player(caster)
        surviving = {p.characteristics.name for p in after.agent_permanents}
        assert surviving & candidates == {
            name for name in candidates if name != sacrifice
        }
        assert not after.opponent_permanents
        assert any(
            card.characteristics.name == victim
            and card.zone == managym.ZoneEnum.GRAVEYARD
            for card in after.opponent_cards
        )


@torch.no_grad()
def test_countersculpt_scores_both_behold_offers_and_the_mana_alternative(
    policy: ScenePolicy,
) -> None:
    spell, victim = "Countersculpt", "Gray Ogre"
    hand_jace, board_jace = "The Theorist, Jace Beleren", "Jace, Reality Sculptor"
    # Hideout gives manual payment an alternative to tapping Islands.
    env = priority_root(
        (spell, victim, hand_jace, "Forest"),
        ("Mountain",) * 3 + ("Island",) * 3 + ("White Lotus Hideout", board_jace),
    )
    caster = env.decision_observation().agent.player_index
    opponent = 1 - caster
    names = definition_names(env)
    (hand_definition,) = [key for key, name in names.items() if name == hand_jace]
    (hand_card,) = [
        card.id
        for card in env.decision_observation().agent_cards
        if card.characteristics.name == hand_jace and card.zone == managym.ZoneEnum.HAND
    ]
    (permanent,) = [
        permanent.id
        for permanent in env.decision_observation().agent_permanents
        if permanent.characteristics.name == board_jace
    ]
    env.edit_game_state([managym.GameStateEdit.set_counters(permanent, "loyalty", 5)])
    choose(env, victim)
    for _ in range(3):
        choose(env, "Tap Mountain for {R}")
    choose(env, spell)

    cost = observe(env)
    assert ask_text(cost)[0] == word("field", "additional_costs")
    assert printing(names, cost, about(cost)) == spell
    position = policy.prepare(cost)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.unique().numel() == 2
    assert logits.isfinite().all() and value.isfinite()
    paths: dict[str | None, managym.Env] = {}
    for offer in offer_edges(cost):
        (payment,) = literal_parts(offer)
        assert payment.word == word("variant", "Action::PayCost")
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
        choose(branch, victim)
        prompt = observe(branch)
        if word("variant", "CostComponent::Behold") not in payment.text:
            assert word("variant", "CostComponent::Mana") in payment.text
            assert mana_value(payment.text) == 1
            assert ask_text(prompt)[0] == word("variant", "CostComponent::Mana")
            paths[None] = branch
            continue

        assert ask_text(prompt)[0] == word("variant", "CostComponent::Behold")
        assert printing(names, prompt, about(prompt)) == spell
        terms = ask_terms(prompt)
        assert word("text", "Jace") in terms
        assert mana_value(terms) == 2
        before = branch.observation_for_player(opponent)
        assert not before.opponent.known_hand
        assert not any(
            card.zone == managym.ZoneEnum.HAND for card in before.opponent_cards
        )
        selection = policy.prepare(prompt)
        scores, value = policy(selection)
        assert scores.shape == (2,) and scores.unique().numel() == 2
        assert scores.isfinite().all() and value.isfinite()
        for pick in offer_edges(prompt):
            focus = focused_target(pick)
            (operand,) = literal_parts(pick)
            card_name = printing(names, prompt, focus)
            expected = "RevealToBehold" if card_name == hand_jace else "Behold"
            assert (
                operand.word
                == {"RevealToBehold": word("field", "revealed"), "Behold": None}[
                    expected
                ]
            )
            assert prompt.nodes[focus].kind == word("NodeKind", "Object")
            paid = branch.clone_env()
            paid.step(selection.actions[pick.offered])
            paths[card_name] = paid

    assert paths.keys() == {None, hand_jace, board_jace}
    for beheld, branch in paths.items():
        paid_mana = 3 if beheld is None else 2
        payment_scene = observe(branch)
        assert ask_text(payment_scene)[0] == word("variant", "CostComponent::Mana")
        assert mana_value(ask_terms(payment_scene)) == paid_mana
        for _ in range(paid_mana):
            choose(branch, "Tap Island for {U}")
        top = branch.decision_observation().stack_objects[0]
        assert top.characteristics is not None and top.characteristics.name == spell
        assert top.mana_spent == paid_mana

        payer_view = observe(branch)
        choose(branch, "Pass priority")
        assert branch.current_agent_index() == opponent
        opponent_view = observe(branch)
        for scene in (payment_scene, payer_view, opponent_view):
            subject = about(scene)
            assert printing(names, scene, subject) == spell
            assert [
                printing(names, scene, edge.target)
                for edge in scene.edges
                if edge.source == subject and answer(edge, "beheld")
            ] == ([] if beheld is None else [beheld])

        revealed = beheld == hand_jace
        opponent_observation = branch.observation_for_player(opponent)
        assert [
            card.id
            for card in opponent_observation.opponent_cards
            if card.zone == managym.ZoneEnum.HAND
        ] == ([hand_card] if revealed else [])
        choose(branch, "Pass priority")
        empower = observe(branch)
        (pick_token,) = offer_edges(empower)
        assert printing(names, empower, focused_target(pick_token)) == "Jace Token"
        branch.step(policy.prepare(empower).actions[pick_token.offered])
        resolved = branch.observation_for_player(caster)
        assert not resolved.stack_objects
        assert any(
            card.characteristics.name == victim
            and card.zone == managym.ZoneEnum.GRAVEYARD
            for card in resolved.agent_cards
        )
        (jace_token,) = [
            permanent
            for permanent in resolved.agent_permanents
            if permanent.characteristics.name == "Jace Token"
        ]
        assert jace_token.counters["loyalty"] == 1

        choose(branch, "Pass priority")
        assert branch.current_agent_index() == opponent
        after = observe(branch)
        assert hand_counts(branch, after).get(names[hand_definition], 0) == int(
            revealed
        )


@torch.no_grad()
@pytest.mark.parametrize(
    "subject,helpers",
    [
        ("Invasion Submersible", ("Gray Ogre", "Prophetic Prism", "Craw Wurm")),
        ("Lightning Strike", ("Gray Ogre", "Prophetic Prism")),
    ],
)
def test_announced_waterbend_taps_pay_for_activation_and_exile_cast(
    policy: ScenePolicy, subject: str, helpers: tuple[str, ...]
) -> None:
    if subject == "Invasion Submersible":
        env = priority_root((), (subject, *helpers))
        caster = env.decision_observation().agent.player_index
        choose(env, "Activate ability of")
    else:
        hama = "Hama, the Bloodbender"
        env = priority_root(
            (hama, subject), ("Island",) * 5 + helpers, opponent=("Mountain",) * 2
        )
        caster = env.decision_observation().agent.player_index
        env.scenario_clear_hand(caster)
        env.scenario_force_card_in_hand(caster, hama)
        env.scenario_clear_hand(1 - caster)
        env.scenario_force_card_in_hand(1 - caster, subject)
        env.scenario_refresh()
        choose(env, hama)
        for _ in range(3):
            choose(env, "Choose {U} for {U/B}")
        resolve(env)
        choose(env, "Target Opponent")
        choose(env, "Pass priority")
        choose(env, subject)
        choose(env, "Target Opponent")
        resolve(env)
        resolve(env)
        choose(env, subject)  # Exile the Strike from the opponent's graveyard.
        choose(env, subject)  # Cast it for its mana value by waterbending.
        choose(env, "Target Opponent")

    names = definition_names(env)
    for remaining, helper in zip(range(len(helpers), 0, -1), helpers, strict=True):
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "CostComponent::Mana")
        assert printing(names, scene, about(scene)) == subject
        assert mana_value(ask_terms(scene)) == remaining
        (tap,) = [
            o
            for o in offer_edges(scene)
            if o.target != o.source
            and printing(names, scene, focused_target(o)) == helper
        ]
        assert columns(scene, focused_target(tap))["tapped"] == 0
        (operand,) = literal_parts(tap)
        assert operand.word is None
        assert word("variant", "Toward::Waterbend") in operand.text
        assert word("variant", "Color::Generic") in operand.text
        assert word("variant", "Toward::Waterbend") in operand.text
        position = policy.prepare(scene)
        logits, value = policy(position)
        assert (
            logits.shape == (env.action_count(),)
            and logits.isfinite().all()
            and value.isfinite()
        )
        env.step(position.actions[tap.offered])

    (stacked,) = env.decision_observation().stack_objects
    assert stacked.mana_spent == 0
    resolve(env)
    board = env.observation_for_player(caster)
    assert {p.characteristics.name for p in board.agent_permanents if p.tapped} >= set(
        helpers
    )
    if subject == "Invasion Submersible":
        (submersible,) = [
            p for p in board.agent_permanents if p.characteristics.name == subject
        ]
        assert (
            submersible.characteristics.power,
            submersible.characteristics.toughness,
        ) == (3, 3)
        assert not submersible.tapped
    else:
        assert board.agent.life == 17 and board.opponent.life == 17
    assert not board.stack_objects


@torch.no_grad()
def test_convoke_tap_offers_each_pip_and_steps_both_payments(
    policy: ScenePolicy,
) -> None:
    spell, creature = "Appeal to Eirdu", "Healer's Hawk"
    env = priority_root((spell,), (creature, "Gray Ogre") + ("Plains",) * 4)
    caster = env.decision_observation().agent.player_index
    choose(env, spell)
    choose(env, creature)
    choose(env, "Decline / finish")
    names = definition_names(env)
    scene = observe(env)
    (tap,) = [
        o
        for o in offer_edges(scene)
        if o.target != o.source
        and printing(names, scene, focused_target(o)) == creature
    ]
    assert columns(scene, focused_target(tap))["tapped"] == 0
    assert len(literal_parts(tap)) == 2
    assert {
        color
        for operand in literal_parts(tap)
        for color in ("White", "Generic")
        if word("variant", f"Color::{color}") in operand.text
    } == {"White", "Generic"}
    env.step(policy.prepare(scene).actions[tap.offered])

    choose_pip = observe(env)
    assert ask_text(choose_pip)[0] == word("variant", "CostComponent::TapPays")
    assert printing(names, choose_pip, about(choose_pip)) == spell
    assert ask_terms(choose_pip) == ask_terms(scene)
    position = policy.prepare(choose_pip)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    remainders = set()
    for offered, choice in zip(
        literal_parts(tap), offer_edges(choose_pip), strict=True
    ):
        focus = focused_target(choice)
        assert printing(names, choose_pip, focus) == creature
        assert columns(choose_pip, focus)["tapped"] == 1
        (selected,) = literal_parts(choice)
        assert selected.word == offered.word is None
        assert selected.text == offered.text
        assert word("variant", "Toward::Convoke") in selected.text
        branch = env.clone_env()
        branch.step(position.actions[choice.offered])
        payment = observe(branch)
        assert ask_text(payment)[0] == word("variant", "CostComponent::Mana")
        remaining = ask_terms(payment)
        assert mana_value(remaining) == 3
        assert selected.text == offered.text
        remainders.add(tuple(remaining))
        resolve(branch)
        board = branch.observation_for_player(caster)
        assert not board.stack_objects
        (hawk,) = [
            p for p in board.agent_permanents if p.characteristics.name == creature
        ]
        assert hawk.tapped and hawk.characteristics.power == 3
    assert len(remainders) == 2
