from dataclasses import replace

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.semantic.text_observation import capture_text_decision, submit_response
from manabot.verify.scene_modes import choices, choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    enable_messages,
    focused_target,
    literal_parts,
    mana_remaining,
    offer_edges,
    printing,
    relation,
    word,
)


def test_scene_scores_live_spends_and_preserves_the_native_choice() -> None:
    env = priority_root(("Sol Ring",), ("Mountain", "Forest"), mana_floats="all")
    payer = env.current_agent_index()
    assert payer is not None
    raw = env.observation_for_player(payer)

    def step(kind: managym.ActionEnum) -> managym.Observation:
        index = next(
            i for i, a in enumerate(raw.action_space.actions) if a.action_type == kind
        )
        return env.step(index)[0]

    for _ in range(2):
        raw = step(managym.ActionEnum.TAP_FOR_COST)
    raw = step(managym.ActionEnum.PRIORITY_CAST_SPELL)
    scene = observe(env)
    assert [columns(scene, i)["is_viewer"] for i in range(2)] == [1, 0]
    assert [columns(scene, i)["payer"] for i in range(2)] == [1, 0]
    assert scene.nodes[about(scene)].definition is not None
    assert all(
        value != managym.catalog_token_value("purpose") for _, value in ask_terms(scene)
    )
    red, green = offer_edges(scene)
    assert literal_parts(red)[0].text != literal_parts(green)[0].text

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
        enable_messages(model)
        # Keep mana-color pip differences well above float32 ULP when
        # record_vocabulary growth shifts the seeded weight draw.
        with torch.no_grad():
            model.number.weight.mul_(10.0)
    original = model.prepare(scene)
    logits, value = model(original)
    assert logits.shape == (2,) and logits[0].item() != logits[1].item()
    reversed_input = replace(
        original,
        offer_edges=original.offer_edges.flip(0),
        actions=(green.offered, red.offered),
    )
    reversed_logits, reversed_value = model(reversed_input)
    torch.testing.assert_close(reversed_logits, logits.flip(0))
    torch.testing.assert_close(reversed_value, value)
    action = reversed_input.actions[int(reversed_logits.argmax())]
    assert action == original.actions[int(logits.argmax())]

    other = env.clone_env()
    after = env.step(action)[0]
    alternative = other.step(1 - action)[0]
    (spell,) = after.stack_objects
    assert (
        spell.characteristics is not None and spell.characteristics.name == "Sol Ring"
    )
    assert after.agent.mana != alternative.agent.mana


@torch.no_grad()
def test_scene_preserves_a_restriction_from_production_through_spending() -> None:
    env = priority_root(
        ("Seismic Sense",), ("White Lotus Hideout", "Forest"), mana_floats="all"
    )
    choose(env, "any color (Lesson or Shrine spells only)")
    output = observe(env)
    decision = capture_text_decision(env)
    assert ask_text(output)[0] == word("variant", "Effect::AddMana")
    names = definition_names(env)
    source = output.ask.holder
    assert printing(names, output, source) == "White Lotus Hideout"
    assert columns(output, 0)["payer"] == 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
        enable_messages(model)
        # Keep mana-color pip differences well above float32 ULP when
        # record_vocabulary growth shifts the seeded weight draw.
        with torch.no_grad():
            model.number.weight.mul_(10.0)
    production = model.prepare(output)
    logits, value = model(production)
    assert logits.shape == (5,) and logits.unique().numel() == 5 and value.isfinite()
    restrictions = {managym.catalog_token_value(term) for term in ("Lesson", "Shrine")}
    for color_index, color in enumerate("WUBRG"):
        index = next(
            i
            for i, a in enumerate(decision.actions)
            if f"Add {{{color}}}" in a.description
        )
        offer = offer_edges(output)[production.actions.index(index)]
        assert offer.source == offer.target == source
        (operand,) = literal_parts(offer)
        assert operand.word is None
        assert restrictions <= {value for _, value in operand.text}
        branch = env.clone_env()
        branch.step(offer.offered)
        mana = branch.decision_observation().agent
        assert not any(mana.mana)
        assert tuple(mana.lesson_mana) == tuple(int(i == color_index) for i in range(6))

    for label in (
        "Add {G}",
        "(Forest)",
        "(Seismic Sense)",
    ):
        decision = capture_text_decision(env)
        (choice,) = [offer for offer in decision.actions if label in offer.description]
        submit_response(env, decision, choice.reference)

    scene = observe(env)
    ordinary, restricted = offer_edges(scene)
    assert literal_parts(ordinary)[0].text != literal_parts(restricted)[0].text
    logits, _ = model(model.prepare(scene))
    assert logits[0].item() != logits[1].item()
    # Spending the restricted unit leaves the ordinary green available.
    seat = env.current_agent_index()
    assert seat is not None
    for offer, green_left in [(ordinary, 0), (restricted, 1)]:
        branch = env.clone_env()
        branch.step(offer.offered)
        assert branch.observation_for_player(seat).agent.mana[4] == green_left


def test_scene_mana_output_keeps_filtered_mode_and_announced_payment() -> None:
    env = priority_root(("Seismic Sense",), ("White Lotus Hideout",), mana_floats="all")
    floated = env.clone_env()
    choose(floated, "any color (Lesson or Shrine spells only)")
    green = next(
        i
        for i, a in enumerate(capture_text_decision(floated).actions)
        if "Add {G}" in a.description
    )
    green_program = literal_parts(offer_edges(observe(floated))[green])[0].text
    choose(env, "(Seismic Sense)")
    payment = observe(env)
    assert ask_text(payment)[0] == word("variant", "CostComponent::Mana")
    balance = ask_terms(payment)

    choose(env, "any color (Lesson or Shrine spells only)")
    scene = observe(env)
    (subject,) = [edge.target for edge in scene.edges if answer(edge, "payment")]
    assert printing(definition_names(env), scene, subject) == "Seismic Sense"
    assert balance in scene.nodes[subject].programs
    assert columns(scene, 0)["payer"] == 1
    (choice,) = capture_text_decision(env).actions
    assert "mode 5" in choice.description and "Add {G}" in choice.description
    (offer,) = offer_edges(scene)
    assert offer.offered == 0
    assert literal_parts(offer)[0].text == green_program
    after = env.step(offer.offered)[0]
    (spell,) = after.stack_objects
    assert spell.characteristics is not None
    assert spell.characteristics.name == "Seismic Sense"
    assert spell.mana_spent == 1


@torch.no_grad()
def test_scene_mana_activation_fee_can_pay_or_float_before_spending() -> None:
    env = priority_root(
        (), ("White Lotus Hideout", "Island", "Mountain"), mana_floats="all"
    )
    choose(env, "(Mountain)")
    priority = observe(env)
    activate = choose(env, "Activate ability")
    (announced,) = literal_parts(offer_edges(priority)[activate])
    fee = observe(env)
    subject = about(fee)
    names = definition_names(env)
    assert ask_text(fee)[0] == word("variant", "CostComponent::Mana")
    assert columns(fee, 0)["payer"] == 1
    fee_terms = ask_terms(fee)
    mana_value = word("field", "mana_value")
    assert fee_terms[fee_terms.index(mana_value) + 1] == (TOKEN_KINDS["integer"], 1)
    assert mana_remaining(fee) == 0
    assert fee.nodes[subject].programs[0] == announced.text
    (source,) = [
        e.target for e in fee.edges if e.source == subject and relation(e, "Source")
    ]
    assert printing(names, fee, source) == "White Lotus Hideout"

    labels = choices(env)
    pay = next(
        offer
        for offer in offer_edges(fee)
        if labels[offer.offered] == "Pay the offered cost"
    )
    tap = next(
        offer for offer in offer_edges(fee) if "(Island)" in labels[offer.offered]
    )
    assert len(offer_edges(fee)) == 2
    assert [operand.word for operand in literal_parts(pay)] == [
        word("variant", "Action::PayCost")
    ]
    assert [operand.word for operand in literal_parts(tap)] == [
        word("variant", "Effect::Tap")
    ]
    island = focused_target(tap)
    assert printing(names, fee, island) == "Island"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
    logits, value = model(model.prepare(fee))
    assert logits.shape == (2,) and logits.unique().numel() == 2 and value.isfinite()

    floated = env.clone_env()
    floated.step(tap.offered)
    spend = observe(floated)
    assert ask_text(spend)[0] == word("variant", "CostComponent::Mana")
    assert spend.nodes[about(spend)].programs[0] == announced.text
    assert ask_terms(spend) == fee_terms
    assert mana_remaining(spend) == 0
    logits, _ = model(model.prepare(spend))
    assert logits.shape == (2,) and logits.unique().numel() == 2
    spend_labels = choices(floated)
    (red,) = [
        offer
        for offer in offer_edges(spend)
        if "Spend {R}" in spend_labels[offer.offered]
    ]
    floated.step(red.offered)
    env.step(pay.offered)

    output_programs = []
    for branch, blue_left in ((env, 0), (floated, 1)):
        output = observe(branch)
        assert ask_text(output)[0] == word("variant", "Effect::AddMana")
        assert len(offer_edges(output)) == 5
        output_programs.append(
            [literal_parts(offer)[0].text for offer in offer_edges(output)]
        )
        output_labels = choices(branch)
        (green,) = [
            offer
            for offer in offer_edges(output)
            if "Add {G}" in output_labels[offer.offered]
        ]
        after = branch.step(green.offered)[0]
        assert tuple(after.agent.mana) == (0, blue_left, 0, 0, 1, 0)
        assert not any(after.agent.lesson_mana) and not after.stack_objects
        assert {p.characteristics.name: p.tapped for p in after.agent_permanents} == {
            "White Lotus Hideout": True,
            "Island": bool(blue_left),
            "Mountain": True,
        }
    assert output_programs[0] == output_programs[1]


@torch.no_grad()
def test_scene_mana_activation_taps_the_selected_creatures() -> None:
    env = priority_root(
        (),
        ("Supportive Parents", "Gray Ogre", "Llanowar Elves", "Island"),
        mana_floats="all",
    )
    choose(env, "(Supportive Parents)")
    names = definition_names(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
    remaining = {"Supportive Parents", "Gray Ogre", "Llanowar Elves"}
    for amount, selected in ((2, "Gray Ogre"), (1, "Llanowar Elves")):
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "CostComponent::Tap")
        assert columns(scene, 0)["payer"] == 1
        assert printing(names, scene, about(scene)) == "Supportive Parents"
        cost = ask_terms(scene)
        assert (TOKEN_KINDS["integer"], amount) in cost
        offers = {
            printing(names, scene, focused_target(offer)): offer
            for offer in offer_edges(scene)
        }
        assert offers.keys() == remaining
        assert all(
            literal_parts(offer)[0].word == word("variant", "Effect::Tap")
            for offer in offers.values()
        )
        logits, value = model(model.prepare(scene))
        assert logits.shape == (amount + 1,) and value.isfinite()
        env.step(offers[selected].offered)
        remaining.remove(selected)

    output = observe(env)
    assert ask_text(output)[0] == word("variant", "Effect::AddMana")
    labels = choices(env)
    (blue,) = [
        offer for offer in offer_edges(output) if "Add {U}" in labels[offer.offered]
    ]
    after = env.step(blue.offered)[0]
    assert tuple(after.agent.mana) == (0, 1, 0, 0, 0, 0) and not after.stack_objects
    assert {p.characteristics.name for p in after.agent_permanents if p.tapped} == {
        "Gray Ogre",
        "Llanowar Elves",
    }
