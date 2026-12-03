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
from tests.fixtures.scene_nodes import about, columns, printing, word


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
        value != managym.catalog_token_value("purpose")
        for program in (
            scene.nodes[-1].programs[0],
            *(offer.operands[1].program for offer in scene.offers),
        )
        for _, value in program
    )
    red, green = scene.offers
    assert (
        red.operands[0].program != green.operands[0].program
        and red.operands[1].program == green.operands[1].program
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
    original = model.prepare(scene)
    logits, value = model(original)
    assert logits.shape == (2,) and logits[0].item() != logits[1].item()
    reversed_input = replace(
        original,
        operand_offer=1 - original.operand_offer,
        actions=(green.action, red.action),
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
    assert output.prompt_kind == word("PromptKind", "AddMana")
    names = definition_names(env)
    (source,) = [
        e.target
        for e in output.edges
        if e.source == len(output.nodes) - 1 and e.role == word("EdgeRole", "Source")
    ]
    assert printing(names, output, source) == "White Lotus Hideout"
    assert columns(output, 0)["payer"] == 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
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
        offer = output.offers[production.actions.index(index)]
        assert offer.focus == [source]
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", "AddMana")
        assert restrictions <= {value for _, value in operand.program}
        branch = env.clone_env()
        branch.step(offer.action)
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
    ordinary, restricted = scene.offers
    assert ordinary.operands[0].program != restricted.operands[0].program
    assert ordinary.operands[1].program == restricted.operands[1].program
    logits, _ = model(model.prepare(scene))
    assert logits[0].item() != logits[1].item()
    # Spending the restricted unit leaves the ordinary green available.
    seat = env.current_agent_index()
    assert seat is not None
    for offer, green_left in [(ordinary, 0), (restricted, 1)]:
        branch = env.clone_env()
        branch.step(offer.action)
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
    green_program = observe(floated).offers[green].operands[0].program
    choose(env, "(Seismic Sense)")
    payment = observe(env)
    assert payment.prompt_kind == word("PromptKind", "PayMana")
    (balance,) = payment.nodes[-1].programs

    choose(env, "any color (Lesson or Shrine spells only)")
    scene = observe(env)
    subject = about(scene)
    assert printing(definition_names(env), scene, subject) == "Seismic Sense"
    assert balance in scene.nodes[subject].programs
    assert columns(scene, 0)["payer"] == 1
    (choice,) = capture_text_decision(env).actions
    assert "mode 5" in choice.description and "Add {G}" in choice.description
    (offer,) = scene.offers
    assert offer.action == 0
    assert offer.operands[0].program == green_program
    after = env.step(offer.action)[0]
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
    (announced,) = priority.offers[activate].operands
    fee = observe(env)
    subject = about(fee)
    names = definition_names(env)
    assert fee.prompt_kind == word("PromptKind", "PayMana")
    assert columns(fee, 0)["payer"] == 1
    (balance,) = fee.nodes[-1].programs
    assert (TOKEN_KINDS["integer"], 1) in balance
    assert fee.nodes[subject].programs == [announced.program]
    (source,) = [
        e.target
        for e in fee.edges
        if e.source == subject and e.role == word("EdgeRole", "Source")
    ]
    assert printing(names, fee, source) == "White Lotus Hideout"

    labels = choices(env)
    pay = next(
        offer for offer in fee.offers if labels[offer.action] == "Pay the offered cost"
    )
    tap = next(offer for offer in fee.offers if "(Island)" in labels[offer.action])
    assert len(fee.offers) == 2
    assert [operand.role for operand in pay.operands] == [word("OfferRole", "Pay")]
    assert [operand.role for operand in tap.operands] == [word("OfferRole", "Tap")]
    (island,) = tap.focus
    assert printing(names, fee, island) == "Island"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4).eval()
    logits, value = model(model.prepare(fee))
    assert logits.shape == (2,) and logits.unique().numel() == 2 and value.isfinite()

    floated = env.clone_env()
    floated.step(tap.action)
    spend = observe(floated)
    assert spend.prompt_kind == word("PromptKind", "Spend")
    assert spend.nodes[about(spend)].programs == [announced.program]
    assert spend.nodes[-1].programs == fee.nodes[-1].programs
    logits, _ = model(model.prepare(spend))
    assert logits.shape == (2,) and logits.unique().numel() == 2
    spend_labels = choices(floated)
    (red,) = [
        offer for offer in spend.offers if "Spend {R}" in spend_labels[offer.action]
    ]
    floated.step(red.action)
    env.step(pay.action)

    output_programs = []
    for branch, blue_left in ((env, 0), (floated, 1)):
        output = observe(branch)
        assert output.prompt_kind == word("PromptKind", "AddMana")
        assert len(output.offers) == 5
        output_programs.append([offer.operands[0].program for offer in output.offers])
        output_labels = choices(branch)
        (green,) = [
            offer for offer in output.offers if "Add {G}" in output_labels[offer.action]
        ]
        after = branch.step(green.action)[0]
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
        assert scene.prompt_kind == word("PromptKind", "TapCost")
        assert columns(scene, 0)["payer"] == 1
        assert printing(names, scene, about(scene)) == "Supportive Parents"
        (cost,) = scene.nodes[-1].programs
        assert (TOKEN_KINDS["integer"], amount) in cost
        offers = {
            printing(names, scene, offer.focus[0]): offer for offer in scene.offers
        }
        assert offers.keys() == remaining
        assert all(
            offer.operands[0].role == word("OfferRole", "Tap")
            for offer in offers.values()
        )
        logits, value = model(model.prepare(scene))
        assert logits.shape == (amount + 1,) and value.isfinite()
        env.step(offers[selected].action)
        remaining.remove(selected)

    output = observe(env)
    assert output.prompt_kind == word("PromptKind", "AddMana")
    labels = choices(env)
    (blue,) = [offer for offer in output.offers if "Add {U}" in labels[offer.action]]
    after = env.step(blue.action)[0]
    assert tuple(after.agent.mana) == (0, 1, 0, 0, 0, 0) and not after.stack_objects
    assert {p.characteristics.name for p in after.agent_permanents if p.tapped} == {
        "Gray Ogre",
        "Llanowar Elves",
    }
