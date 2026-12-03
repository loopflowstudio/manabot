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
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


@pytest.fixture(scope="module")
def policy() -> ScenePolicy:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        return ScenePolicy(32, 4).eval()


def token(kind: str, name: str) -> tuple[int, int]:
    return TOKEN_KINDS[kind], managym.catalog_token_value(name)


def source_permanent(scene: _Scene) -> int:
    (source,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene) and arrow.role == word("EdgeRole", "Source")
    ]
    assert scene.nodes[source].kind == word("NodeKind", "Permanent")
    return source


@torch.no_grad()
def test_burst_prices_both_casts_and_keeps_kicker_through_resolution(
    policy: ScenePolicy,
) -> None:
    env = priority_root(("Burst Lightning",), ("Mountain",) * 5)
    choose(env, "(Burst Lightning)")
    caster = env.decision_observation().agent.player_index
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "CastCost")

    assert printing(definition_names(env), scene, about(scene)) == "Burst Lightning"
    assert token("variant", "AdditionalCost::Kicker") in scene.nodes[-1].programs[0]
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    assert {o.operands[0].role for o in scene.offers} == {
        word("OfferRole", "Pay"),
        word("OfferRole", "Decline"),
    }
    for offer in scene.offers:
        (operand,) = offer.operands
        kicked = operand.role == word("OfferRole", "Pay")
        mana = 5 if kicked else 1
        words = operand.program
        assert words[words.index(token("field", "mana_value")) + 1] == (
            TOKEN_KINDS["integer"],
            mana,
        )
        assert token("field", "purpose") not in words
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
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
    assert scene.prompt_kind == word("PromptKind", "ResolutionPayment")
    assert printing(names, scene, source_permanent(scene)) == drill
    pay, decline = scene.offers
    assert pay.operands[0].role == word("OfferRole", "Pay")
    assert decline.operands[0].role == word("OfferRole", "Decline")
    for effect in ("Effect::Tap", "Effect::WhenYouDo", "Effect::Destroy"):
        assert token("variant", effect) in pay.operands[0].program
        assert token("variant", effect) not in decline.operands[0].program
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    for offer, tapped in [(decline, False), (pay, True)]:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        if tapped:
            target = observe(branch)
            assert target.prompt_kind == word("PromptKind", "Target")
            assert printing(names, target, source_permanent(target)) == drill
            (ogre,) = target.offers
            assert printing(names, target, ogre.focus[0]) == "Gray Ogre"
            branch.step(policy.prepare(target).actions[ogre.action])
            stacked = observe(branch)
            assert printing(names, stacked, source_permanent(stacked)) == drill
            (victim,) = [
                a.target
                for a in stacked.edges
                if a.source == about(stacked) and a.role == word("EdgeRole", "Target")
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
        if edge.source == ward and edge.role == word("EdgeRole", "TriggeredBy")
    ]
    assert (
        printing(names, priority, source_permanent(priority)) == "Sire of Seven Deaths"
    )
    assert printing(names, priority, cause) == "Lightning Bolt"
    assert priority.nodes[cause].kind == word("NodeKind", "Spell")
    resolve(env)
    scene = observe(env)
    (price,) = scene.nodes[-1].programs
    assert (
        token("variant", "PaymentCost::Life") in price
        and (TOKEN_KINDS["integer"], 7) in price
    )
    pay, decline = scene.offers
    assert not pay.focus
    assert decline.operands[1].role == word("OfferRole", "CounterOnDecline")
    assert printing(definition_names(env), scene, decline.focus[0]) == "Lightning Bolt"
    position = policy.prepare(scene)
    caster = env.decision_observation().agent.player_index
    for offer, paid in [(pay, True), (decline, False)]:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        board = branch.observation_for_player(caster)
        assert board.agent.life == (13 if paid else 20)
        assert len(board.stack_objects) == int(paid)


def test_crew_shows_selected_creatures_until_the_finish_offer_commits() -> None:
    env = priority_root((), ("Cultivator's Caravan", "Hill Giant", "Gray Ogre"))
    choose(env, "Activate ability of")
    choose(env, "Tap Hill Giant to crew")
    names = definition_names(env)
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "Crew")
    (selected,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene) and arrow.role == word("EdgeRole", "Selected")
    ]
    assert printing(names, scene, selected) == "Hill Giant"
    assert columns(scene, selected)["tapped"] == 0
    tap, finish = scene.offers
    assert tap.operands[0].role == word("OfferRole", "Tap")
    assert printing(names, scene, tap.focus[0]) == "Gray Ogre"
    assert finish.operands[0].role == word("OfferRole", "Finish")

    env.step(finish.action)
    scene = observe(env)
    (paid,) = [
        arrow.target
        for arrow in scene.edges
        if arrow.source == about(scene)
        and arrow.role == word("EdgeRole", "TappedForPower")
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
        (price,) = scene.nodes[-1].programs
        assert token("variant", "PaymentCost::Waterbend") in price
        assert (TOKEN_KINDS["integer"], remaining) in price
        assert any(
            o.operands[0].role == word("OfferRole", "Decline") for o in scene.offers
        ) == (remaining == 2)
        tap = next(
            o
            for o in scene.offers
            if o.operands[0].role == word("OfferRole", "Waterbend")
            and printing(names, scene, o.focus[0]) == name
        )
        env.step(policy.prepare(scene).actions[tap.action])
    finish = observe(env)
    pay = next(
        o for o in finish.offers if o.operands[0].role == word("OfferRole", "Pay")
    )
    env.step(policy.prepare(finish).actions[pay.action])
    assert not env.decision_observation().stack_objects


def mana_value(program: list[tuple[int, int]]) -> int:
    kind, value = program[program.index(token("field", "mana_value")) + 1]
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
    assert scene.prompt_kind == word("PromptKind", "ChoosePaymentX")
    assert printing(names, scene, source_permanent(scene)) == preserver
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (4,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 4

    seen: set[int | None] = set()
    for offer in scene.offers:
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        first = offer.operands[0]
        if first.role == word("OfferRole", "Decline"):
            assert len(offer.operands) == 1 and not first.program
            x = None
        else:
            amount, paid = offer.operands
            assert amount.role == word("OfferRole", "X")
            ((kind, x),) = amount.program
            assert kind == TOKEN_KINDS["integer"]
            assert paid.role == word("OfferRole", "Pay")
            assert token("variant", "Effect::WhenYouDo") in paid.program
            assert token("variant", "EffectValue::X") in paid.program
            payment = observe(branch)
            assert payment.prompt_kind == word("PromptKind", "ResolutionPayment")
            assert printing(names, payment, source_permanent(payment)) == preserver
            (price,) = payment.nodes[-1].programs
            assert mana_value(price) == x
            (pay,) = [
                option
                for option in payment.offers
                if option.operands[0].role == paid.role
            ]
            assert pay.operands[0].program == paid.program
            branch.step(policy.prepare(payment).actions[pay.action])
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
    assert scene.prompt_kind == word("PromptKind", "AdditionalCost")
    assert printing(names, scene, about(scene)) == spell
    assert len(scene.offers) == 2
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.unique().numel() == 2
    assert logits.isfinite().all() and value.isfinite()

    cast_branches: dict[str | None, managym.Env] = {}
    for offer in scene.offers:
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", "Pay")
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        choose(branch, victim)
        payment = observe(branch)
        announcement = about(payment)
        (target,) = [
            edge.target
            for edge in payment.edges
            if edge.source == announcement and edge.role == word("EdgeRole", "Target")
        ]
        assert printing(names, payment, target) == victim
        if payment.prompt_kind == word("PromptKind", "PayMana"):
            assert mana_value(payment.nodes[-1].programs[0]) == 5
            cast_branches[None] = branch
            continue

        assert payment.prompt_kind == word("PromptKind", "SacrificeCost")
        position_for_sacrifice = policy.prepare(payment)
        for sacrifice_offer in payment.offers:
            (focus,) = sacrifice_offer.focus
            (cost,) = sacrifice_offer.operands
            assert cost.role == word("OfferRole", "Sacrifice")
            assert mana_value(cost.program) == 1
            sacrifice = printing(names, payment, focus)
            selected = branch.clone_env()
            selected.step(position_for_sacrifice.actions[sacrifice_offer.action])
            cast_branches[sacrifice] = selected

    assert cast_branches.keys() == candidates | {None}
    for sacrifice, branch in cast_branches.items():
        paid = 5 if sacrifice is None else 1
        payment = observe(branch)
        assert payment.prompt_kind == word("PromptKind", "PayMana")
        assert mana_value(payment.nodes[-1].programs[0]) == paid
        announcement = about(payment)
        assert [
            printing(names, payment, edge.target)
            for edge in payment.edges
            if edge.source == announcement
            and edge.role == word("EdgeRole", "ReservedSacrifice")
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
    assert cost.prompt_kind == word("PromptKind", "AdditionalCost")
    assert printing(names, cost, about(cost)) == spell
    position = policy.prepare(cost)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.unique().numel() == 2
    assert logits.isfinite().all() and value.isfinite()
    paths: dict[str | None, managym.Env] = {}
    for offer in cost.offers:
        (payment,) = offer.operands
        assert payment.role == word("OfferRole", "Pay")
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        choose(branch, victim)
        prompt = observe(branch)
        if token("variant", "CostComponent::Behold") not in payment.program:
            assert token("variant", "CostComponent::Mana") in payment.program
            assert mana_value(payment.program) == 1
            assert prompt.prompt_kind == word("PromptKind", "PayMana")
            paths[None] = branch
            continue

        assert prompt.prompt_kind == word("PromptKind", "Behold")
        assert printing(names, prompt, about(prompt)) == spell
        (terms,) = prompt.nodes[-1].programs
        assert token("text", "Jace") in terms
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
        for pick in prompt.offers:
            (focus,) = pick.focus
            (operand,) = pick.operands
            card_name = printing(names, prompt, focus)
            expected = "RevealToBehold" if card_name == hand_jace else "Behold"
            assert operand.role == word("OfferRole", expected)
            assert prompt.nodes[focus].kind == word(
                "NodeKind", "Card" if card_name == hand_jace else "Permanent"
            )
            paid = branch.clone_env()
            paid.step(selection.actions[pick.action])
            paths[card_name] = paid

    assert paths.keys() == {None, hand_jace, board_jace}
    for beheld, branch in paths.items():
        paid_mana = 3 if beheld is None else 2
        payment_scene = observe(branch)
        assert payment_scene.prompt_kind == word("PromptKind", "PayMana")
        assert mana_value(payment_scene.nodes[-1].programs[0]) == paid_mana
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
                if edge.source == subject
                and edge.role == word("EdgeRole", "BeheldForCost")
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
        (pick_token,) = empower.offers
        assert [printing(names, empower, row) for row in pick_token.focus] == [
            "Jace Token"
        ]
        branch.step(policy.prepare(empower).actions[pick_token.action])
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
        assert not any(
            node.kind == word("NodeKind", "Card") and node.definition == hand_definition
            for node in after.nodes
        )
        assert [
            badge
            for badge in after.nodes[1].programs
            if badge[0] == word("PlayerFact", "KnownHand")
        ] == (
            [
                [
                    word("PlayerFact", "KnownHand"),
                    (TOKEN_KINDS["integer"], 1),
                    (TOKEN_KINDS["definition_ref"], hand_definition),
                ]
            ]
            if revealed
            else []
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
        assert scene.prompt_kind == word("PromptKind", "PayMana")
        assert printing(names, scene, about(scene)) == subject
        assert mana_value(scene.nodes[-1].programs[0]) == remaining
        (tap,) = [
            o
            for o in scene.offers
            if o.focus and printing(names, scene, o.focus[0]) == helper
        ]
        assert columns(scene, tap.focus[0])["tapped"] == 0
        (operand,) = tap.operands
        assert operand.role == word("OfferRole", "PayWithTap")
        assert token("variant", "Toward::Waterbend") in operand.program
        assert token("variant", "Color::Generic") in operand.program
        assert mana_value(operand.program) == remaining - 1
        position = policy.prepare(scene)
        logits, value = policy(position)
        assert (
            logits.shape == (env.action_count(),)
            and logits.isfinite().all()
            and value.isfinite()
        )
        env.step(position.actions[tap.action])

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
        for o in scene.offers
        if o.focus and printing(names, scene, o.focus[0]) == creature
    ]
    assert columns(scene, tap.focus[0])["tapped"] == 0
    assert len(tap.operands) == 2
    assert {
        color
        for operand in tap.operands
        for color in ("White", "Generic")
        if token("variant", f"Color::{color}") in operand.program
    } == {"White", "Generic"}
    env.step(policy.prepare(scene).actions[tap.action])

    choose_pip = observe(env)
    assert choose_pip.prompt_kind == word("PromptKind", "ChooseTapPayment")
    assert printing(names, choose_pip, about(choose_pip)) == spell
    assert choose_pip.nodes[-1].programs == scene.nodes[-1].programs
    position = policy.prepare(choose_pip)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite()
    remainders = set()
    for offered, choice in zip(tap.operands, choose_pip.offers, strict=True):
        (focus,) = choice.focus
        assert printing(names, choose_pip, focus) == creature
        assert columns(choose_pip, focus)["tapped"] == 1
        (selected,) = choice.operands
        assert selected.role == offered.role == word("OfferRole", "PayWithTap")
        assert selected.program == offered.program
        assert token("variant", "Toward::Convoke") in selected.program
        branch = env.clone_env()
        branch.step(position.actions[choice.action])
        payment = observe(branch)
        assert payment.prompt_kind == word("PromptKind", "PayMana")
        (remaining,) = payment.nodes[-1].programs
        assert mana_value(remaining) == 3
        assert selected.program[-len(remaining) :] == remaining
        remainders.add(tuple(remaining))
        resolve(branch)
        board = branch.observation_for_player(caster)
        assert not board.stack_objects
        (hawk,) = [
            p for p in board.agent_permanents if p.characteristics.name == creature
        ]
        assert hawk.tapped and hawk.characteristics.power == 3
    assert len(remainders) == 2
