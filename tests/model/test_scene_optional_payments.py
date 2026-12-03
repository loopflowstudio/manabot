"""Play both branches of cast and resolution payments through their native outcomes."""

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import columns, printing, resolve, word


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
        for arrow in scene.arrows
        if arrow.source == scene.about and arrow.role == word("ArrowRole", "Source")
    ]
    assert scene.rows[source].kind == word("RowKind", "Permanent")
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
    assert scene.about is not None
    assert printing(definition_names(env), scene, scene.about) == "Burst Lightning"
    assert token("variant", "AdditionalCost::Kicker") in scene.rows[-1].programs[0]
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
        assert (
            target.about is not None
            and columns(target, target.about)["kicked"] == kicked
        )
        choose(branch, "Target Opponent")
        stacked = observe(branch)
        assert (
            stacked.about is not None
            and columns(stacked, stacked.about)["kicked"] == kicked
        )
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
                for a in stacked.arrows
                if a.source == stacked.about and a.role == word("ArrowRole", "Target")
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
    resolve(env)
    scene = observe(env)
    (price,) = scene.rows[-1].programs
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
        for arrow in scene.arrows
        if arrow.source == scene.about and arrow.role == word("ArrowRole", "Selected")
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
        for arrow in scene.arrows
        if arrow.source == scene.about
        and arrow.role == word("ArrowRole", "TappedForPower")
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
        (price,) = scene.rows[-1].programs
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
