"""Delayed triggers at priority, before and after their event or expiry."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from tests.fixtures.scene_rows import columns, word


def resolve(env: managym.Env) -> None:
    pay(env)
    for _ in range(2):
        choose(env, "Pass priority")


def watchers(scene: _Scene) -> list[int]:
    return [
        i
        for i, row in enumerate(scene.rows)
        if row.kind == word("RowKind", "DelayedTrigger")
    ]


def variant(name: str) -> tuple[int, int]:
    return TOKEN_KINDS["variant"], managym.catalog_token_value(name)


@pytest.fixture(scope="module")
def priority_pair() -> tuple[_Scene, _Scene]:
    jace, garruk = "Jace, Reality Sculptor", "Garruk, Curse Breaker"
    env = priority_root(
        (jace, garruk, "Opt", "Counterspell", "Sublime Epiphany"),
        ("Island",) * 17 + ("Forest",) * 3,
    )
    for walker in (jace, garruk):
        choose(env, f"({walker})")
        resolve(env)
    pair = []
    abilities = (f"{jace} [−3]", f"{garruk} [−4]")
    for kept, who in zip(abilities, ("You", "Opponent"), strict=True):
        branch = env.clone_env()
        # Spend both loyalty costs. Epiphany counters one activation in each
        # branch, leaving the same permanents, counters, mana and graveyard.
        for ability in abilities:
            choose(branch, ability)
            pay(branch)
            if ability != kept:
                choose(branch, "(Sublime Epiphany)")
                choose(branch, "mode 2.")
                choose(branch, "Finish choosing modes")
                choose(branch, "Target ")
            resolve(branch)
        choose(branch, "(Opt)")
        pay(branch)
        assert [label.split()[0] for label in choices(branch)] == ["Cast", "Pass"]
        assert "Counterspell" in choices(branch)[0]
        scene = observe(branch)
        (watcher,) = watchers(scene)
        assert scene.about is not None and scene.rows[scene.about].kind == word(
            "RowKind", "Spell"
        )
        body, predicate, frequency, expiry = scene.rows[watcher].programs
        assert body and variant("DelayedEvent::Whenever") in predicate
        assert variant("TriggerCondition::Attacks") in predicate
        assert variant(f"Actor::{who}") in predicate
        assert frequency == [variant("DelayedFrequency::EachMatch")]
        assert expiry == [variant("DelayedExpiry::UntilYourNextTurn")]
        pair.append(scene)
    return pair[0], pair[1]


def read_priority(
    policy: ScenePolicy, position: SceneInput[Tensor], watcher: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Check both heads' gradients through this occurrence before attention."""
    inputs: list[Tensor] = []
    prompts: list[Tensor] = []

    def capture(module: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        inputs.append(args[0])
        prompts.append(output[0, -1].detach())

    with policy.attention.register_forward_hook(capture):
        logits, value = policy(position)
    counter_minus_pass = logits[0] - logits[1]
    for head in (counter_minus_pass, value):
        (gradient,) = torch.autograd.grad(
            head, inputs[0], retain_graph=head is counter_minus_pass
        )
        assert gradient[0, watcher].norm() > 0
    return prompts[0], counter_minus_pass.detach(), value.detach()


@pytest.mark.parametrize("seed", [609, 611, 612, 613, 614])
def test_delayed_predicate_and_body_reach_counter_or_pass(
    seed: int, priority_pair: tuple[_Scene, _Scene]
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = ScenePolicy(32, 4)
    readings = []
    for scene in priority_pair:
        (watcher,) = watchers(scene)
        prepared = policy.prepare(scene)
        body, predicate, _, _ = (prepared.text_row == watcher).nonzero().flatten()
        # The two branches name different source cards. Remove just that join
        # before attributing any change to the watcher's text.
        cards = prepared.row_cards.clone()
        cards[watcher] = 0
        branch = {"native": read_priority(policy, prepared, watcher)}
        for label, hide in [
            ("intact", []),
            ("body", [predicate]),
            ("predicate", [body]),
            ("blank", [body, predicate]),
        ]:
            text = prepared.row_text.clone()
            for slot in hide:
                text[slot] = prepared.sizes[0]  # shared empty program
            branch[label] = read_priority(
                policy, replace(prepared, row_cards=cards, row_text=text), watcher
            )
        readings.append(branch)
    left, right = readings
    torch.testing.assert_close(left["blank"], right["blank"], atol=1e-7, rtol=0)
    for label in ("native", "intact", "body", "predicate"):
        for a, b in zip(left[label], right[label], strict=True):
            assert (a - b).abs().max() > 1e-7, (seed, label)


def test_death_watcher_fires_or_expires_beside_an_earthbent_land() -> None:
    env = priority_root(
        ("Earthbending Lesson", "Searing Blood", "Lightning Bolt"),
        ("Forest",) + ("Mountain",) * 6,
        opponent=("Hill Giant",),
    )
    for spell, subject in [
        ("Earthbending Lesson", "Forest"),
        ("Searing Blood", "Hill Giant"),
    ]:
        choose(env, f"({spell})")
        choose(env, f"({subject})")
        resolve(env)
    scene = observe(env)
    land, blood = watchers(scene)
    earth_programs, blood_programs = (scene.rows[i].programs for i in (land, blood))
    assert earth_programs[1] == [word("EventWord", "DiesOrIsExiled")]
    assert blood_programs[1] == [variant("DelayedEvent::Dies")]
    assert blood_programs[2:] == [
        [variant("DelayedFrequency::Once")],
        [variant("DelayedExpiry::ThisTurn")],
    ]
    assert earth_programs[-1] == [variant("DelayedExpiry::Never")]
    watched = {
        a.source: a.target
        for a in scene.arrows
        if a.role == word("ArrowRole", "Watches")
    }
    assert columns(scene, watched[land])["power"] == 4
    assert columns(scene, watched[blood])["damage"] == 2
    remembered = [
        a.target for a in scene.arrows if a.role == word("ArrowRole", "Remembers")
    ]
    assert remembered == [watched[blood]]

    fired = env.clone_env()
    choose(fired, "(Lightning Bolt)")
    choose(fired, "(Hill Giant)")
    resolve(fired)
    stacked = observe(fired)
    (survivor,) = watchers(stacked)
    assert stacked.rows[survivor].programs == earth_programs
    assert stacked.about is not None
    assert stacked.rows[stacked.about].kind == word("RowKind", "Ability")
    assert stacked.rows[stacked.about].programs == [blood_programs[0]]
    resolve(fired)
    assert columns(observe(fired), 1)["life"] == 17

    turn = columns(scene, -1)["turn"]
    for _ in range(40):
        expired = observe(env)
        if columns(expired, -1)["turn"] > turn:
            break
        (offer,) = [
            offer
            for offer in expired.offers
            if offer.operands[0].role
            in (word("OfferRole", "Pass"), word("OfferRole", "Decline"))
        ]
        env.step(offer.action)
    else:
        pytest.fail("next turn was not reached")
    (survivor,) = watchers(expired)
    assert expired.rows[survivor].programs == earth_programs
    assert expired.about is None
    assert all(columns(expired, i)["life"] == 20 for i in (0, 1))
