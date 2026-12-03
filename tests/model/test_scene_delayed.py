"""Delayed triggers at priority, before and after their event or expiry."""

from dataclasses import replace

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose, pay
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from tests.fixtures.scene_nodes import (
    about,
    answer,
    columns,
    literal_parts,
    object_in,
    offer_edges,
    read_priority,
    resolve,
    word,
)


def watchers(scene: _Scene) -> list[int]:
    return [
        i
        for i, node in enumerate(scene.nodes)
        if node.kind == word("NodeKind", "Effect") and len(node.programs) == 4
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
        assert object_in(scene.nodes[about(scene)], "spell")
        body, predicate, frequency, expiry = scene.nodes[watcher].programs
        assert body and variant("DelayedEvent::Whenever") in predicate
        assert variant("TriggerCondition::Attacks") in predicate
        assert variant(f"Actor::{who}") in predicate
        assert frequency == [variant("DelayedFrequency::EachMatch")]
        assert expiry == [variant("DelayedExpiry::UntilYourNextTurn")]
        pair.append(scene)
    return pair[0], pair[1]


@pytest.mark.parametrize("seed", [609, 611, 612, 613, 614])
def test_delayed_predicate_and_body_reach_counter_or_pass(
    seed: int, priority_pair: tuple[_Scene, _Scene]
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = ScenePolicy(32, 4).eval()
    readings = []
    for scene in priority_pair:
        (watcher,) = watchers(scene)
        prepared = policy.prepare(scene)
        body, predicate, _, _ = (prepared.text_node == watcher).nonzero().flatten()
        # The two branches name different source cards. Remove just that join
        # before attributing any change to the watcher's text.
        printed = prepared.printed_text.clone()
        printed[watcher] = 0
        branch = {"native": read_priority(policy, prepared, watcher)}
        for label, hide in [
            ("intact", []),
            ("body", [predicate]),
            ("predicate", [body]),
            ("blank", [body, predicate]),
        ]:
            text = prepared.node_text.clone()
            for slot in hide:
                text[slot] = 0  # shared empty program
            branch[label] = read_priority(
                policy, replace(prepared, printed_text=printed, node_text=text), watcher
            )
        readings.append(branch)
    left, right = readings
    # The actor's output gain is 0.01, so its logits need a tighter
    # tolerance than unit-gain node states and values.
    tolerances = (1e-7, 1e-9, 1e-7)
    for a, b, atol in zip(left["blank"], right["blank"], tolerances, strict=True):
        torch.testing.assert_close(a, b, atol=atol, rtol=0)
    for label in ("native", "intact", "body", "predicate"):
        for a, b, atol in zip(left[label], right[label], tolerances, strict=True):
            assert (a - b).abs().max() > atol, (seed, label)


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
    earth_programs, blood_programs = (scene.nodes[i].programs for i in (land, blood))
    assert earth_programs[1] == [word("EventWord", "DiesOrIsExiled")]
    assert blood_programs[1] == [variant("DelayedEvent::Dies")]
    assert blood_programs[2:] == [
        [variant("DelayedFrequency::Once")],
        [variant("DelayedExpiry::ThisTurn")],
    ]
    assert earth_programs[-1] == [variant("DelayedExpiry::Never")]
    watched = {a.source: a.target for a in scene.edges if answer(a, "watched")}
    assert columns(scene, watched[land])["power"] == 4
    assert columns(scene, watched[blood])["damage"] == 2
    remembered = [a.target for a in scene.edges if answer(a, "remembered")]
    assert remembered == [watched[blood]]

    fired = env.clone_env()
    choose(fired, "(Lightning Bolt)")
    choose(fired, "(Hill Giant)")
    resolve(fired)
    stacked = observe(fired)
    (survivor,) = watchers(stacked)
    assert stacked.nodes[survivor].programs == earth_programs
    assert stacked.nodes[about(stacked)].kind == word("NodeKind", "Effect")
    assert stacked.nodes[about(stacked)].programs == [blood_programs[0]]
    resolve(fired)
    assert columns(observe(fired), 1)["life"] == 17

    turn = columns(scene, scene.turn)["turn"]
    for _ in range(40):
        expired = observe(env)
        if columns(expired, -1)["turn"] > turn:
            break
        (offer,) = [
            offer
            for offer in offer_edges(expired)
            if literal_parts(offer)[0].word
            in (
                word("variant", "Action::PassPriority"),
                word("variant", "Action::Decline"),
            )
        ]
        env.step(offer.offered)
    else:
        pytest.fail("next turn was not reached")
    (survivor,) = watchers(expired)
    assert expired.nodes[survivor].programs == earth_programs
    assert not any(answer(e, "subject") for e in expired.edges)
    assert all(columns(expired, i)["life"] == 20 for i in (0, 1))
