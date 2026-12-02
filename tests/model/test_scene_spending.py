from dataclasses import replace

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import observe
from manabot.semantic.text_observation import capture_text_decision, submit_response
from manabot.verify.text_observation import priority_root
import managym


def test_scene_scores_live_spends_and_preserves_the_native_choice() -> None:
    env = priority_root(("Sol Ring",), ("Mountain", "Forest"), mana_floats="all")
    payer = env.current_agent_index()
    assert payer is not None
    raw = env.observation_for_player(payer)
    with pytest.raises(managym.AgentError, match="pooled mana spending"):
        observe(env)

    def step(kind: managym.ActionEnum) -> managym.Observation:
        index = next(
            i for i, a in enumerate(raw.action_space.actions) if a.action_type == kind
        )
        return env.step(index)[0]

    for _ in range(2):
        raw = step(managym.ActionEnum.TAP_FOR_COST)
    raw = step(managym.ActionEnum.PRIORITY_CAST_SPELL)
    scene = observe(env)
    assert scene.players[:, 1].tolist() == [1, 0]
    assert all(
        value != managym.catalog_token_value("purpose")
        for program in (scene.cost, *(offer.remaining for offer in scene.offers))
        for _, value in program
    )
    red, green = scene.offers
    assert red.unit != green.unit and red.remaining == green.remaining

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4)
    original = model.prepare(scene)
    logits, value = model(original)
    assert logits.shape == (2,) and logits[0].item() != logits[1].item()
    reversed_input = model.prepare(replace(scene, offers=(green, red)))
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


def test_scene_preserves_a_restriction_on_two_green_spends() -> None:
    env = priority_root(
        ("Seismic Sense",), ("White Lotus Hideout", "Forest"), mana_floats="all"
    )
    for label in (
        "any color (Lesson or Shrine spells only)",
        "Add {G}",
        "(Forest)",
        "(Seismic Sense)",
    ):
        decision = capture_text_decision(env)
        (choice,) = [offer for offer in decision.actions if label in offer.description]
        submit_response(env, decision, choice.reference)

    scene = observe(env)
    ordinary, restricted = scene.offers
    assert ordinary.unit != restricted.unit
    assert ordinary.remaining == restricted.remaining
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        model = ScenePolicy(32, 4)
    logits, _ = model(model.prepare(scene))
    assert logits[0].item() != logits[1].item()
    # Spending the restricted unit leaves the ordinary green available.
    seat = env.current_agent_index()
    assert seat is not None
    for offer, green_left in [(ordinary, 0), (restricted, 1)]:
        branch = env.clone_env()
        branch.step(offer.action)
        assert branch.observation_for_player(seat).agent.mana[4] == green_left
