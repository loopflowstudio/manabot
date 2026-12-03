"""Activate a token and a granted ability through their live Scene offers."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import printing, resolve, word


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
