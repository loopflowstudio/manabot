"""Play a private hand selection through both resolution branches."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import columns, printing, resolve, word


@torch.no_grad()
def test_yuyan_archers_selects_a_card_to_discard_or_declines() -> None:
    archers = "Yuyan Archers"
    hand = ("Gray Ogre", "Hill Giant")
    env = priority_root((archers, *hand), ("Mountain", "Mountain"))
    choose(env, f"({archers})")
    resolve(env)
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    raw = env.decision_observation()
    seat = raw.agent.player_index
    assert scene.prompt_kind == word("PromptKind", "SelectCards")
    assert scene.about is not None and printing(names, scene, scene.about) == archers
    (prompt,) = scene.rows[-1].programs
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Hand"),
    ) in prompt
    (owner,) = [
        edge for edge in scene.arrows if edge.role == word("ArrowRole", "SelectsFrom")
    ]
    assert (
        owner.source == len(scene.rows) - 1
        and columns(scene, owner.target)["is_viewer"]
    )
    assert not env.observation_for_player(1 - seat).opponent.known_hand

    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()

    targets = []
    for offer in scene.offers:
        (operand,) = offer.operands
        if offer.focus:
            target = printing(names, scene, offer.focus[0])
            assert operand.role == word("OfferRole", "SelectCard")
            for token in ("ZoneType::Graveyard", "Effect::DrawCards"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(token),
                ) in operand.program
        else:
            target = None
            assert operand.role == word("OfferRole", "Decline")
            assert (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value("Effect::DrawCards"),
            ) not in operand.program
        targets.append(target)

        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        own = branch.observation_for_player(seat)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == len(hand)
        assert own.agent.zone_counts[managym.ZoneEnum.LIBRARY] == (
            raw.agent.zone_counts[managym.ZoneEnum.LIBRARY] - int(target is not None)
        )
        assert [
            c.characteristics.name
            for c in own.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ([target] if target is not None else [])
    assert set(targets) == {*hand, None}
