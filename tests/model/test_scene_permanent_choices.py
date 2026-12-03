"""Play a resolving sacrifice through its native Scene offers."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, word


@torch.no_grad()
def test_perforating_artist_scores_both_sacrifices_and_decline() -> None:
    artist = "Perforating Artist"
    creatures = {"Gray Ogre", "Dwynen's Elite"}
    env = priority_root((), (artist,), opponent=(*sorted(creatures), "Swamp"))
    defender = 1 - env.decision_observation().agent.player_index
    env.scenario_force_card_in_hand(defender, "Swamp")
    env.scenario_refresh()
    for _ in range(24):
        raw = env.decision_observation()
        if (
            raw.action_space.action_space_type
            == managym.ActionSpaceEnum.LOOK_AND_SELECT
        ):
            break
        action = next(
            i
            for i, label in enumerate(choices(env))
            if label == "Pass priority"
            or label.startswith(
                ("Attack with ", "Do not block with ", "Decline / finish")
            )
        )
        env.step(action)
    else:
        raise AssertionError("raid did not reach the permanent choice")

    assert raw.agent.player_index == defender and raw.agent.life == 17
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "ChooseObject")
    names = definition_names(env)
    resolving = about(scene)
    assert printing(names, scene, resolving) == artist
    (controller,) = [
        edge.target
        for edge in scene.edges
        if edge.source == len(scene.nodes) - 1
        and edge.role == word("EdgeRole", "SelectsFrom")
    ]
    assert columns(scene, controller)["is_viewer"]
    (instruction,) = scene.nodes[-1].programs
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::Sacrifice"),
    ) in instruction
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::LoseLife"),
    ) in scene.nodes[resolving].programs[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 3

    by_object = {p.object_id: p for p in raw.agent_permanents}
    offered: set[str] = set()
    for action, offer, native in zip(
        position.actions, scene.offers, raw.action_space.actions, strict=True
    ):
        assert offer.action == action
        (operand,) = offer.operands
        expected = {*creatures, "Swamp"}
        branch = env.clone_env()
        branch.step(action)
        after = branch.observation_for_player(defender)
        if native.action_type == managym.ActionEnum.SELECT_CARD:
            (object_id,) = native.focus
            permanent = by_object[object_id]
            (focus,) = offer.focus
            assert scene.nodes[focus].kind == word("NodeKind", "Permanent")
            assert scene.nodes[focus].definition == permanent.registry_key
            assert operand.role == word("OfferRole", "SelectCard")
            assert operand.program == instruction
            name = permanent.characteristics.name
            offered.add(name)
            expected.remove(name)
            assert after.agent.life == 17
            assert any(
                card.registry_key == permanent.registry_key
                and card.zone == managym.ZoneEnum.GRAVEYARD
                for card in after.agent_cards
            )
        else:
            assert native.action_type == managym.ActionEnum.DECLINE_CHOICE
            assert operand.role == word("OfferRole", "Decline")
            assert not offer.focus and not operand.program
            assert after.agent.life == 14
        assert {p.characteristics.name for p in after.agent_permanents} == expected
    assert offered == creatures
