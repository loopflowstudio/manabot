"""Choose a card or finish a private search, then check what the spell did."""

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
def test_bushwhack_offers_only_basic_lands_and_shuffles_on_every_branch() -> None:
    env = priority_root(
        ("Bushwhack", "Mountain"),
        ("Forest", "Gray Ogre", "Gray Ogre"),
        opponent=("Gray Ogre",),
    )
    before = env.decision_observation()
    actor = before.agent.player_index
    ogre = next(
        p for p in before.agent_permanents if p.characteristics.name == "Gray Ogre"
    )
    edit = managym.GameStateEdit.move_permanent(ogre.id, "library_bottom")
    env = env.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=[edit]))
    choose(env, "(Bushwhack)")
    choose(env, "mode 1.")
    resolve(env)
    scene = observe(env)
    assert scene.prompt_kind == word("PromptKind", "SearchLibrary")
    assert scene.about is not None
    names = definition_names(env)
    assert printing(names, scene, scene.about) == "Bushwhack"
    assert any(
        edge.role == word("ArrowRole", "Searches")
        and columns(scene, edge.target)["is_viewer"]
        for edge in scene.arrows
    )
    raw = env.decision_observation()
    assert raw.agent.known_library
    hidden = env.observation_for_player(1 - actor)
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in hidden.opponent_cards)
    hand = raw.agent.zone_counts[managym.ZoneEnum.HAND]
    selected: dict[str | None, int] = {}
    for i, offer in enumerate(scene.offers):
        (operand,) = offer.operands
        if operand.role == word("OfferRole", "SelectCard"):
            (target,) = offer.focus
            assert columns(scene, target)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
            name = printing(names, scene, target)
            assert raw.action_space.actions[i].description == f"Select {name}"
        else:
            assert operand.role == word("OfferRole", "Decline") and not offer.focus
            name = None
        selected[name] = i
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("Effect::ShuffleLibrary"),
        ) in operand.program
    assert set(selected) == {"Forest", "Mountain", None}
    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert (
        logits.shape == (env.action_count(),)
        and logits.isfinite().all()
        and value.isfinite()
    )
    for name, index in selected.items():
        branch = env.clone_env()
        branch.step(position.actions[index])
        after = branch.observation_for_player(actor)
        assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand + int(
            name is not None
        )
        assert not after.agent.known_library
        assert not after.stack_objects
        if name is not None:
            definition = scene.rows[scene.offers[index].focus[0]].definition
            assert definition is not None and after.agent.known_hand[definition] == 1


def test_finishing_a_partial_search_applies_the_selected_branch() -> None:
    env = priority_root(("Springbloom Druid",), ("Forest",) * 3)
    choose(env, "(Springbloom Druid)")
    resolve(env)
    resolve(env)
    choose(env, "Sacrifice Forest")
    scene = observe(env)
    first = scene.offers[0]
    take = first.operands[0].program
    assert scene.offers[-1].operands[0].program != take
    env.step(first.action)
    partial = observe(env)
    assert partial.rows[-1].programs != scene.rows[-1].programs
    (selected,) = [
        e.target for e in partial.arrows if e.role == word("ArrowRole", "Selected")
    ]
    assert all(selected not in o.focus for o in partial.offers)
    finish = partial.offers[-1]
    assert finish.operands[0].role == word("OfferRole", "Finish")
    assert finish.operands[0].program == take
    before = env.decision_observation()
    env.step(finish.action)
    after = env.observation_for_player(before.agent.player_index)
    assert len(after.agent_permanents) == len(before.agent_permanents) + 1
    assert sum(p.tapped for p in after.agent_permanents) == 1 + sum(
        p.tapped for p in before.agent_permanents
    )
