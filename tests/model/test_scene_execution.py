"""Score a mode chosen by the target's owner during spell resolution."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_rows import columns, printing, resolve, word


def test_uncharted_voyage_owner_scores_and_places_the_target() -> None:
    env = priority_root(("Uncharted Voyage",), ("Island",) * 4, opponent=("Gray Ogre",))
    caster = env.current_agent_index()
    assert caster is not None
    choose(env, "Uncharted Voyage")
    choose(env, "Gray Ogre")
    resolve(env)
    owner = env.current_agent_index()
    assert owner == 1 - caster
    scene = observe(env)
    names = definition_names(env)
    assert scene.prompt_kind == word("PromptKind", "Modes")
    assert scene.about is not None
    spell = scene.rows[scene.about]
    assert (
        spell.definition is not None and names[spell.definition] == "Uncharted Voyage"
    )
    assert columns(scene, scene.about)["viewer_controls"] == 0
    (instructions,) = spell.programs
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::Surveil"),
    ) in instructions
    bindings = [
        arrow
        for arrow in scene.arrows
        if arrow.source == scene.about and arrow.role == word("ArrowRole", "Target")
    ]
    (target,) = {arrow.target for arrow in bindings}
    assert len(bindings) == len(scene.offers) == 2
    for arrow, offer in zip(bindings, scene.offers, strict=True):
        assert arrow.span is not None
        start, end = arrow.span
        assert instructions[start:end] == offer.operands[0].program
    ogre = scene.rows[target].definition
    assert ogre is not None and names[ogre] == "Gray Ogre"

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4).eval()
        position = policy.prepare(scene)
        logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite().all()
    ends = set()
    for offer in scene.offers:
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", "Bullet")
        (end,) = [
            end
            for end in ("Top", "Bottom")
            if (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value(f"LibraryEnd::{end}"),
            )
            in operand.program
        ]
        branch = env.clone_env()
        branch.step(position.actions[offer.action])
        player = branch.observation_for_player(owner).agent
        rank = 0 if end == "Top" else player.zone_counts[managym.ZoneEnum.LIBRARY] - 1
        assert player.known_library[rank] == ogre
        assert branch.current_agent_index() == caster
        ends.add(end)
    assert ends == {"Top", "Bottom"}


def test_discard_marks_the_first_card_until_the_whole_choice_commits() -> None:
    env = priority_root(
        ("Ozai's Cruelty", "Plains", "Forest", "Island"), ("Swamp",) * 3
    )
    choose(env, "Ozai's Cruelty")
    choose(env, "Target You")
    resolve(env)
    first = observe(env)
    assert first.prompt_kind == word("PromptKind", "Discard")
    names = definition_names(env)
    selected = next(
        o for o in first.offers if printing(names, first, o.focus[0]) == "Plains"
    )
    env.step(selected.action)
    second = observe(env)
    assert second.prompt_kind == first.prompt_kind
    assert first.rows[-1].programs != second.rows[-1].programs
    (marked,) = [
        a.target for a in second.arrows if a.role == word("ArrowRole", "Selected")
    ]
    assert printing(names, second, marked) == "Plains"
    assert all(marked not in o.focus for o in second.offers)
    before = env.decision_observation()
    assert before.agent.zone_counts[managym.ZoneEnum.HAND] == 3
    finish = next(
        o for o in second.offers if printing(names, second, o.focus[0]) == "Forest"
    )
    env.step(finish.action)
    after = env.observation_for_player(before.agent.player_index)
    assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 1
    assert {
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    } == {"Forest", "Plains", "Ozai's Cruelty"}
