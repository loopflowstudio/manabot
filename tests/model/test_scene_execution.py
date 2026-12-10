"""Score a mode chosen by the target's owner during spell resolution."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    offer_edges,
    printing,
    resolve,
    word,
)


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
    assert ask_text(scene)[0] == word("variant", "Effect::ChooseOne")
    spell = scene.nodes[about(scene)]
    assert (
        spell.definition is not None and names[spell.definition] == "Uncharted Voyage"
    )
    assert columns(scene, about(scene))["viewer_controls"] == 0
    instructions = spell.programs[0]
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::Surveil"),
    ) in instructions
    bindings = [
        edge
        for edge in scene.edges
        if edge.source == about(scene) and answer(edge, "target")
    ]
    (target,) = {edge.target for edge in bindings}
    assert len(bindings) == len(offer_edges(scene)) == 2
    for edge, offer in zip(bindings, offer_edges(scene), strict=True):
        assert edge.span is not None
        start, end = edge.span.start, edge.span.end
        assert instructions[start:end] == literal_parts(offer)[0].text
    ogre = scene.nodes[target].definition
    assert ogre is not None and names[ogre] == "Gray Ogre"

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4).eval()
        position = policy.prepare(scene)
        logits, value = policy(position)
    assert logits.shape == (2,) and logits[0] != logits[1] and value.isfinite().all()
    ends = set()
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        assert operand.word is None
        (end,) = [
            end
            for end in ("Top", "Bottom")
            if (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value(f"LibraryEnd::{end}"),
            )
            in operand.text
        ]
        branch = env.clone_env()
        branch.step(position.actions[offer.offered])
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
    assert ask_text(first)[0] == word("variant", "Effect::Discard")
    names = definition_names(env)
    selected = next(
        o
        for o in offer_edges(first)
        if printing(names, first, focused_target(o)) == "Plains"
    )
    env.step(selected.offered)
    second = observe(env)
    assert ask_text(second)[0] == ask_text(first)[0]
    assert ask_terms(first) != ask_terms(second)
    (marked,) = [a.target for a in second.edges if answer(a, "selected")]
    assert printing(names, second, marked) == "Plains"
    assert all(o.target != marked for o in offer_edges(second) if o.source != o.target)
    before = env.decision_observation()
    assert before.agent.zone_counts[managym.ZoneEnum.HAND] == 3
    finish = next(
        o
        for o in offer_edges(second)
        if printing(names, second, focused_target(o)) == "Forest"
    )
    env.step(finish.offered)
    after = env.observation_for_player(before.agent.player_index)
    assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 1
    assert {
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    } == {"Forest", "Plains", "Ozai's Cruelty"}
