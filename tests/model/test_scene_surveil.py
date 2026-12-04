"""Score native surveil offers and play their branches through resolution."""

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
    ask_text,
    columns,
    focused_target,
    literal_parts,
    offer_edges,
    printing,
    resolve,
    word,
)


@torch.no_grad()
def test_wary_thespian_scores_and_executes_both_surveil_offers() -> None:
    env = priority_root(("Wary Thespian",), ("Forest", "Forest"))
    choose(env, "Wary Thespian")
    resolve(env)
    resolve(env)

    scene = observe(env)
    raw = env.decision_observation()
    actor = raw.agent.player_index
    names = definition_names(env)
    subject = about(scene)
    assert ask_text(scene)[0] == word("variant", "Effect::Surveil")
    assert printing(names, scene, subject) == "Wary Thespian"
    assert [
        (edge.source, columns(scene, edge.target)["is_viewer"])
        for edge in scene.edges
        if answer(edge, "player")
    ] == [(subject, 1)]
    completion = [
        (TOKEN_KINDS["variant"], managym.catalog_token_value("GameEvent::Surveilled"))
    ]
    assert completion in scene.nodes[subject].programs

    (inspected,) = [edge for edge in scene.edges if answer(edge, "looked")]
    assert (inspected.source, inspected.slot) == (subject, 0)
    definition = raw.agent.known_library[0]
    assert scene.nodes[inspected.target].definition == definition
    other = env.observation_for_player(1 - actor)
    assert not other.opponent.known_library
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in other.opponent_cards)

    policy = ScenePolicy(32, 4).eval()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    send, keep = offer_edges(scene)
    library = managym.ZoneEnum.LIBRARY
    for offer, expected_target, role, destination, label in (
        (
            send,
            inspected.target,
            "SelectCard",
            "ZoneType::Graveyard",
            f"Put {names[definition]} into your graveyard",
        ),
        (keep, keep.source, "Finish", "LibraryEnd::Top", "Keep on top"),
    ):
        assert offer.target == expected_target
        (operand,) = literal_parts(offer)
        assert operand.word == (
            None if role == "SelectCard" else word("variant", "Action::Decline")
        )
        assert operand.text == [
            (TOKEN_KINDS["variant"], managym.catalog_token_value(destination))
        ]
        action = prepared.actions[offer.offered]
        assert raw.action_space.actions[action].description == label

        branch = env.clone_env()
        branch.step(action)
        after = branch.observation_for_player(actor)
        moved = offer is send
        assert after.agent.zone_counts[library] == raw.agent.zone_counts[library] - int(
            moved
        )
        assert after.agent.known_library.get(0) == (None if moved else definition)
        assert [
            c.characteristics.name
            for c in after.agent_cards
            if c.zone == managym.ZoneEnum.GRAVEYARD
        ] == ([names[definition]] if moved else [])


def test_surveil_marks_a_pick_until_finishing_then_orders_the_kept_cards() -> None:
    env = priority_root(
        ("Cephalid Inkmage",), ("Island",) * 3, opponent=("Gray Ogre", "Hill Giant")
    )
    choose(env, "Cephalid Inkmage")
    resolve(env)
    resolve(env)
    initial = observe(env)
    actor = env.decision_observation().agent.player_index
    by_rank = {
        edge.slot: edge.target for edge in initial.edges if answer(edge, "looked")
    }
    assert set(by_rank) == {0, 1, 2}
    pick = next(o for o in offer_edges(initial) if o.target == by_rank[0])
    definition = initial.nodes[by_rank[0]].definition
    assert definition is not None
    env.step(pick.offered)

    partial = observe(env)
    (selected,) = [edge for edge in partial.edges if answer(edge, "selected")]
    assert selected.source == about(partial)
    assert partial.nodes[selected.target].definition == definition
    assert (
        columns(partial, selected.target)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
    )
    assert {o.target for o in offer_edges(partial) if o.target != o.source} == {
        edge.target
        for edge in partial.edges
        if answer(edge, "looked") and edge.slot in (1, 2)
    }
    (finish,) = [
        offer for offer in offer_edges(partial) if offer.target == offer.source
    ]
    env.step(finish.offered)

    order = observe(env)
    assert ask_text(order)[0] == word("field", "order")
    assert len(offer_edges(order)) == 2
    first, last = reversed(offer_edges(order))
    expected = [order.nodes[focused_target(o)].definition for o in (first, last)]
    env.step(first.offered)
    (remaining,) = offer_edges(observe(env))
    env.step(remaining.offered)
    after = env.observation_for_player(actor)
    assert [after.agent.known_library[rank] for rank in range(2)] == expected
    assert [
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    ] == [definition_names(env)[definition]]
