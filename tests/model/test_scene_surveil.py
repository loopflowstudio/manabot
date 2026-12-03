"""Score native surveil offers and play their branches through resolution."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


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
    assert scene.prompt_kind == word("PromptKind", "Surveil")
    assert printing(names, scene, subject) == "Wary Thespian"
    assert [
        (edge.source, columns(scene, edge.target)["is_viewer"])
        for edge in scene.edges
        if edge.role == word("EdgeRole", "CompletesFor")
    ] == [(subject, 1)]
    completion = [
        (TOKEN_KINDS["variant"], managym.catalog_token_value("GameEvent::Surveilled"))
    ]
    assert completion in scene.nodes[subject].programs

    (inspected,) = [
        edge for edge in scene.edges if edge.role == word("EdgeRole", "Inspected")
    ]
    assert (inspected.source, inspected.operand) == (subject, 0)
    definition = raw.agent.known_library[0]
    assert scene.nodes[inspected.target].definition == definition
    other = env.observation_for_player(1 - actor)
    assert not other.opponent.known_library
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in other.opponent_cards)

    policy = ScenePolicy(32, 4).eval()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    send, keep = scene.offers
    library = managym.ZoneEnum.LIBRARY
    for offer, focus, role, destination, label in (
        (
            send,
            [inspected.target],
            "SelectCard",
            "ZoneType::Graveyard",
            f"Put {names[definition]} into your graveyard",
        ),
        (keep, [], "Finish", "LibraryEnd::Top", "Keep on top"),
    ):
        assert offer.focus == focus
        (operand,) = offer.operands
        assert operand.role == word("OfferRole", role)
        assert operand.program == [
            (TOKEN_KINDS["variant"], managym.catalog_token_value(destination))
        ]
        action = prepared.actions[offer.action]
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
        edge.operand: edge.target
        for edge in initial.edges
        if edge.role == word("EdgeRole", "Inspected")
    }
    assert set(by_rank) == {0, 1, 2}
    pick = next(o for o in initial.offers if o.focus == [by_rank[0]])
    definition = initial.nodes[by_rank[0]].definition
    assert definition is not None
    env.step(pick.action)

    partial = observe(env)
    (selected,) = [
        edge for edge in partial.edges if edge.role == word("EdgeRole", "Selected")
    ]
    assert selected.source == about(partial)
    assert partial.nodes[selected.target].definition == definition
    assert (
        columns(partial, selected.target)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
    )
    assert {target for o in partial.offers for target in o.focus} == {
        edge.target
        for edge in partial.edges
        if edge.role == word("EdgeRole", "Inspected") and edge.operand in (1, 2)
    }
    (finish,) = [offer for offer in partial.offers if not offer.focus]
    env.step(finish.action)

    order = observe(env)
    assert order.prompt_kind == word("PromptKind", "OrderLibrary")
    assert len(order.offers) == 2
    first, last = reversed(order.offers)
    expected = [order.nodes[o.focus[0]].definition for o in (first, last)]
    env.step(first.action)
    (remaining,) = observe(env).offers
    env.step(remaining.action)
    after = env.observation_for_player(actor)
    assert [after.agent.known_library[rank] for rank in range(2)] == expected
    assert [
        c.characteristics.name
        for c in after.agent_cards
        if c.zone == managym.ZoneEnum.GRAVEYARD
    ] == [definition_names(env)[definition]]
