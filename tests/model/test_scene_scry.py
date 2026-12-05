"""Score and execute scry placements while keeping drafts private."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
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


def library_end(end: str) -> list[tuple[int, int]]:
    return [(TOKEN_KINDS["variant"], managym.catalog_token_value(f"LibraryEnd::{end}"))]


def inspected(scene: _Scene) -> dict[int, int]:
    subject = about(scene)
    return {
        edge.target: edge.slot
        for edge in scene.edges
        if edge.source == subject and answer(edge, "looked")
    }


def draft(scene: _Scene, end: str) -> list[tuple[int, int]]:
    subject = about(scene)
    ranks = inspected(scene)
    destination = library_end(end)
    ordered = []
    for edge in scene.edges:
        if answer(edge, "order"):
            assert edge.source == subject and edge.span is not None
            if (
                scene.nodes[subject].programs[0][slice(edge.span.start, edge.span.end)]
                == destination
            ):
                ordered.append((edge.slot, ranks[edge.target]))
    return sorted(ordered)


def check_scry_privacy(env: managym.Env, viewer: int) -> None:
    other = env.observation_for_player(1 - viewer)
    assert not other.opponent.known_library
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in other.opponent_cards)
    assert env.decision(1 - viewer) is None


@torch.no_grad()
def test_gather_scores_both_destinations_and_commits_each_library_order() -> None:
    spell = "Gather the White Lotus"
    env = priority_root(
        (spell,),
        ("Plains", "Plains", "Island", "Forest", "Mountain"),
        opponent=("Hill Giant",),
    )
    choose(env, spell)
    resolve(env)
    names = definition_names(env)
    raw = env.decision_observation()
    viewer = raw.agent.player_index
    top_ids = [raw.agent.known_library[rank] for rank in range(2)]
    assert top_ids[0] != top_ids[1]
    assert (
        sum(p.characteristics.name == "Ally Token" for p in raw.agent_permanents) == 2
    )
    check_scry_privacy(env, viewer)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::Scry")
    assert printing(names, scene, about(scene)) == spell
    assert [
        (edge.source, columns(scene, edge.target)["is_viewer"])
        for edge in scene.edges
        if answer(edge, "player")
    ] == [(about(scene), 1)]
    assert [
        (TOKEN_KINDS["variant"], managym.catalog_token_value("GameEvent::Scried"))
    ] in (scene.nodes[about(scene)].programs)
    ranks = inspected(scene)
    assert {rank: scene.nodes[node].definition for node, rank in ranks.items()} == dict(
        enumerate(top_ids)
    )
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (4,) and logits.isfinite().all() and value.isfinite()
    assert prepared.actions == tuple(range(4))
    card_ids = {
        card.registry_key: card.id
        for card in raw.agent_cards
        if card.zone == managym.ZoneEnum.LIBRARY
    }
    actions: dict[tuple[str, int], int] = {}
    for action, offer in zip(prepared.actions, offer_edges(scene), strict=True):
        node = focused_target(offer)
        (operand,) = literal_parts(offer)
        assert operand.word is None
        native = raw.action_space.actions[action]
        match native.action_type:
            case managym.ActionEnum.SCRY_KEEP:
                end = "Top"
            case managym.ActionEnum.SCRY_BOTTOM:
                end = "Bottom"
            case _:
                raise AssertionError(native.description)
        assert operand.text == library_end(end)
        assert native.focus == [card_ids[top_ids[ranks[node]]]]
        actions[end, ranks[node]] = action
    assert actions.keys() == {
        (end, rank) for end in ("Top", "Bottom") for rank in (0, 1)
    }
    for rank in range(2):
        assert logits[actions["Top", rank]] != logits[actions["Bottom", rank]]

    for end, other_end in (("Top", "Bottom"), ("Bottom", "Top")):
        branch = env.clone_env()
        branch.step(actions[end, 1])
        partial = observe(branch)
        assert draft(partial, end) == [(0, 1)]
        assert draft(partial, other_end) == []
        before_commit = branch.observation_for_player(viewer)
        assert [before_commit.agent.known_library[rank] for rank in range(2)] == top_ids
        check_scry_privacy(branch, viewer)
        partial_ranks = inspected(partial)
        assert [
            partial_ranks[focused_target(offer)] for offer in offer_edges(partial)
        ] == [0, 0]
        position = policy.prepare(partial)
        scores, _ = policy(position)
        assert scores.shape == (2,) and scores.isfinite().all()
        (finish,) = [
            action
            for action, offer in zip(
                position.actions, offer_edges(partial), strict=True
            )
            if literal_parts(offer)[0].text == library_end(end)
        ]
        branch.step(finish)

        after = branch.observation_for_player(viewer)
        known = after.agent.known_library
        assert not after.stack_objects
        if end == "Top":
            assert [known[rank] for rank in range(2)] == top_ids[::-1]
        else:
            count = after.agent.zone_counts[managym.ZoneEnum.LIBRARY]
            assert [known[count - 2], known[count - 1]] == top_ids
            assert 0 not in known


def test_bumi_shows_bottom_draft_in_draw_order_to_the_targeted_player() -> None:
    bumi = "Bumi, King of Three Trials"
    env = priority_root(
        ("Azula Always Lies", bumi),
        ("Swamp",) * 2 + ("Forest",) * 6,
        opponent=("Hill Giant",),
    )
    caster = env.decision_observation().agent.player_index
    choose(env, "Azula Always Lies")
    choose(env, "mode 2.")
    choose(env, "(Hill Giant)")
    resolve(env)
    choose(env, bumi)
    resolve(env)
    choose(env, "mode 2.")
    choose(env, "Target Opponent")
    resolve(env)

    viewer = 1 - caster
    assert env.decision_observation().agent.player_index == viewer
    for rank in (0, 1):
        scene = observe(env)
        ranks = inspected(scene)
        (offer,) = [
            offer
            for offer in offer_edges(scene)
            if ranks[focused_target(offer)] == rank
            and literal_parts(offer)[0].text == library_end("Bottom")
        ]
        env.step(offer.offered)
    partial = observe(env)
    assert draft(partial, "Bottom") == [(0, 1), (1, 0)]
    assert {
        inspected(partial)[focused_target(offer)] for offer in offer_edges(partial)
    } == {2}
    check_scry_privacy(env, viewer)
