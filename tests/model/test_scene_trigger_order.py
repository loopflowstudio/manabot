"""Place matching attack triggers in both orders through native decisions."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choices, choose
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
    relation,
    resolve,
    word,
)


def trigger_link(scene: _Scene, occurrence: int, role: str) -> int:
    (target,) = [
        edge.target
        for edge in scene.edges
        if edge.source == occurrence
        and (relation(edge, "Source") if role == "Source" else answer(edge, "context"))
    ]
    return target


@torch.no_grad()
def test_ordering_two_ashroot_animists_binds_both_sources_and_targets() -> None:
    env = priority_root(
        (), ("Ashroot Animist", "Ashroot Animist", "Gray Ogre", "Hill Giant")
    )
    before = env.decision_observation()
    actor = before.agent.player_index
    animists = [
        p.id
        for p in before.agent_permanents
        if p.characteristics.name == "Ashroot Animist"
    ]
    edit = managym.GameStateEdit.set_counters(animists[0], "plus_one_plus_one", 1)
    env = env.snapshot().restore(managym.RestoreOptions.exact(game_state_edits=[edit]))
    for _ in range(4):
        choose(env, "Pass priority")
    for _ in range(4):
        attack, skip = choices(env)
        assert attack.startswith("Attack with ") and skip.startswith(
            "Do not attack with "
        )
        env.step(0 if "Ashroot Animist" in attack else 1)

    native = env.decision_observation().action_space
    assert native.action_space_type == managym.ActionSpaceEnum.ORDER_TRIGGERS
    assert [action.action_type for action in native.actions] == [
        managym.ActionEnum.CHOOSE_TRIGGER
    ] * 2
    order = observe(env)
    assert ask_text(order)[0] == word("variant", "Rule::Triggers")
    assert all(not answer(edge, "subject") for edge in order.edges)
    names = definition_names(env)
    policy = ScenePolicy(32, 4).eval()
    position = policy.prepare(order)
    scores, value = policy(position)
    assert scores.shape == (2,) and scores.isfinite().all() and value.isfinite()
    placed: list[tuple[int, int]] = []
    for slot, offer in enumerate(offer_edges(order)):
        occurrence = focused_target(offer)
        (operand,) = literal_parts(offer)
        assert position.actions[slot] == offer.offered == slot
        assert operand.word is None and not operand.text
        assert printing(names, order, occurrence) == "Ashroot Animist"
        assert columns(order, occurrence)["stack_depth"] == 0
        source = trigger_link(order, occurrence, "Source")
        assert printing(names, order, source) == "Ashroot Animist"
        assert trigger_link(order, occurrence, "TriggeredBy") == source
        placed.append((columns(order, source)["power"], occurrence))
    (power_a, row_a), (power_b, row_b) = placed
    assert {power_a, power_b} == {4, 5}
    body = order.nodes[row_a].programs
    assert body == order.nodes[row_b].programs
    (instructions,) = body
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::TargetClause"),
    ) in instructions

    for slot, (first, second) in enumerate(((power_a, power_b), (power_b, power_a))):
        branch = env.clone_env()
        branch.step(position.actions[slot])
        targeting = observe(branch)
        assert ask_text(targeting)

        choosing = about(targeting)
        source = trigger_link(targeting, choosing, "Source")
        assert columns(targeting, source)["power"] == first
        assert trigger_link(targeting, choosing, "TriggeredBy") == source
        assert targeting.nodes[choosing].programs == body
        assert [ask_text(targeting)] == body
        waiting = [
            i
            for i, row in enumerate(targeting.nodes)
            if row.kind == word("NodeKind", "Effect") and i != choosing
        ]
        (pending,) = waiting
        assert (
            columns(targeting, trigger_link(targeting, pending, "TriggeredBy"))["power"]
            == second
        )

        for card in ("Gray Ogre", "Hill Giant"):
            target = observe(branch)
            pick = next(
                choice.offered
                for choice in offer_edges(target)
                if printing(names, target, focused_target(choice)) == card
            )
            branch.step(pick)
        priority = observe(branch)
        top_row, bottom_row = (
            i
            for i, row in enumerate(priority.nodes)
            if row.kind == word("NodeKind", "Effect")
        )
        for occurrence, power in ((top_row, second), (bottom_row, first)):
            cause = trigger_link(priority, occurrence, "TriggeredBy")
            assert columns(priority, cause)["power"] == power
        stacked = branch.observation_for_player(actor)
        source_powers = {
            p.id: p.characteristics.power for p in stacked.agent_permanents
        }
        targets = {p.characteristics.name: p.id for p in stacked.agent_permanents}
        top, bottom = stacked.stack_objects
        assert (
            top.source_permanent_id is not None
            and bottom.source_permanent_id is not None
        )
        assert source_powers[top.source_permanent_id] == second
        assert source_powers[bottom.source_permanent_id] == first
        assert [t.permanent_id for t in top.targets] == [targets["Hill Giant"]]
        assert [t.permanent_id for t in bottom.targets] == [targets["Gray Ogre"]]
        resolve(branch)
        resolve(branch)
        after = branch.observation_for_player(actor)
        powers = {
            p.characteristics.name: p.characteristics.power
            for p in after.agent_permanents
        }
        assert powers["Gray Ogre"] == 2 + first
        assert powers["Hill Giant"] == 3 + second
