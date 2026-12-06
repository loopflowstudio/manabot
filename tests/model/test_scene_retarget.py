"""Follow exact stack occurrences from target offers through resolution."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
from managym import StackObjectKindEnum
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    enable_messages,
    focused_target,
    literal_parts,
    offer_edges,
    printing,
    relation,
    resolve,
    word,
)


def links(scene: _Scene, source: int, role: str) -> list[int]:
    return [
        edge.target
        for edge in scene.edges
        if edge.source == source
        and (
            relation(edge, "Source")
            if role in ("Source", "CopiedFrom")
            else answer(
                edge,
                {
                    "Target": "target",
                    "Selected": "selected",
                    "InheritedTarget": "inherited",
                    "Resolves": "resolving",
                    "Ability": "ability",
                }[role],
            )
        )
    ]


@torch.no_grad()
def test_bolt_bend_retargets_only_the_offered_invoker_activation() -> None:
    original_targets = ("Gray Ogre", "Hill Giant")
    env = priority_root(
        ("Bolt Bend",), ("Wildheart Invoker", *original_targets) + ("Mountain",) * 17
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    for target in original_targets:
        choose(env, "Activate ability of")
        choose(env, f"({target})")
        pay(env)
    choose(env, "(Bolt Bend)")
    aimed = observe(env)
    initial = env.decision_observation()
    # Bolt Bend is on the stack while its target is chosen (CR 601.2a).
    _bend, top, bottom = initial.stack_objects
    assert top.source_permanent_id == bottom.source_permanent_id
    invoker, ogre, giant = (
        next(p.id for p in initial.agent_permanents if p.characteristics.name == name)
        for name in ("Wildheart Invoker", *original_targets)
    )
    assert [target.permanent_id for target in top.targets] == [giant]
    assert [target.permanent_id for target in bottom.targets] == [ogre]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4).eval()
        enable_messages(policy)
    prepared = policy.prepare(aimed)
    logits, value = policy(prepared)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert not torch.isclose(logits[0], logits[1])
    rows = [focused_target(offer) for offer in offer_edges(aimed)]
    assert prepared.edge_target[prepared.offer_edges].tolist() == rows
    # Bolt Bend is the top of the stack; the abilities lie under it.
    assert set(columns(aimed, row)["stack_depth"] for row in rows) == {2, 3}
    source = links(aimed, rows[0], "Source")
    assert len(source) == 1 and source == links(aimed, rows[1], "Source")
    assert printing(names, aimed, source[0]) == "Wildheart Invoker"
    assert aimed.nodes[rows[0]].programs == aimed.nodes[rows[1]].programs
    assert (
        aimed.nodes[rows[0]].kind
        == aimed.nodes[rows[1]].kind
        == word("NodeKind", "Effect")
    )

    for action, row in zip(prepared.actions, rows, strict=True):
        assert focused_target(offer_edges(aimed)[action]) == row
        below = columns(aimed, row)["stack_depth"] - 2
        expected = (giant, ogre)[below]
        [target_row] = links(aimed, row, "Target")
        assert printing(names, aimed, target_row) == original_targets[1 - below]
        branch = env.clone_env()
        branch.step(action)
        pay(branch)
        [bend, *abilities] = branch.observation_for_player(actor).stack_objects
        assert [entry.stack_object_id for entry in abilities] == [
            top.stack_object_id,
            bottom.stack_object_id,
        ]
        assert bend.targets[0].stack_object_id == abilities[below].stack_object_id
        resolve(branch)

        retarget = observe(branch)
        subject = about(retarget)
        assert ask_text(retarget)
        current_stack = branch.observation_for_player(actor).stack_objects
        addressed = next(
            index
            for index, entry in enumerate(current_stack, start=1)
            if entry.stack_object_id == bend.targets[0].stack_object_id
        )
        assert columns(retarget, subject)["stack_depth"] == addressed
        assert ask_text(retarget) == aimed.nodes[row].programs[0]
        assert links(retarget, subject, "InheritedTarget") == links(
            retarget, subject, "Target"
        )
        [inherited] = links(retarget, subject, "InheritedTarget")
        assert printing(names, retarget, inherited) == original_targets[1 - below]
        [resolving] = links(retarget, retarget.ask.holder, "Resolves")
        assert printing(names, retarget, resolving) == "Bolt Bend"
        assert all(
            offer.target != inherited
            for offer in offer_edges(retarget)
            if offer.target != offer.source
        )
        changed = policy.prepare(retarget)
        scores, estimate = policy(changed)
        assert scores.isfinite().all() and estimate.isfinite()
        [slot] = [
            index
            for index, offer in enumerate(offer_edges(retarget))
            if printing(names, retarget, focused_target(offer)) == "Wildheart Invoker"
        ]
        branch.step(changed.actions[slot])

        stacked = branch.observation_for_player(actor).stack_objects
        assert [entry.stack_object_id for entry in stacked] == [
            top.stack_object_id,
            bottom.stack_object_id,
        ]
        assert [entry.targets[0].permanent_id for entry in stacked] == [
            invoker if target == expected else target for target in (giant, ogre)
        ]
        resolve(branch)
        resolve(branch)
        after = branch.observation_for_player(actor)
        assert not after.stack_objects
        assert {
            p.id: p.characteristics.power
            for p in after.agent_permanents
            if p.id in (invoker, ogre, giant)
        } == {
            invoker: 9,
            ogre: 2 + 5 * (expected != ogre),
            giant: 3 + 5 * (expected != giant),
        }


def test_pending_copy_keeps_its_own_targets_until_committing() -> None:
    env = priority_root(
        ("Teach by Example", "Arc Trail"),
        ("Island", "Island", "Mountain", "Mountain", "Gray Ogre", "Hill Giant"),
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, "(Teach by Example)")
    choose(env, "Choose {U} for {U/R}")
    choose(env, "Choose {R} for {U/R}")
    resolve(env)
    choose(env, "(Arc Trail)")
    choose(env, "(Gray Ogre)")
    choose(env, "(Hill Giant)")
    pay(env)
    resolve(env)  # Teach by Example's triggered instruction makes the copy.

    first = observe(env)
    pending = about(first)
    [original] = links(first, pending, "CopiedFrom")
    [trigger] = links(first, first.ask.holder, "Ability")
    assert columns(first, pending)["is_copy"] == 1
    assert columns(first, pending)["stack_depth"] == 0
    assert columns(first, trigger)["stack_depth"] == 1
    assert printing(names, first, trigger) == "Teach by Example"
    assert columns(first, original)["stack_depth"] == 2
    assert first.nodes[pending].programs == first.nodes[original].programs
    assert all(edge.slot == 0 for edge in offer_edges(first))
    [old_first] = links(first, pending, "InheritedTarget")
    assert printing(names, first, old_first) == "Gray Ogre"
    choose(env, "Target Opponent")

    second = observe(env)
    pending = about(second)
    [old_second] = links(second, pending, "InheritedTarget")
    assert printing(names, second, old_second) == "Hill Giant"
    assert all(edge.slot == 1 for edge in offer_edges(second))
    [selected] = links(second, pending, "Selected")
    assert columns(second, selected)["is_viewer"] == 0
    assert {
        (edge.label, edge.slot): edge.target
        for edge in second.edges
        if edge.source == pending
        and (answer(edge, "selected") or answer(edge, "inherited"))
    } == {
        (word("field", "selected"), 0): selected,
        (word("field", "inherited"), 1): old_second,
    }
    [keep] = [
        offer
        for offer in offer_edges(second)
        if literal_parts(offer)[0].word == word("field", "inherited")
    ]
    assert focused_target(keep) == old_second
    observation = env.observation_for_player(actor)
    trigger_entry, original_entry = observation.stack_objects
    assert trigger_entry.kind == StackObjectKindEnum.TRIGGERED_ABILITY
    assert original_entry.kind == StackObjectKindEnum.SPELL
    env.step(keep.offered)
    copy_entry, still_original = env.observation_for_player(actor).stack_objects
    assert (
        copy_entry.is_copy
        and still_original.stack_object_id == original_entry.stack_object_id
    )
    assert [t.permanent_id for t in still_original.targets] == [
        t.permanent_id for t in original_entry.targets
    ]
    assert copy_entry.targets[0].player_id == observation.opponent.id
    assert copy_entry.targets[1].permanent_id == original_entry.targets[1].permanent_id
    resolve(env)
    resolve(env)
    after = env.observation_for_player(actor)
    assert after.opponent.life == 18
    damage = {p.characteristics.name: p.damage for p in after.agent_permanents}
    assert "Gray Ogre" not in damage
    assert damage["Hill Giant"] == 2


def test_pending_copy_reads_the_face_after_the_original_leaves() -> None:
    env = priority_root(
        ("Teach by Example", "Lightning Bolt", "Counterspell"),
        ("Mountain", "Island", "Mountain", "Wind Drake"),
        opponent=("Island", "Island"),
    )
    actor = env.decision_observation().agent.player_index
    env.scenario_clear_hand(1 - actor)
    env.scenario_force_card_in_hand(1 - actor, "Counterspell")
    env.scenario_refresh()
    choose(env, "(Teach by Example)")
    choose(env, "Choose {U} for {U/R}")
    resolve(env)
    choose(env, "(Lightning Bolt)")
    choose(env, "Target Opponent")
    pay(env)
    choose(env, "Pass priority")
    choose(env, "(Counterspell)")
    choose(env, "(Lightning Bolt)")
    resolve(env)
    resolve(env)
    [trigger] = env.observation_for_player(actor).stack_objects
    assert trigger.kind == StackObjectKindEnum.TRIGGERED_ABILITY

    pending = observe(env, card_frames=True)
    copy = about(pending)
    [ability] = links(pending, pending.ask.holder, "Ability")
    names = definition_names(env)
    assert printing(names, pending, copy) == "Lightning Bolt"
    assert printing(names, pending, ability) == "Teach by Example"
    assert columns(pending, ability)["stack_depth"] == 1
    frame = columns(pending, copy)
    assert frame["is_copy"] == frame["is_instant"] == frame["mana_value"] == 1
    assert not links(pending, copy, "CopiedFrom")
    assert ask_text(pending) == pending.nodes[copy].programs[0]
    choose(env, "(Wind Drake)")
    [entry] = env.observation_for_player(actor).stack_objects
    assert entry.is_copy
    resolve(env)
    after = env.observation_for_player(actor)
    assert all(p.characteristics.name != "Wind Drake" for p in after.agent_permanents)
