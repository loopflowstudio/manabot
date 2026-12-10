"""Choose a card or finish a private search, then check what the spell did."""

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
    assert ask_text(scene)[0] == word("variant", "ZoneType::Library")

    names = definition_names(env)
    assert printing(names, scene, about(scene)) == "Bushwhack"
    assert any(
        answer(edge, "owner") and columns(scene, edge.target)["is_viewer"]
        for edge in scene.edges
    )
    raw = env.decision_observation()
    assert raw.agent.known_library
    hidden = env.observation_for_player(1 - actor)
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in hidden.opponent_cards)
    hand = raw.agent.zone_counts[managym.ZoneEnum.HAND]
    selected: dict[str | None, int] = {}
    for i, offer in enumerate(offer_edges(scene)):
        (operand,) = literal_parts(offer)
        if operand.word is None:
            target = focused_target(offer)
            assert columns(scene, target)["zone"] == int(managym.ZoneEnum.LIBRARY) + 1
            name = printing(names, scene, target)
            assert raw.action_space.actions[i].description == f"Select {name}"
        else:
            assert (
                operand.word == word("variant", "Action::Decline")
                and offer.target == offer.source
            )
            name = None
        selected[name] = i
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("Effect::ShuffleLibrary"),
        ) in operand.text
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
            definition = scene.nodes[
                focused_target(offer_edges(scene)[index])
            ].definition
            assert definition is not None and after.agent.known_hand[definition] == 1


def test_finishing_a_partial_search_applies_the_selected_branch() -> None:
    env = priority_root(("Springbloom Druid",), ("Forest",) * 3)
    choose(env, "(Springbloom Druid)")
    resolve(env)
    resolve(env)
    choose(env, "Sacrifice Forest")
    scene = observe(env)
    first = offer_edges(scene)[0]
    take = literal_parts(first)[0].text
    assert literal_parts(offer_edges(scene)[-1])[0].text != take
    env.step(first.offered)
    partial = observe(env)
    assert ask_terms(partial) != ask_terms(scene)
    (selected,) = [e.target for e in partial.edges if answer(e, "selected")]
    assert all(
        o.target != selected for o in offer_edges(partial) if o.source != o.target
    )
    finish = offer_edges(partial)[-1]
    assert literal_parts(finish)[0].word == word("variant", "Action::Decline")
    assert literal_parts(finish)[0].text == take
    before = env.decision_observation()
    env.step(finish.offered)
    after = env.observation_for_player(before.agent.player_index)
    assert len(after.agent_permanents) == len(before.agent_permanents) + 1
    assert sum(p.tapped for p in after.agent_permanents) == 1 + sum(
        p.tapped for p in before.agent_permanents
    )


def zone_printings(
    names: dict[int, str], scene: _Scene, zone: managym.ZoneEnum
) -> list[str]:
    return [
        printing(names, scene, node)
        for node in range(len(scene.nodes))
        if columns(scene, node).get("zone") == int(zone) + 1
    ]


@torch.no_grad()
def test_elemental_teachings_search_and_revealed_split() -> None:
    # The native TLA fixture has all five basics in the library, with copies
    # of each. Plains stays hidden when the opponent makes the split.
    lands = ("Forest", "Island", "Swamp", "Mountain", "Plains")
    env = priority_root(("Elemental Teachings",), lands)
    before = env.decision_observation()
    actor = before.agent.player_index
    starting_permanents = {p.id for p in before.agent_permanents}
    names = definition_names(env)
    choose(env, "(Elemental Teachings)")
    resolve(env)
    policy = ScenePolicy(32, 4).eval()
    selected: set[str] = set()
    for land in lands[:4]:
        scene = observe(env)
        assert ask_text(scene)[0] == word("field", "distinct_names")
        assert printing(names, scene, about(scene)) == "Elemental Teachings"
        (searcher,) = [edge.target for edge in scene.edges if answer(edge, "owner")]
        assert columns(scene, searcher)["is_viewer"] == 1
        prompt = ask_terms(scene)
        assert [value for kind, value in prompt if kind == TOKEN_KINDS["integer"]] == [
            0,
            4 - len(selected),
        ]
        assert {
            printing(names, scene, edge.target)
            for edge in scene.edges
            if answer(edge, "selected")
        } == selected
        picks = {
            printing(names, scene, focused_target(offer)): offer.offered
            for offer in offer_edges(scene)
            if offer.target != offer.source
        }
        assert picks.keys() == set(lands) - selected
        (finish,) = [
            offer for offer in offer_edges(scene) if offer.target == offer.source
        ]
        assert literal_parts(finish)[0].word == word("variant", "Action::Decline")
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert logits.shape == (env.action_count(),)
        assert logits.isfinite().all() and value.isfinite()
        env.step(prepared.actions[picks[land]])
        selected.add(land)
        if len(selected) == 1:
            branch = env.clone_env()
            partial = observe(branch)
            (finish,) = [
                offer for offer in offer_edges(partial) if offer.target == offer.source
            ]
            branch.step(finish.offered)
            assert land in zone_printings(
                names, observe(branch), managym.ZoneEnum.GRAVEYARD
            )

    assert env.current_agent_index() == 1 - actor
    for count, land in zip((2, 1), lands[:2], strict=True):
        scene = observe(env)
        assert ask_text(scene)[0] == word("field", "revealed")
        assert printing(names, scene, about(scene)) == "Elemental Teachings"
        (library_owner,) = [
            edge.target
            for edge in scene.edges
            if answer(edge, "from")
            and columns(scene, edge.target).get("is_viewer") is not None
        ]
        assert columns(scene, library_owner)["is_viewer"] == 0
        assert ask_terms(scene) == [(TOKEN_KINDS["integer"], count)]
        assert sorted(zone_printings(names, scene, managym.ZoneEnum.LIBRARY)) == sorted(
            lands[:4]
        )
        expected_draft = {lands[0]} if count == 1 else set()
        assert {
            printing(names, scene, edge.target)
            for edge in scene.edges
            if answer(edge, "selected")
        } == expected_draft
        assert not expected_draft.intersection(
            zone_printings(names, scene, managym.ZoneEnum.GRAVEYARD)
        )
        picks = {}
        for offer in offer_edges(scene):
            target = focused_target(offer)
            (operand,) = literal_parts(offer)
            assert operand.word is None
            for destination in ("Graveyard", "Battlefield"):
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value(f"ZoneType::{destination}"),
                ) in operand.text
            picks[printing(names, scene, target)] = offer.offered
        assert picks.keys() == selected
        assert len(offer_edges(scene)) == len(selected)
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert logits.shape == (len(selected),)
        assert logits.isfinite().all() and value.isfinite()
        env.step(prepared.actions[picks[land]])
        selected.remove(land)

    after = env.observation_for_player(actor)
    entered = [p for p in after.agent_permanents if p.id not in starting_permanents]
    assert len(entered) == len(selected)
    assert {p.characteristics.name for p in entered} == selected
    assert all(p.tapped for p in entered)
    assert {
        card.characteristics.name
        for card in after.agent_cards
        if card.zone == managym.ZoneEnum.GRAVEYARD
    } >= set(lands[:2])
    assert not after.agent.known_library


def test_three_dreams_finishes_with_the_selected_aura() -> None:
    env = priority_root(
        ("Three Dreams", "Honest Work"),
        ("Plains",) * 5 + ("Imprisoned in the Moon",),
    )
    actor = env.decision_observation().agent.player_index
    names = definition_names(env)
    choose(env, "(Three Dreams)")
    resolve(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "distinct_names")
    picks = {
        printing(names, scene, focused_target(offer)): offer.offered
        for offer in offer_edges(scene)
        if offer.target != offer.source
    }
    assert picks.keys() == {"Honest Work", "Imprisoned in the Moon"}
    env.step(picks["Imprisoned in the Moon"])
    scene = observe(env)
    (finish,) = [offer for offer in offer_edges(scene) if offer.target == offer.source]
    assert literal_parts(finish)[0].word == word("variant", "Action::Decline")
    env.step(finish.offered)
    other = env.observation_for_player(1 - actor)
    assert {
        names[definition]: count
        for definition, count in other.opponent.known_hand.items()
    } == {"Imprisoned in the Moon": 1}
    assert not other.opponent.known_library


@torch.no_grad()
def test_squad_rallier_projects_private_inspection_and_public_pick() -> None:
    env = priority_root(
        (),
        ("Plains",) * 3 + ("Squad Rallier", "Gray Ogre", "Hill Giant"),
    )
    choose(env, "Squad Rallier")
    resolve(env)
    scene = observe(env)
    names = definition_names(env)
    raw = env.decision_observation()
    actor = raw.agent.player_index
    assert ask_text(scene)[0] == word("variant", "Effect::SelectCards")

    assert printing(names, scene, about(scene)) == "Squad Rallier"
    inspected = sorted(
        (edge.slot, printing(names, scene, edge.target))
        for edge in scene.edges
        if answer(edge, "looked") and edge.source == about(scene)
    )
    assert len(inspected) == 4
    assert inspected == sorted(
        (rank, names[definition])
        for rank, definition in raw.agent.known_library.items()
    )
    other = env.observation_for_player(1 - actor)
    assert not other.opponent.known_library
    assert all(card.zone != managym.ZoneEnum.LIBRARY for card in other.opponent_cards)

    picks = []
    for offer in offer_edges(scene):
        (operand,) = literal_parts(offer)
        if operand.word is None:
            target = focused_target(offer)
            assert printing(names, scene, target) == "Gray Ogre"
            assert (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value("ZoneType::Hand"),
            ) in operand.text
            picks.append(offer)
        else:
            assert (
                operand.word == word("variant", "Action::Decline")
                and offer.target == offer.source
            )
            assert word("variant", "LibraryEnd::BottomRandom") in operand.text
    assert 0 < len(picks) < len(inspected)
    (decline,) = [offer for offer in offer_edges(scene) if offer.target == offer.source]

    policy = ScenePolicy(32, 4).eval()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (env.action_count(),)
    assert logits.isfinite().all() and value.isfinite()
    definition = scene.nodes[focused_target(picks[0])].definition
    assert definition is not None
    for offer in (picks[0], decline):
        branch = env.clone_env()
        branch.step(prepared.actions[offer.offered])
        own = branch.observation_for_player(actor)
        other = branch.observation_for_player(1 - actor)
        taken = int(offer.target != offer.source)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == taken
        assert other.opponent.known_hand.get(definition, 0) == taken
        assert not own.agent.known_library and not other.opponent.known_library


def test_loot_projects_resolved_mana_value_and_battlefield_destination() -> None:
    env = priority_root(
        (),
        ("Forest",) * 6
        + (
            "Loot, Exuberant Explorer",
            "Gray Ogre",
            "Hill Giant",
            "Ghalta, Primal Hunger",
        ),
    )
    choose(env, "Loot, Exuberant Explorer")
    resolve(env)
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "Effect::SelectCards")
    prompt = ask_terms(scene)
    limit = prompt.index(
        (TOKEN_KINDS["field"], managym.catalog_token_value("max_mana_value"))
    )
    assert prompt[limit + 1] == (TOKEN_KINDS["integer"], 6)
    names = definition_names(env)
    pick = next(
        offer
        for offer in offer_edges(scene)
        if offer.target != offer.source
        and printing(names, scene, focused_target(offer)) == "Gray Ogre"
    )
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Battlefield"),
    ) in literal_parts(pick)[0].text
    actor = env.decision_observation().agent.player_index
    env.step(pick.offered)
    after = env.observation_for_player(actor)
    assert any(p.characteristics.name == "Gray Ogre" for p in after.agent_permanents)
    assert after.agent.zone_counts[managym.ZoneEnum.HAND] == 0


def test_accumulate_wisdom_projects_and_commits_both_bottom_orders() -> None:
    env = priority_root(
        ("Accumulate Wisdom",), ("Island",) * 2, opponent=("Hill Giant", "Gray Ogre")
    )
    choose(env, "(Accumulate Wisdom)")
    resolve(env)
    look = observe(env)
    names = definition_names(env)
    assert ask_text(look)[0] == word("variant", "Effect::SelectCards")
    assert len(offer_edges(look)) == 3
    assert all(literal_parts(offer)[0].word is None for offer in offer_edges(look))
    pick = next(
        offer
        for offer in offer_edges(look)
        if printing(names, look, focused_target(offer)) == "Accumulate Wisdom"
    )
    actor = env.decision_observation().agent.player_index
    env.step(pick.offered)
    order = observe(env)
    assert ask_text(order)[0] == word("field", "order")

    assert printing(names, order, about(order)) == "Accumulate Wisdom"
    assert ask_terms(order) == [
        (TOKEN_KINDS["variant"], managym.catalog_token_value("LibraryEnd::Bottom"))
    ]
    assert {
        printing(names, order, focused_target(offer)) for offer in offer_edges(order)
    } == {
        "Accumulate Wisdom",
        "Island",
    }
    for offer in offer_edges(order):
        assert literal_parts(offer)[0].word is None
        branch = env.clone_env()
        branch.step(offer.offered)
        partial = observe(branch)
        (edge,) = [edge for edge in partial.edges if answer(edge, "order")]
        assert edge.source == about(partial) and edge.slot == 0
        first = printing(names, partial, edge.target)
        assert first == printing(names, order, focused_target(offer))
        (last,) = offer_edges(partial)
        assert edge.target != focused_target(last)
        second = printing(names, partial, focused_target(last))
        branch.step(last.offered)
        own = branch.observation_for_player(actor)
        other = branch.observation_for_player(1 - actor)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == 1
        assert not other.opponent.known_hand and not other.opponent.known_library
        assert [
            names[definition]
            for _, definition in sorted(own.agent.known_library.items())
        ] == [first, second]
