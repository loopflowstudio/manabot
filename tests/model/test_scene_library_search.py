"""Choose a card or finish a private search, then check what the spell did."""

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _Scene, _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import about, columns, printing, resolve, word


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

    names = definition_names(env)
    assert printing(names, scene, about(scene)) == "Bushwhack"
    assert any(
        edge.role == word("EdgeRole", "Searches")
        and columns(scene, edge.target)["is_viewer"]
        for edge in scene.edges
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
            definition = scene.nodes[scene.offers[index].focus[0]].definition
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
    assert partial.nodes[-1].programs != scene.nodes[-1].programs
    (selected,) = [
        e.target for e in partial.edges if e.role == word("EdgeRole", "Selected")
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
        assert scene.prompt_kind == word("PromptKind", "SearchDistinctNames")
        assert printing(names, scene, about(scene)) == "Elemental Teachings"
        (searcher,) = [
            edge.target
            for edge in scene.edges
            if edge.role == word("EdgeRole", "Searches")
        ]
        assert columns(scene, searcher)["is_viewer"] == 1
        (prompt,) = scene.nodes[-1].programs
        assert [value for kind, value in prompt if kind == TOKEN_KINDS["integer"]] == [
            4 - len(selected),
            2,
        ]
        assert {
            printing(names, scene, edge.target)
            for edge in scene.edges
            if edge.role == word("EdgeRole", "Selected")
        } == selected
        picks = {
            printing(names, scene, offer.focus[0]): offer.action
            for offer in scene.offers
            if offer.focus
        }
        assert picks.keys() == set(lands) - selected
        (finish,) = [offer for offer in scene.offers if not offer.focus]
        assert finish.operands[0].role == word("OfferRole", "Finish")
        prepared = policy.prepare(scene)
        logits, value = policy(prepared)
        assert logits.shape == (env.action_count(),)
        assert logits.isfinite().all() and value.isfinite()
        env.step(prepared.actions[picks[land]])
        selected.add(land)
        if len(selected) == 1:
            branch = env.clone_env()
            partial = observe(branch)
            (finish,) = [offer for offer in partial.offers if not offer.focus]
            branch.step(finish.action)
            split = observe(branch)
            assert split.nodes[-1].programs == [
                [(TOKEN_KINDS["integer"], 1), word("EventWord", "EntersTapped")]
            ]
            (only_pick,) = split.offers
            assert printing(names, split, only_pick.focus[0]) == land
            branch.step(only_pick.action)
            assert land in zone_printings(
                names, observe(branch), managym.ZoneEnum.GRAVEYARD
            )

    assert env.current_agent_index() == 1 - actor
    for count, land in zip((2, 1), lands[:2], strict=True):
        scene = observe(env)
        assert scene.prompt_kind == word("PromptKind", "OpponentSplitsRevealed")
        assert printing(names, scene, about(scene)) == "Elemental Teachings"
        (library_owner,) = [
            edge.target
            for edge in scene.edges
            if edge.role == word("EdgeRole", "SelectsFrom")
        ]
        assert columns(scene, library_owner)["is_viewer"] == 0
        assert scene.nodes[-1].programs == [
            [(TOKEN_KINDS["integer"], count), word("EventWord", "EntersTapped")]
        ]
        assert sorted(zone_printings(names, scene, managym.ZoneEnum.LIBRARY)) == sorted(
            selected
        )
        if count == 1:
            assert lands[0] in zone_printings(names, scene, managym.ZoneEnum.GRAVEYARD)
        picks = {}
        for offer in scene.offers:
            (target,) = offer.focus
            (operand,) = offer.operands
            assert operand.role == word("OfferRole", "SelectCard")
            assert operand.program == [
                (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value("ZoneType::Graveyard"),
                )
            ]
            picks[printing(names, scene, target)] = offer.action
        assert picks.keys() == selected
        assert len(scene.offers) == len(selected)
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
    assert scene.prompt_kind == word("PromptKind", "SearchDistinctNames")
    picks = {
        printing(names, scene, offer.focus[0]): offer.action
        for offer in scene.offers
        if offer.focus
    }
    assert picks.keys() == {"Honest Work", "Imprisoned in the Moon"}
    env.step(picks["Imprisoned in the Moon"])
    scene = observe(env)
    (finish,) = [offer for offer in scene.offers if not offer.focus]
    assert finish.operands[0].role == word("OfferRole", "Finish")
    env.step(finish.action)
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
    assert scene.prompt_kind == word("PromptKind", "LookAndSelect")

    assert printing(names, scene, about(scene)) == "Squad Rallier"
    inspected = sorted(
        (edge.operand, printing(names, scene, edge.target))
        for edge in scene.edges
        if edge.role == word("EdgeRole", "Inspected") and edge.source == about(scene)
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
    for offer in scene.offers:
        (operand,) = offer.operands
        if operand.role == word("OfferRole", "SelectCard"):
            (target,) = offer.focus
            assert printing(names, scene, target) == "Gray Ogre"
            assert (
                TOKEN_KINDS["variant"],
                managym.catalog_token_value("ZoneType::Hand"),
            ) in operand.program
            picks.append(offer)
        else:
            assert operand.role == word("OfferRole", "Decline") and not offer.focus
            assert (TOKEN_KINDS["boolean"], 1) in operand.program
    assert 0 < len(picks) < len(inspected)
    (decline,) = [offer for offer in scene.offers if not offer.focus]

    policy = ScenePolicy(32, 4).eval()
    prepared = policy.prepare(scene)
    logits, value = policy(prepared)
    assert logits.shape == (env.action_count(),)
    assert logits.isfinite().all() and value.isfinite()
    definition = scene.nodes[picks[0].focus[0]].definition
    assert definition is not None
    for offer in (picks[0], decline):
        branch = env.clone_env()
        branch.step(prepared.actions[offer.action])
        own = branch.observation_for_player(actor)
        other = branch.observation_for_player(1 - actor)
        taken = int(bool(offer.focus))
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
    assert scene.prompt_kind == word("PromptKind", "LookAndSelect")
    (prompt,) = scene.nodes[-1].programs
    limit = prompt.index(
        (TOKEN_KINDS["field"], managym.catalog_token_value("max_mana_value"))
    )
    assert prompt[limit + 1] == (TOKEN_KINDS["integer"], 6)
    names = definition_names(env)
    pick = next(
        offer
        for offer in scene.offers
        if offer.focus and printing(names, scene, offer.focus[0]) == "Gray Ogre"
    )
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ZoneType::Battlefield"),
    ) in pick.operands[0].program
    actor = env.decision_observation().agent.player_index
    env.step(pick.action)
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
    assert look.prompt_kind == word("PromptKind", "LookAndSelect")
    assert len(look.offers) == 3
    assert all(
        offer.operands[0].role == word("OfferRole", "SelectCard")
        for offer in look.offers
    )
    pick = next(
        offer
        for offer in look.offers
        if printing(names, look, offer.focus[0]) == "Accumulate Wisdom"
    )
    actor = env.decision_observation().agent.player_index
    env.step(pick.action)
    order = observe(env)
    assert order.prompt_kind == word("PromptKind", "OrderLibrary")

    assert printing(names, order, about(order)) == "Accumulate Wisdom"
    assert order.nodes[-1].programs == [
        [(TOKEN_KINDS["variant"], managym.catalog_token_value("LibraryEnd::Bottom"))]
    ]
    assert {printing(names, order, offer.focus[0]) for offer in order.offers} == {
        "Accumulate Wisdom",
        "Island",
    }
    for offer in order.offers:
        assert offer.operands[0].role == word("OfferRole", "OrderCard")
        branch = env.clone_env()
        branch.step(offer.action)
        partial = observe(branch)
        (edge,) = [
            edge for edge in partial.edges if edge.role == word("EdgeRole", "Ordered")
        ]
        assert edge.source == about(partial) and edge.operand == 0
        first = printing(names, partial, edge.target)
        assert first == printing(names, order, offer.focus[0])
        (last,) = partial.offers
        assert edge.target not in last.focus
        second = printing(names, partial, last.focus[0])
        branch.step(last.action)
        own = branch.observation_for_player(actor)
        other = branch.observation_for_player(1 - actor)
        assert own.agent.zone_counts[managym.ZoneEnum.HAND] == 1
        assert not other.opponent.known_hand and not other.opponent.known_library
        assert [
            names[definition]
            for _, definition in sorted(own.agent.known_library.items())
        ] == [first, second]
