"""Play permanent choices through their native Scene offers."""

from unittest.mock import patch

import pytest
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
    ask_terms,
    ask_text,
    columns,
    focused_target,
    literal_parts,
    object_in,
    offer_edges,
    printing,
    relation,
    resolve,
    word,
)


@torch.no_grad()
def test_perforating_artist_scores_both_sacrifices_and_decline() -> None:
    artist = "Perforating Artist"
    creatures = {"Gray Ogre", "Dwynen's Elite"}
    env = priority_root((), (artist,), opponent=(*sorted(creatures), "Swamp"))
    defender = 1 - env.decision_observation().agent.player_index
    env.scenario_force_card_in_hand(defender, "Swamp")
    env.scenario_refresh()
    for _ in range(24):
        raw = env.decision_observation()
        if (
            raw.action_space.action_space_type
            == managym.ActionSpaceEnum.LOOK_AND_SELECT
        ):
            break
        action = next(
            i
            for i, label in enumerate(choices(env))
            if label == "Pass priority"
            or label.startswith(
                ("Attack with ", "Do not block with ", "Decline / finish")
            )
        )
        env.step(action)
    else:
        raise AssertionError("raid did not reach the permanent choice")

    assert raw.agent.player_index == defender and raw.agent.life == 17
    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "ObjectSelector::Chosen")
    names = definition_names(env)
    resolving = about(scene)
    assert printing(names, scene, resolving) == artist
    (controller,) = [
        edge.target
        for edge in scene.edges
        if edge.source == scene.ask.holder and answer(edge, "from")
    ]
    assert columns(scene, controller)["is_viewer"]
    instruction = ask_terms(scene)
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::Sacrifice"),
    ) in instruction
    assert (
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("Effect::LoseLife"),
    ) in scene.nodes[resolving].programs[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 3

    by_object = {p.object_id: p for p in raw.agent_permanents}
    offered: set[str] = set()
    for action, offer, native in zip(
        position.actions, offer_edges(scene), raw.action_space.actions, strict=True
    ):
        assert offer.offered == action
        (operand,) = literal_parts(offer)
        expected = {*creatures, "Swamp"}
        branch = env.clone_env()
        branch.step(action)
        after = branch.observation_for_player(defender)
        if native.action_type == managym.ActionEnum.SELECT_CARD:
            (object_id,) = native.focus
            permanent = by_object[object_id]
            focus = focused_target(offer)
            assert object_in(scene.nodes[focus], "permanent")
            assert scene.nodes[focus].definition == permanent.registry_key
            assert operand.word is None
            assert operand.text == instruction
            name = permanent.characteristics.name
            offered.add(name)
            expected.remove(name)
            assert after.agent.life == 17
            assert any(
                card.registry_key == permanent.registry_key
                and card.zone == managym.ZoneEnum.GRAVEYARD
                for card in after.agent_cards
            )
        else:
            assert native.action_type == managym.ActionEnum.DECLINE_CHOICE
            assert operand.word == word("variant", "Action::Decline")
            assert offer.target == offer.source and not operand.text
            assert after.agent.life == 14
        assert {p.characteristics.name for p in after.agent_permanents} == expected
    assert offered == creatures


@torch.no_grad()
def test_legend_rule_keeps_exact_permanents_after_both_players_choose() -> None:
    suki = "Suki, Kyoshi Warrior"
    gran = "Gran-Gran"
    env = priority_root(("Giant Growth",), ("Forest", suki), opponent=(gran,))
    active = env.decision_observation().agent.player_index
    opponent = 1 - active
    choose(env, "Giant Growth")
    choose(env, suki)
    resolve(env)
    env.scenario_force_battlefield(active, suki)
    env.scenario_force_battlefield(opponent, gran)
    env.scenario_refresh()
    choose(env, "Pass priority")

    raw = env.decision_observation()
    assert raw.action_space.action_space_type == managym.ActionSpaceEnum.LEGEND_RULE
    assert raw.agent.player_index == active
    powers = {
        p.object_id: p.characteristics.power
        for p in raw.agent_permanents
        if p.characteristics.name == suki
    }
    gran_ids = {p.object_id for p in raw.opponent_permanents}
    assert len(powers) == len(gran_ids) == 2
    assert len(set(powers.values())) == 2

    names = definition_names(env)
    scene = observe(env)
    legend_prompt = word("variant", "Rule::LegendRule")
    keep_legend = None
    assert ask_text(scene)[0] == legend_prompt
    assert not any(answer(edge, "selected") for edge in scene.edges)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 2

    kept_sukis: set[int] = set()
    for action, offer in zip(position.actions, offer_edges(scene), strict=True):
        (keep_suki,) = raw.action_space.actions[action].focus
        kept_sukis.add(keep_suki)
        assert offer.offered == action
        focus = focused_target(offer)
        assert printing(names, scene, focus) == suki
        assert columns(scene, focus)["power"] == powers[keep_suki]
        (operand,) = literal_parts(offer)
        assert operand.word == keep_legend

        branch = env.clone_env()
        branch.step(action)
        remaining = branch.decision_observation()
        assert (
            remaining.action_space.action_space_type
            == managym.ActionSpaceEnum.LEGEND_RULE
        )
        assert remaining.agent.player_index == opponent
        assert {p.object_id for p in remaining.agent_permanents} == gran_ids
        assert {
            p.object_id
            for p in remaining.opponent_permanents
            if p.characteristics.name == suki
        } == set(powers)

        draft = observe(branch)
        assert ask_text(draft)[0] == legend_prompt
        (kept,) = [edge for edge in draft.edges if answer(edge, "selected")]
        assert kept.source == draft.ask.holder
        assert printing(names, draft, kept.target) == suki
        assert columns(draft, kept.target)["power"] == powers[keep_suki]
        draft_position = policy.prepare(draft)
        logits, value = policy(draft_position)
        assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
        assert len({focused_target(offer) for offer in offer_edges(draft)}) == 2
        kept_grans: set[int] = set()
        for index, keep_offer in zip(
            draft_position.actions, offer_edges(draft), strict=True
        ):
            (keep_gran,) = remaining.action_space.actions[index].focus
            kept_grans.add(keep_gran)
            assert keep_offer.offered == index
            focus = focused_target(keep_offer)
            assert printing(names, draft, focus) == gran
            (operand,) = literal_parts(keep_offer)
            assert operand.word == keep_legend

            finished = branch.clone_env()
            finished.step(index)
            for player, legend, before, survivor in (
                (active, suki, set(powers), keep_suki),
                (opponent, gran, gran_ids, keep_gran),
            ):
                after = finished.observation_for_player(player)
                assert {
                    p.object_id
                    for p in after.agent_permanents
                    if p.characteristics.name == legend
                } == {survivor}
                assert {
                    card.id
                    for card in after.agent_cards
                    if card.zone == managym.ZoneEnum.GRAVEYARD
                    and card.characteristics.name == legend
                } == before - {survivor}
        assert kept_grans == gran_ids
    assert kept_sukis == set(powers)


@pytest.mark.parametrize(
    ("spell", "lands", "x"),
    [
        ("Clone", ("Island",) * 4, 0),
        ("Altered Ego", ("Forest",) * 3 + ("Island",) * 3, 2),
    ],
)
@torch.no_grad()
def test_enter_as_copy_scores_and_executes_each_offer(
    spell: str, lands: tuple[str, ...], x: int
) -> None:
    villager = "Wolf Cove Villager"
    ogre = "Gray Ogre"
    env = priority_root((spell,), (*lands, villager), opponent=(ogre,))
    choose(env, spell)
    if x:
        choose(env, f"X = {x}")
    resolve(env)
    raw = env.decision_observation()
    assert raw.action_space.action_space_type == managym.ActionSpaceEnum.CHOOSE_TARGET
    viewer = raw.agent.player_index
    candidates = {
        p.id: p
        for p in (*raw.agent_permanents, *raw.opponent_permanents)
        if p.characteristics.name in {villager, ogre}
    }

    scene = observe(env)
    assert ask_text(scene)[0] == word("variant", "ReplacementEffect::EntersAsCopy")
    names = definition_names(env)
    entering = about(scene)
    assert printing(names, scene, entering) == spell
    assert object_in(scene.nodes[entering], "spell")
    assert columns(scene, entering)["x"] == x
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == 3

    offered: set[str] = set()
    for index, offer in zip(position.actions, offer_edges(scene), strict=True):
        assert offer.offered == index
        native = raw.action_space.actions[index]
        branch = env.clone_env()
        branch.step(index)
        after = branch.observation_for_player(viewer)
        copies = [p for p in after.agent_permanents if p.copy is not None]
        in_graveyard = {
            card.characteristics.name
            for card in after.agent_cards
            if card.zone == managym.ZoneEnum.GRAVEYARD
        }
        if native.action_type == managym.ActionEnum.DECLINE_CHOICE:
            (decline,) = literal_parts(offer)
            assert decline.word == word("variant", "Action::Decline")
            assert offer.target == offer.source and not decline.text
            assert not copies and spell in in_graveyard
            continue

        assert native.action_type == managym.ActionEnum.CHOOSE_TARGET
        (candidate_id,) = native.focus
        candidate = candidates[candidate_id]
        name = candidate.characteristics.name
        focus = focused_target(offer)
        assert object_in(scene.nodes[focus], "permanent")
        assert printing(names, scene, focus) == name
        assert columns(scene, focus)["viewer_controls"] == (name == villager)
        copy, *terms = literal_parts(offer)
        assert copy.word is None
        assert (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("ReplacementEffect::EntersAsCopy"),
        ) in copy.text
        if x:
            (paid_x,) = terms
            assert paid_x.word is None
            assert paid_x.text == [(TOKEN_KINDS["integer"], x)]
        else:
            assert not terms
        (copied,) = copies
        assert copied.characteristics.name == name
        assert copied.tapped == (name == villager)
        assert copied.plus1_counters == x
        assert spell not in in_graveyard
        offered.add(name)
    assert offered == {villager, ogre}


@torch.no_grad()
def score_entry(env: managym.Env, entrant: str, kind: str) -> _Scene:
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "chosen")
    assert printing(definition_names(env), scene, about(scene)) == entrant
    prompt = ask_terms(scene)
    assert word("variant", f"EntryChoiceKind::{kind}") in prompt
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    with patch.object(policy.score, "forward", wraps=policy.score.forward) as score:
        logits, value = policy(position)
    (candidates,) = score.call_args.args
    count = len(env.decision_observation().action_space.actions)
    assert tuple(position.actions) == tuple(range(count))
    assert logits.shape == (count,) and logits.isfinite().all() and value.isfinite()
    # Distinct actor inputs can round to the same scalar score.
    assert candidates.unique(dim=0).size(0) == count
    if count > 1:
        assert logits.min() < logits.max()
    return scene


def test_uncharted_haven_scores_five_entry_colors_and_produces_chosen_mana() -> None:
    name = "Uncharted Haven"
    env = priority_root((name,), ("Forest",), mana_floats="all")
    viewer = env.decision_observation().agent.player_index
    env.scenario_clear_hand(1 - viewer)
    env.scenario_refresh()
    choose(env, name)

    scene = score_entry(env, name, "Color")
    labels = choices(env)
    for offer, color in zip(
        offer_edges(scene), ("White", "Blue", "Black", "Red", "Green"), strict=True
    ):
        assert labels[offer.offered].endswith(f"Choose {color}")
        (operand,) = literal_parts(offer)
        assert offer.target == offer.source
        assert operand.word is None
        assert operand.text == [word("variant", f"Color::{color}")]

        if color not in {"Blue", "Green"}:
            continue
        branch = env.clone_env()
        branch.step(offer.offered)
        after = branch.observation_for_player(viewer)
        (haven,) = [p for p in after.agent_permanents if p.characteristics.name == name]
        assert haven.tapped and haven.chosen == f"color {color}"

        for _ in range(40):
            available = choices(branch)
            if any(
                label.startswith("Tap for mana") and name in label
                for label in available
            ):
                choose(branch, name)
                break
            choose(branch, "Pass priority")
        else:
            raise AssertionError("Uncharted Haven did not untap")
        mana, index = {"Blue": ("U", 1), "Green": ("G", 4)}[color]
        choose(branch, f"Add {{{mana}}}")
        assert branch.observation_for_player(viewer).agent.mana == [
            int(slot == index) for slot in range(6)
        ]


def test_adaptive_automaton_scores_groups_and_commits_only_the_chosen_type() -> None:
    name = "Adaptive Automaton"
    elf = "Llanowar Elves"
    env = priority_root((name,), ("Forest", "Forest", "Forest", elf))
    viewer = env.decision_observation().agent.player_index
    choose(env, name)
    resolve(env)

    groups = score_entry(env, name, "CreatureType")
    for offer, label in zip(offer_edges(groups), choices(env), strict=True):
        first, last = label.split("Native description: Types ")[1].split(" through ")
        (operand,) = literal_parts(offer)
        assert offer.target == offer.source
        assert operand.word == word("field", "group")
        assert [token for token in operand.text if token[0] == TOKEN_KINDS["text"]] == [
            word("text", first),
            word("text", last),
        ]

    choose(env, "Types Construct through Gnoll")
    draft = env.observation_for_player(viewer)
    assert name not in {p.characteristics.name for p in draft.agent_permanents}
    assert (
        next(
            p.characteristics.power
            for p in draft.agent_permanents
            if p.characteristics.name == elf
        )
        == 1
    )

    leaf = score_entry(env, name, "CreatureType")
    checked: set[str] = set()
    for offer, label in zip(offer_edges(leaf), choices(env), strict=True):
        subtype = label.split("Native description: Choose ")[1]
        (operand,) = literal_parts(offer)
        assert offer.target == offer.source
        assert operand.word is None
        assert operand.text == [word("text", subtype)]
        if subtype not in {"Elf", "Construct"}:
            continue
        branch = env.clone_env()
        branch.step(offer.offered)
        after = {
            p.characteristics.name: p
            for p in branch.observation_for_player(viewer).agent_permanents
        }
        assert after[name].chosen == f"creature type {subtype}"
        assert after[elf].characteristics.power == (2 if subtype == "Elf" else 1)
        checked.add(subtype)
    assert checked == {"Elf", "Construct"}


def test_lost_order_of_jarkeld_entry_offer_points_to_the_opponent() -> None:
    name = "Lost Order of Jarkeld"
    env = priority_root((name,), ("Plains",) * 4, opponent=("Gray Ogre",))
    viewer = env.decision_observation().agent.player_index
    choose(env, name)
    resolve(env)

    scene = score_entry(env, name, "Opponent")
    (offer,) = offer_edges(scene)
    (operand,) = literal_parts(offer)
    opponent = focused_target(offer)
    assert scene.nodes[opponent].kind == word("NodeKind", "Player")
    assert not columns(scene, opponent)["is_viewer"]
    assert operand.word is None and not operand.text
    env.step(offer.offered)
    after = env.observation_for_player(viewer)
    (knights,) = [p for p in after.agent_permanents if p.characteristics.name == name]
    assert knights.chosen == f"opponent (seat {2 - viewer})"
    assert knights.characteristics.power == knights.characteristics.toughness == 2
    standing = observe(env)
    (opponent_edge,) = [e for e in standing.edges if answer(e, "opponent")]
    assert printing(definition_names(env), standing, opponent_edge.source) == name
    assert not columns(standing, opponent_edge.target)["is_viewer"]


@torch.no_grad()
def test_entry_order_bindings_commit_both_copies_together() -> None:
    voice = "Voice of All"
    rite = "Rite of Replication"
    env = priority_root(
        (voice, rite), ("Plains",) * 4 + ("Island",) * 4 + ("Doubling Season",)
    )
    viewer = env.decision_observation().agent.player_index
    choose(env, voice)
    resolve(env)
    choose(env, "Choose Black")
    choose(env, rite)
    choose(env, voice)
    resolve(env)

    def voices(game: managym.Env) -> list[managym.Permanent]:
        return [
            p
            for p in game.observation_for_player(viewer).agent_permanents
            if p.characteristics.name == voice
        ]

    (original,) = voices(env)
    native = env.decision_observation().action_space.actions
    scene = observe(env)
    assert ask_text(scene)[0] == word("field", "order")
    names = definition_names(env)
    (source,) = [
        edge.target
        for edge in scene.edges
        if edge.source == scene.ask.holder and relation(edge, "Source")
    ]
    assert printing(names, scene, source) == rite

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert tuple(position.actions) == (0, 1)
    assert logits.shape == (2,) and logits.isfinite().all() and value.isfinite()
    torch.testing.assert_close(logits[0], logits[1])

    entrants: dict[int, int] = {}
    for action, offer in zip(position.actions, offer_edges(scene), strict=True):
        assert native[action].action_type == managym.ActionEnum.CHOOSE_MODE
        (entrant,) = native[action].focus
        entrants[action] = entrant
        assert offer.offered == action
        focus = focused_target(offer)
        assert printing(names, scene, focus) == voice
        assert object_in(scene.nodes[focus], "card")
        assert columns(scene, focus)["zone"] == 0
        (operand,) = literal_parts(offer)
        assert operand.word is None
        assert word("variant", "EntryChoiceKind::Color") in operand.text
    assert (
        len(set(entrants.values()))
        == len({focused_target(offer) for offer in offer_edges(scene)})
        == 2
    )

    for first in position.actions:
        branch = env.clone_env()
        branch.step(first)
        first_prompt = score_entry(branch, voice, "Color")
        for action, color, next_action, next_color in (
            (3, "Red", 4, "green"),
            (4, "Green", 3, "red"),
        ):
            fork = branch.clone_env()
            fork.step(offer_edges(first_prompt)[action].offered)
            assert [p.id for p in voices(fork)] == [original.id]
            assert [
                offer.focus
                for offer in fork.decision_observation().action_space.actions
            ] == [[entrants[1 - first]]] * 5
            second_prompt = score_entry(fork, voice, "Color")
            (selected,) = [
                edge.target
                for edge in second_prompt.edges
                if edge.source == second_prompt.ask.holder and answer(edge, "selected")
            ]
            assert selected != about(second_prompt)
            assert printing(names, second_prompt, selected) == voice
            assert [
                word("variant", "EntryChoiceKind::Color"),
                word("variant", f"Color::{color}"),
            ] in second_prompt.nodes[selected].programs
            fork.step(offer_edges(second_prompt)[next_action].offered)

            after = voices(fork)
            assert len(after) == 3
            assert {p.object_id: p.protection_from for p in after} == {
                original.object_id: ["black"],
                entrants[first]: [color.lower()],
                entrants[1 - first]: [next_color],
            }
