"""Score Pop Quiz's native choices and check the sideboard visibility boundary."""

from dataclasses import fields
from functools import partial

import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import reset_to_first_main
import managym
from managym._managym import _Scene, _scene
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    focused_target,
    hand_counts,
    literal_parts,
    offer_edges,
    printing,
    resolve,
    word,
)


def sideboard(env: managym.Env, scene: _Scene) -> dict[str, float]:
    names = definition_names(env)
    counts: dict[str, float] = {}
    for index, node in enumerate(scene.nodes):
        if (
            node.kind != word("NodeKind", "Object")
            or columns(scene, index)["zone"] != 0
        ):
            continue
        assert node.definition is not None
        name = names[node.definition]
        if scene.card_frames:
            assert columns(scene, index)["outside"] == 1
        counts[name] = counts.get(name, 0) + node.count
    return counts


def first_main(
    sideboards: tuple[dict[str, int], dict[str, int]],
    *,
    deck: dict[str, int] | None = None,
) -> tuple[managym.Env, int]:
    env = managym.Env(seed=23, skip_trivial=False)
    if deck is None:
        deck = {
            "Island": 34,
            "Secret of Bloodbending": 1,
            "Pop Quiz": 1,
            "Gray Ogre": 1,
        }
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [
                managym.PlayerConfig(str(seat), deck, sideboard)
                for seat, sideboard in enumerate(sideboards)
            ],
            decklists="closed",
        ),
    )
    assert actor == 0
    return env, actor


@pytest.mark.parametrize("sideboard_card", ["Pop Quiz", "Gray Ogre"])
def test_sideboard_card_alone_does_not_enable_inventory(sideboard_card: str) -> None:
    env, _ = first_main(
        ({"Island": 2, sideboard_card: 1}, {"Forest": 1}),
        deck={"Plains": 17, "Savannah Lions": 23},
    )
    assert sideboard(env, _scene(env)) == {}


def cast_pop_quiz(env: managym.Env, player: int) -> None:
    env.scenario_clear_hand(player)
    for card in ("Pop Quiz", "Gray Ogre"):
        env.scenario_force_card_in_hand(player, card)
    for _ in range(3):
        env.scenario_force_battlefield(player, "Island", ready=True)
    env.scenario_refresh()
    choose(env, "Pop Quiz")
    resolve(env)
    assert env.decision_observation().action_space.action_space_type == (
        managym.ActionSpaceEnum.LEARN
    )


@torch.no_grad()
@pytest.mark.parametrize("card_frames", [False, True])
def test_pop_quiz_scores_and_executes_discard_retrieval_and_decline(
    card_frames: bool,
) -> None:
    observe = partial(_scene, card_frames=card_frames)
    lessons = {"Combustion Technique", "It'll Quench Ya!"}
    env, seat = first_main(
        (
            {"Combustion Technique": 2, "It'll Quench Ya!": 1, "Forest": 1},
            {"Accumulate Wisdom": 1},
        )
    )
    inventory = {"Combustion Technique": 2, "It'll Quench Ya!": 1, "Forest": 1}
    priority = observe(env)
    assert sideboard(env, priority) == inventory
    names = definition_names(env)
    (combustion,) = [
        i
        for i, node in enumerate(priority.nodes)
        if names.get(node.definition) == "Combustion Technique"
    ]
    assert priority.nodes[combustion].count == 2
    if card_frames:
        assert columns(priority, combustion)["is_instant"] == 1
        assert columns(priority, combustion)["mana_value"] == 2
    cast_pop_quiz(env, seat)
    scene = observe(env)
    assert sideboard(env, scene) == inventory
    names = definition_names(env)
    raw = env.decision_observation()
    assert ask_text(scene)[0] == word("variant", "Effect::Learn")
    assert printing(names, scene, about(scene)) == "Pop Quiz"
    (learner,) = [edge for edge in scene.edges if answer(edge, "from")]
    assert learner.source == scene.ask.holder
    assert columns(scene, learner.target)["is_viewer"]
    assert not env.observation_for_player(1 - seat).opponent.known_hand

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(609)
        policy = ScenePolicy(32, 4, depth=1, card_frames=card_frames).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (len(raw.action_space.actions),)
    assert logits.isfinite().all() and value.isfinite()
    assert position.actions == tuple(range(len(raw.action_space.actions)))

    hand = {
        card.id: card for card in raw.agent_cards if card.zone == managym.ZoneEnum.HAND
    }
    outside = {card.candidate_id: card for card in raw.agent_sideboard}
    hand_size = raw.agent.zone_counts[managym.ZoneEnum.HAND]
    library_size = raw.agent.zone_counts[managym.ZoneEnum.LIBRARY]
    retrieved, discarded = set(), set()
    for action, offer, native in zip(
        position.actions, offer_edges(scene), raw.action_space.actions, strict=True
    ):
        assert offer.offered == action
        (operand,) = literal_parts(offer)
        branch = env.clone_env()
        branch.step(action)
        after = branch.observation_for_player(seat)
        new_hand = {
            card.registry_key
            for card in after.agent_cards
            if card.zone == managym.ZoneEnum.HAND
        }
        match native.action_type:
            case managym.ActionEnum.LEARN_TAKE_LESSON:
                (candidate,) = native.focus
                lesson = outside[candidate]
                focus = focused_target(offer)
                assert printing(names, scene, focus) == lesson.name
                assert columns(scene, focus)["zone"] == 0
                assert columns(scene, focus)["viewer_owns"] == 1
                assert scene.nodes[focus].count == 1
                assert operand.word == word("variant", "Action::LearnTakeLesson")
                assert operand.text == [
                    (
                        TOKEN_KINDS["variant"],
                        managym.catalog_token_value("ZoneType::Hand"),
                    )
                ]
                assert lesson.registry_key in new_hand
                assert {
                    c.candidate_id for c in after.agent_sideboard
                } == outside.keys() - {candidate}
                assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand_size + 1
                assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == library_size
                retrieved.add(lesson.name)
                remaining = inventory.copy()
                remaining[lesson.name] -= 1
                assert sideboard(branch, observe(branch)) == {
                    name: count for name, count in remaining.items() if count
                }

                choose(branch, "Pass priority")
                assert branch.decision_observation().agent.player_index == 1 - seat
                public = observe(branch)
                counts = hand_counts(branch, public)
                assert counts[lesson.name] == 1
                assert sum(counts.values()) == hand_size + 1
                scores, _ = policy(policy.prepare(public))
                assert scores.isfinite().all()
            case managym.ActionEnum.LEARN_DISCARD:
                (card_id,) = native.focus
                card = hand[card_id]
                focus = focused_target(offer)
                assert scene.nodes[focus].definition == card.registry_key
                assert operand.word == word("variant", "Effect::Discard")
                assert (
                    TOKEN_KINDS["variant"],
                    managym.catalog_token_value("Effect::DrawCards"),
                ) in operand.text
                assert any(
                    c.registry_key == card.registry_key
                    and c.zone == managym.ZoneEnum.GRAVEYARD
                    for c in after.agent_cards
                )
                assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand_size
                assert (
                    after.agent.zone_counts[managym.ZoneEnum.LIBRARY]
                    == library_size - 1
                )
                discarded.add(card.characteristics.name)
            case managym.ActionEnum.DECLINE_CHOICE:
                assert offer.target == offer.source and not operand.text
                assert operand.word == word("variant", "Action::Decline")
                assert new_hand == {card.registry_key for card in hand.values()}
                assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand_size
                assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == library_size
            case _:
                raise AssertionError(native.action_type)
    assert retrieved == lessons
    assert discarded == {"Gray Ogre", "Island"}


@torch.no_grad()
@pytest.mark.parametrize("card_frames", [False, True])
def test_bloodbending_learn_can_read_the_hand_but_neither_sideboard(
    card_frames: bool,
) -> None:
    policy = ScenePolicy(32, 4, depth=1, card_frames=card_frames).eval()
    inputs = []
    for hidden in ("Accumulate Wisdom", "Firebending Lesson"):
        env, caster = first_main(({"It'll Quench Ya!": 1}, {hidden: 1}))
        env.scenario_clear_hand(caster)
        env.scenario_force_card_in_hand(caster, "Secret of Bloodbending")
        for _ in range(14):
            env.scenario_force_battlefield(caster, "Island", ready=True)
        env.scenario_refresh()
        choose(env, "Secret of Bloodbending")
        choose(env, "Pay the offered cost")
        choose(env, "Target Opponent")
        choose(env, "Pay the offered cost")
        resolve(env)

        controlled = 1 - caster
        for _ in range(32):
            turn = env.decision_observation().turn
            if (
                turn.active_player_id == controlled
                and turn.phase == managym.PhaseEnum.PRECOMBAT_MAIN
            ):
                break
            choose(env, "Pass priority")
        else:
            raise AssertionError("the controlled main phase was not reached")
        cast_pop_quiz(env, controlled)
        raw = env.decision_observation()
        assert raw.agent.player_index == caster
        assert raw.opponent.sideboard_counts is None
        scene = _scene(env, card_frames=card_frames)
        assert ask_text(scene)[0] == word("variant", "Effect::Learn")
        names = definition_names(env)
        assert hidden not in (
            names[node.definition]
            for node in scene.nodes
            if node.definition is not None
        )
        assert sideboard(env, scene) == {"It'll Quench Ya!": 1}
        (learner,) = [edge for edge in scene.edges if answer(edge, "from")]
        assert not columns(scene, learner.target)["is_viewer"]
        assert [literal_parts(offer)[0].word for offer in offer_edges(scene)] == [
            word("variant", "Effect::Discard"),
            word("variant", "Effect::Discard"),
            word("variant", "Action::Decline"),
        ]
        assert {
            printing(names, scene, focused_target(offer))
            for offer in offer_edges(scene)
            if offer.target != offer.source
        } == {"Gray Ogre", "Island"}
        position = policy.prepare(scene)
        inputs.append(position)
        logits, value = policy(position)
        assert logits.shape == (3,) and logits.isfinite().all() and value.isfinite()
        env.step(position.actions[-1])
        assert env.observation_for_player(controlled).agent_sideboard[0].name == hidden

    for field in fields(SceneInput):
        torch.testing.assert_close(
            *(getattr(position, field.name) for position in inputs)
        )


@pytest.mark.parametrize("card_frames", [False, True])
def test_extrapolate_reveals_only_the_two_committed_outside_game_choices(
    card_frames: bool,
) -> None:
    spell = "Extrapolate the Impossible"
    env, owner = first_main(
        ({"Gray Ogre": 2, "Bear Cub": 1, "Opt": 1}, {"Forest": 1}),
        deck={"Swamp": 39, spell: 1},
    )
    env.scenario_clear_hand(owner)
    env.scenario_force_card_in_hand(owner, spell)
    for _ in range(2):
        env.scenario_force_battlefield(owner, "Swamp", ready=True)
    env.scenario_refresh()
    assert sideboard(env, _scene(env, card_frames=card_frames)) == {
        "Gray Ogre": 2,
        "Bear Cub": 1,
        "Opt": 1,
    }
    choose(env, spell)
    resolve(env)
    choose(env, "Select Gray Ogre")
    partial = _scene(env, card_frames=card_frames)
    assert sideboard(env, partial) == {"Gray Ogre": 2, "Bear Cub": 1, "Opt": 1}
    assert {
        card.name for card in env.observation_for_player(1 - owner).agent_sideboard
    } == {"Forest"}
    names = definition_names(env)
    (selected,) = [edge.target for edge in partial.edges if answer(edge, "selected")]
    assert printing(names, partial, selected) == "Gray Ogre"
    assert partial.nodes[selected].count == 1
    choose(env, "Bear Cub")

    assert env.current_agent_index() == 1 - owner
    public = _scene(env, card_frames=card_frames)
    revealed = {"Gray Ogre": 1, "Bear Cub": 1}
    # The publicly visible Wish also makes the viewer's own Forest relevant.
    assert sideboard(env, public) == {**revealed, "Forest": 1}
    assert {
        printing(names, public, focused_target(offer)) for offer in offer_edges(public)
    } == revealed.keys()
    choose(env, "Bear Cub")
    after = _scene(env, card_frames=card_frames)
    assert sideboard(env, after) == {"Gray Ogre": 2, "Opt": 1}
    (bear,) = [
        i
        for i, node in enumerate(after.nodes)
        if names.get(node.definition) == "Bear Cub"
    ]
    frame = columns(after, bear)
    assert frame["zone"] == int(managym.ZoneEnum.HAND) + 1 and frame["viewer_owns"]
