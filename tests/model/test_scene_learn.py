"""Score Pop Quiz's native choices and check the sideboard visibility boundary."""

from dataclasses import fields

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.input import SceneInput
from manabot.semantic.learning import TOKEN_KINDS
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import reset_to_first_main
import managym
from managym._managym import _scene as observe
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import (
    about,
    answer,
    ask_text,
    columns,
    literal_parts,
    offer_edges,
    offer_focus,
    printing,
    resolve,
    word,
)


def first_main(
    sideboards: tuple[dict[str, int], dict[str, int]],
) -> tuple[managym.Env, int]:
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {"Island": 34, "Secret of Bloodbending": 1, "Pop Quiz": 1, "Gray Ogre": 1}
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
def test_pop_quiz_scores_and_executes_discard_retrieval_and_decline() -> None:
    lessons = {"Combustion Technique", "It'll Quench Ya!"}
    env, seat = first_main(
        (
            {"Combustion Technique": 1, "It'll Quench Ya!": 1, "Forest": 1},
            {"Accumulate Wisdom": 1},
        )
    )
    cast_pop_quiz(env, seat)
    scene = observe(env)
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
        policy = ScenePolicy(32, 4, depth=1).eval()
    position = policy.prepare(scene)
    logits, value = policy(position)
    assert logits.shape == (5,) and logits.isfinite().all() and value.isfinite()
    assert logits.unique().numel() == len(logits)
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
                (focus,) = offer_focus(offer)
                assert printing(names, scene, focus) == lesson.name
                assert columns(scene, focus)["zone"] == 0
                assert columns(scene, focus)["viewer_owns"] == 1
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

                choose(branch, "Pass priority")
                assert branch.decision_observation().agent.player_index == 1 - seat
                public = observe(branch)
                assert [
                    program
                    for program in public.nodes[1].programs
                    if program[0] == word("PlayerFact", "KnownHand")
                ] == [
                    [
                        word("PlayerFact", "KnownHand"),
                        (TOKEN_KINDS["integer"], 1),
                        (TOKEN_KINDS["definition_ref"], lesson.registry_key),
                    ]
                ]
                assert all(
                    node.definition != lesson.registry_key for node in public.nodes
                )
                scores, _ = policy(policy.prepare(public))
                assert scores.isfinite().all()
            case managym.ActionEnum.LEARN_DISCARD:
                (card_id,) = native.focus
                card = hand[card_id]
                (focus,) = offer_focus(offer)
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
                assert not offer_focus(offer) and not operand.text
                assert operand.word == word("variant", "Action::Decline")
                assert new_hand == {card.registry_key for card in hand.values()}
                assert after.agent.zone_counts[managym.ZoneEnum.HAND] == hand_size
                assert after.agent.zone_counts[managym.ZoneEnum.LIBRARY] == library_size
            case _:
                raise AssertionError(native.action_type)
    assert retrieved == lessons
    assert discarded == {"Gray Ogre", "Island"}


@torch.no_grad()
def test_bloodbending_learn_can_read_the_hand_but_neither_sideboard() -> None:
    policy = ScenePolicy(32, 4, depth=1).eval()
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
        scene = observe(env)
        assert ask_text(scene)[0] == word("variant", "Effect::Learn")
        names = definition_names(env)
        assert not {hidden, "It'll Quench Ya!"}.intersection(
            names[node.definition]
            for node in scene.nodes
            if node.definition is not None
        )
        (learner,) = [edge for edge in scene.edges if answer(edge, "from")]
        assert not columns(scene, learner.target)["is_viewer"]
        assert [literal_parts(offer)[0].word for offer in offer_edges(scene)] == [
            word("variant", "Effect::Discard"),
            word("variant", "Effect::Discard"),
            word("variant", "Action::Decline"),
        ]
        assert {
            printing(names, scene, offer_focus(offer)[0])
            for offer in offer_edges(scene)
            if offer_focus(offer)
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
