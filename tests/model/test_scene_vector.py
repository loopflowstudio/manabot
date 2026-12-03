"""Score live Scene rows and replay the selected offers through native slots."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.decision_settings import DecisionSettings
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.observation import step_buffers
from manabot.scene.input import program_vocabulary
from manabot.scene.rows import SceneSpace
import managym
from managym._managym import _scene
from managym.format import Constructed
from managym.recording import GameRecord
from tests.fixtures.scene_nodes import ask_text, offer_edges, word


@torch.no_grad()
def test_scene_vector_scores_masked_slots_and_replays_native_actions() -> None:
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
            managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
        ]
    )
    buffers = step_buffers(2)
    space = SceneSpace(DecisionSettings(max_actions=64, action_overflow="first-legal"))
    policy = ScenePolicy(32, 4, depth=1).eval()
    with closing(RecordedVectorEnv(num_envs=2, seed=609, threads=2)) as env:
        space.configure(env, buffers)
        env.reset_all_into_buffers(setup)
        with pytest.raises(ValueError, match="no registered observation layout"):
            env.observation_rows()

        scalars = [managym.Env(seed=seed) for seed in env.current_game_seeds()]
        for scalar in scalars:
            scalar.reset(setup)
        reversed_rows = space.vector_rows(env, np.array([1, 0, 1])).scenes
        assert reversed_rows[0].batch is reversed_rows[1].batch
        assert reversed_rows[0].bounds == reversed_rows[2].bounds
        assert (
            reversed_rows[0].bounds["node_start"]
            > reversed_rows[1].bounds["node_start"]
        )
        for mask in ([True, True], [False, True], [True, False]):
            slots = np.flatnonzero(mask)
            scenes = space.vector_rows(env, slots).scenes
            actions = [-1, -1]
            for slot, scene, score in zip(
                slots,
                scenes,
                policy.forward_many(policy.prepare_many(scenes)),
                strict=True,
            ):
                scalar = scalars[slot]
                logits, value = score
                expected = _scene(scalar)
                assert scene.viewer == scalar.current_agent_index()
                assert scene.holder == expected.ask.holder
                assert scene.turn == expected.turn
                torch.testing.assert_close(
                    (logits, value), policy(policy.prepare(expected))
                )
                native = scalar.observation_for_player(
                    scalar.current_agent_index()
                ).action_space.actions
                assert scene.action_metadata[:, 0].tolist() == [
                    int(a.action_type) for a in native
                ]
                action = int(logits.argmax())
                actions[slot] = action
                scalar.step(action)
            env.step_isolated_into_buffers(actions, mask)
            assert env.state_digests() == [scalar.state_digest() for scalar in scalars]
            for slot in slots:
                assert env.game_inputs(int(slot)).actions[-1] == actions[slot]

        env.load_slots_into_buffers([managym.SlotLoad.fresh(1)], isolated=True)
        assert env.current_game_seeds() == [609, 612]
        (reopened,) = space.vector_rows(env, np.array([1])).scenes
        fresh = managym.Env(seed=612)
        fresh.reset(setup)
        assert reopened.holder == _scene(fresh).ask.holder
        assert env.state_digests()[1] == fresh.state_digest()


def test_scene_vector_capacity_retains_the_exact_opening(tmp_path: Path) -> None:
    setup = managym.GameSetup(
        [managym.PlayerConfig(seat, {"Island": 24}) for seat in ("p0", "p1")]
    )
    scope = CaptureScope(tmp_path)
    strict = SceneSpace(DecisionSettings(max_actions=1))
    with capture_scope(scope), closing(RecordedVectorEnv(num_envs=2, seed=609)) as env:
        strict.configure(env, step_buffers(2))
        env.reset_all_into_buffers(setup)
        slots = np.array([1])
        with pytest.raises(managym.ObservationCapacity):
            strict.vector_rows(env, slots)
        (receipt,) = scope.paths
        record = GameRecord.model_validate_json(receipt.read_bytes())
        (game,) = record.games
        assert game.seed == 610
        assert game.actions == []
        assert game.frame == env.semantic_decision_frames_json([False, True])[1]

        prefix = replace(
            strict,
            settings=strict.settings.model_copy(
                update={"action_overflow": "first-legal"}
            ),
        )
        (scene,) = prefix.vector_rows(env, slots).scenes
        assert scene.edges["offered"][scene.edges["offered"] >= 0].tolist() == [0]
        assert env.current_action_summaries()[1][0] == 2


def test_foundations_games_publish_one_answer_per_native_action() -> None:
    forests = {
        "Forest": 24,
        **dict.fromkeys(
            (
                "Llanowar Elves",
                "Elvish Regrower",
                "Wildheart Invoker",
                "Rampaging Baloths",
                "Overrun",
                "Giant Growth",
                "Bite Down",
                "Beast-Kin Ranger",
                "Mossborn Hydra",
            ),
            4,
        ),
    }
    mountains = {
        "Mountain": 24,
        **dict.fromkeys(
            (
                "Abrade",
                "Goblin Surprise",
                "Goblin Negotiation",
                "Thrill of Possibility",
                "Goblin Oriflamme",
                "Searslicer Goblin",
                "Twinflame Tyrant",
                "Firespitter Whelp",
                "Burst Lightning",
            ),
            4,
        ),
    }
    foundations = Constructed.of_sets(["fdn"])
    assert not foundations.issues(forests) and not foundations.issues(mountains)
    setup = managym.GameSetup(
        [managym.PlayerConfig("green", forests), managym.PlayerConfig("red", mountains)]
    )
    vocabulary = program_vocabulary()
    node_kinds = set(vocabulary.columns)
    assert len(node_kinds) == 4
    edge_kinds = {
        word("variant", f"Edge::{name}")
        for name in ("Answers", "Source", "Affects", "Attached", "Attacks", "Blocks")
    }
    for seed in range(60900, 60920):
        rng = Random(seed)
        env = managym.Env(seed=seed, skip_trivial=False)
        observation, _ = env.reset(setup)
        for _ in range(3000):
            scene = _scene(env)
            nodes = scene.nodes
            assert {node.kind for node in nodes} <= node_kinds
            assert {edge.kind for edge in scene.edges} <= edge_kinds
            assert ask_text(scene)
            offers = offer_edges(scene)
            assert len(offers) == len(observation.action_space.actions)
            for edge in offers:
                assert edge.kind == word("variant", "Edge::Answers")
                assert edge.source == scene.ask.holder
                assert 0 <= edge.target < len(nodes)
                assert edge.span is not None and edge.span.end > edge.span.start
            # Pass through a range of announcements and payments, with a
            # preference for progressing the game over voluntary mana actions.
            actions = observation.action_space.actions
            plays = [
                i
                for i, action in enumerate(actions)
                if action.action_type
                in (
                    managym.ActionEnum.PRIORITY_PLAY_LAND,
                    managym.ActionEnum.PRIORITY_CAST_SPELL,
                )
            ]
            choices = plays or range(len(actions))
            observation, _, terminated, truncated, _ = env.step(rng.choice(choices))
            assert not truncated
            if terminated:
                break
        else:
            raise AssertionError(f"Foundations seed {seed} did not reach game over")
