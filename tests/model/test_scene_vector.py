"""Score live Scene rows and replay the selected offers through native slots."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.failures import CaptureScope, RecordedVectorEnv, capture_scope
from manabot.env.observation import step_buffers
from manabot.infra.config import ObservationConfig
import managym
from managym._managym import _scene
from managym.recording import GameRecord


@torch.no_grad()
def test_scene_vector_scores_masked_slots_and_replays_native_actions() -> None:
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
            managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
        ]
    )
    buffers = step_buffers(2)
    config = ObservationConfig(max_actions=64, action_overflow="first-legal")
    policy = ScenePolicy(32, 4, depth=1).eval()
    with closing(RecordedVectorEnv(num_envs=2, seed=609, threads=2)) as env:
        env.set_scene_outcomes(buffers, config)
        env.reset_all_into_buffers(setup)
        with pytest.raises(ValueError, match="no registered observation layout"):
            env.observation_rows()

        scalars = [managym.Env(seed=seed) for seed in env.current_game_seeds()]
        for scalar in scalars:
            scalar.reset(setup)
        reversed_rows = env.scene_rows(np.array([1, 0, 1]), config)
        assert reversed_rows[0].batch is reversed_rows[1].batch
        assert reversed_rows[0].bounds == reversed_rows[2].bounds
        assert (
            reversed_rows[0].bounds["node_start"]
            > reversed_rows[1].bounds["node_start"]
        )
        for mask in ([True, True], [False, True], [True, False]):
            slots = np.flatnonzero(mask)
            scenes = env.scene_rows(slots, config)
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
                assert scene.prompt_kind == expected.prompt_kind
                torch.testing.assert_close(
                    (logits, value), policy(policy.prepare(expected))
                )
                native = scalar.observation_for_player(
                    scene.viewer
                ).action_space.actions
                assert scene.offers["metadata"][:, 0].tolist() == [
                    int(a.action_type) for a in native
                ]
                action = int(scene.offers[int(logits.argmax())]["action"])
                actions[slot] = action
                scalar.step(action)
            env.step_isolated_into_buffers(actions, mask)
            assert env.state_digests() == [scalar.state_digest() for scalar in scalars]
            for slot in slots:
                assert env.game_inputs(int(slot)).actions[-1] == actions[slot]

        env.load_slots_into_buffers([managym.SlotLoad.fresh(1)], isolated=True)
        assert env.current_game_seeds() == [609, 612]
        (reopened,) = env.scene_rows(np.array([1]), config)
        fresh = managym.Env(seed=612)
        fresh.reset(setup)
        assert reopened.prompt_kind == _scene(fresh).prompt_kind
        assert env.state_digests()[1] == fresh.state_digest()


def test_scene_vector_capacity_retains_the_exact_opening(tmp_path: Path) -> None:
    setup = managym.GameSetup(
        [managym.PlayerConfig(seat, {"Island": 24}) for seat in ("p0", "p1")]
    )
    scope = CaptureScope(tmp_path)
    strict = ObservationConfig(max_actions=1)
    with capture_scope(scope), closing(RecordedVectorEnv(num_envs=2, seed=609)) as env:
        env.set_scene_outcomes(step_buffers(2), strict)
        env.reset_all_into_buffers(setup)
        slots = np.array([1])
        with pytest.raises(managym.ObservationCapacity):
            env.scene_rows(slots, strict)
        (receipt,) = scope.paths
        record = GameRecord.model_validate_json(receipt.read_bytes())
        (game,) = record.games
        assert game.seed == 610
        assert game.actions == []
        assert game.frame == env.semantic_decision_frames_json([False, True])[1]

        prefix = strict.model_copy(update={"action_overflow": "first-legal"})
        (scene,) = env.scene_rows(slots, prefix)
        assert scene.offers["action"].tolist() == [0]
        assert env.current_action_summaries()[1][0] == 2
