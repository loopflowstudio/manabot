"""Exercise Scene through native self-play, rollout admission and Adam."""

import numpy as np
import torch

from experiments import tla_frontier
from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.loops.self_play import root_match
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.updates.damped_policy import update_damped_iteration


def test_scene_trains_on_complete_tla_games() -> None:
    settings = tla_frontier.settings(
        tla_frontier.FrontierConfig(
            size=tla_frontier.SMALL, device="cpu", streams=2, workers=2, updates=1
        )
    )
    with TorchBackend().runtime.scoped(1, settings.precision, "cpu"):
        torch.manual_seed(40902)
        agent = ScenePolicy(
            settings.model.hidden_dim,
            settings.model.num_attention_heads,
            depth=settings.model.attention_layers,
            identity_dropout=0,
        )
        learner = Learner(agent, "cpu", minibatch_rows=32, execution_rows=16)
        numerics = CollectionSession(device="cpu", seed=50902)
        collector = open_collector(
            SceneSpace(settings.observation),
            Match(root_match(settings)),
            Reward(RewardConfig()),
            num_envs=settings.streams,
            execution_rows=1,
            seed=50902,
            opponent_mode="self",
            deck_source=settings.deck_source,
            workers=settings.workers,
            numerics=numerics,
        )
        try:
            batch = collect(collector, agent, settings.transitions)
            assert collector.stats.games >= settings.streams
        finally:
            close_collector(collector)
        rows = batch.observation_selection
        assert isinstance(rows, SceneRows)
        assert batch.trajectories is not None
        assert {span.seat for span in batch.trajectories} == {0, 1}
        assert not len(batch.next_done)
        for span in batch.trajectories:
            assert batch.dones[span.stop - 1, 0]
            assert all(
                scene.viewer == span.seat
                for scene in rows.scenes[span.start : span.stop]
            )
        np.testing.assert_array_equal(batch.rewards[~batch.dones], 0)
        np.testing.assert_array_equal(
            rows.action_counts, batch.action_data.legal_counts
        )
        assert all(
            np.count_nonzero(scene.edges["offered"] == action) == 1
            for scene, action in zip(rows.scenes, batch.actions.ravel(), strict=True)
        )
        before = learner.agent.value.weight.detach().clone()
        result = update_damped_iteration(
            TorchBackend(), learner, batch, tla_frontier.learning(tla_frontier.SMALL), 1
        )
        assert result["numerical"]["optimizer_steps"] > 0
        assert learner.agent.value.weight.isfinite().all()
        assert not torch.equal(learner.agent.value.weight, before)
