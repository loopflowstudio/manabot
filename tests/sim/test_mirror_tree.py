"""Compare native batched mirror backups with scalar play from the same world."""

import numpy as np
import pytest

from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.search import FloatArray, regularized_update


def weights(count: int) -> FloatArray:
    p = np.arange(1, count + 1, dtype=np.float64)
    return p / p.sum()


def evaluate(batch: managym.ObservationBatch) -> tuple[list[FloatArray], np.ndarray]:
    counts = batch.action_counts
    return [weights(n) for n in counts], np.tanh(np.array(counts) / 5)


@pytest.mark.parametrize("prune", [False, True])
def test_mirror_backup_matches_scalar_game(
    interactive_player_configs: managym.GameSetup, prune: bool
) -> None:
    env = managym.Env(seed=5, skip_trivial=True)
    obs, _ = env.reset(interactive_player_configs)
    viewer = obs.agent.player_index
    prior = weights(len(obs.action_space.actions))

    def interior(p: FloatArray) -> FloatArray:
        if prune:
            return np.eye(1, len(p), k=int(p.argmax())).ravel()
        return p

    def value(branch: managym.Env, action: int, remaining: int) -> float:
        child = branch.clone_env()
        observation, _, done, cut, _ = child.step(action)
        assert not cut
        if done:
            winner = child.winner_index()
            return 0 if winner is None else (1 if winner == viewer else -1)
        sign = 1 if observation.agent.player_index == viewer else -1
        n = len(observation.action_space.actions)
        if remaining == 1:
            return sign * float(np.tanh(n / 5))
        p = interior(weights(n))
        q = np.array([sign * value(child, i, remaining - 1) for i in range(n)])
        target = regularized_update(p, q, np.full(n, 1 / n), alpha=0.02, beta=1)
        return sign * float(target @ q)

    expected = np.array([value(env, i, 3) for i in range(len(prior))])
    tree = mirror_tree(
        [env.snapshot()],
        prior,
        managym.ObservationLayout(),
        evaluate,
        interior,
        budget=10000,
        depth=3,
        seed=3,
        skip_trivial=True,
        include_own=False,
        restore=managym.RestoreOptions.exact(enable_decision_memory=False),
        check=lambda: None,
    )
    np.testing.assert_allclose(tree.action_values, expected)
    np.testing.assert_allclose(
        tree.policy,
        regularized_update(
            prior, expected, np.full_like(prior, 1 / len(prior)), alpha=0.02, beta=1
        ),
    )
    assert tree.mean_leaf_ply == tree.deepest_ply == 3
    assert tree.commands >= len(prior) * 3
