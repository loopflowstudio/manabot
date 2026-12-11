"""Compare native batched mirror backups with scalar play from the same world."""

import numpy as np
import pytest

from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ObservationSpace
from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneSpace
from manabot.sim.search.mirror_tree import Leaf, Node, back_up, mirror_tree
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


def test_opponent_reach_weights_one_policy_for_both_hands() -> None:
    prior = np.array([0.5, 0.5])
    nodes = [
        Node(0, 0, prior, [2, 3], reach=0.75),
        Node(0, 0, prior, [3, 2], reach=0.25),
        Node(1, None, None),
        Node(-1, None, None),
    ]
    shared = regularized_update(prior, np.array([0.5, -0.5]), prior, alpha=0.02, beta=1)
    back_up(nodes, [0, 1], 0, 0.02, 1)
    np.testing.assert_allclose(
        [nodes[0].value, nodes[1].value], [shared[0] - shared[1], shared[1] - shared[0]]
    )


def test_hidden_worlds_share_hero_choices_and_tail_cutoffs(
    interactive_player_configs: managym.GameSetup,
) -> None:
    env = managym.Env(seed=5, skip_trivial=True)
    obs, _ = env.reset(interactive_player_configs)
    viewer = obs.agent.player_index
    root = env.snapshot()
    worlds = [
        root.restore(managym.RestoreOptions.determinize(viewer, seed)).snapshot()
        for seed in (17, 23)
    ]
    prior = weights(len(obs.action_space.actions))
    batches: list[int] = []

    def finish(leaves: list[Leaf]) -> list[float]:
        batches.append(len(leaves))
        # Deliberately disagree with the cutoff critic and alternate signs by chooser.
        return [
            0.75 if leaf.snapshot.acting_player == viewer else -0.75 for leaf in leaves
        ]

    space = ObservationSpace()
    mode = space.layout.arrays["relations"]["columns"]["mode"]["index"]

    def opening_policy(
        batch: managym.ObservationBatch,
    ) -> tuple[list[FloatArray], np.ndarray]:
        priors, values = evaluate(batch)
        relations = ObservationSelection.from_batch(space, batch).project("relations")
        # The opponent's public mulligan count changes the hero's prior
        # even when the hero has the same board and bottom-card offers.
        for p, frames in zip(priors, relations, strict=True):
            p[0] *= 1 + frames[:, mode].sum()
            p /= p.sum()
        return priors, values

    tree = mirror_tree(
        worlds,
        prior,
        space.layout,
        opening_policy,
        lambda p: p,
        depth=3,
        budget=None,
        seed=7,
        restore=managym.RestoreOptions.exact(),
        skip_trivial=True,
        include_own=False,
        check=lambda: None,
        pool_hero=True,
        leaf_values=finish,
    )
    assert len(batches) == 1 and batches[0] > len(worlds)
    assert tree.shared_sets > 0
    assert tree.effective_worlds and max(tree.effective_worlds) <= 2 + 1e-9
    np.testing.assert_allclose(tree.action_values, np.full_like(prior, 0.75))


@pytest.mark.parametrize("policy_input", ["v11", "scene"])
@pytest.mark.parametrize("action_overflow", ["error", "first-legal"])
def test_pooled_hero_tolerates_batch_rounding_of_one_input(
    interactive_player_configs: managym.GameSetup,
    action_overflow: str,
    policy_input: str,
) -> None:
    env = managym.Env(seed=5, skip_trivial=True)
    obs, _ = env.reset(interactive_player_configs)
    viewer = obs.agent.player_index
    root = env.snapshot()
    worlds = [
        root.restore(managym.RestoreOptions.determinize(viewer, seed)).snapshot()
        for seed in (17, 23)
    ]

    def rounded(batch: managym.ObservationBatch) -> tuple[list[FloatArray], np.ndarray]:
        # A CUDA forward can round identical rows differently by batch position.
        priors, values = evaluate(batch)
        for row, p in enumerate(priors):
            p[0] += 1e-4 * row
            p /= p.sum()
        return priors, values

    layout: managym.ObservationLayout | SceneSpace
    if policy_input == "scene":
        settings = (
            DecisionSettings(max_actions=2, action_overflow="first-legal")
            if action_overflow == "first-legal"
            else DecisionSettings()
        )
        layout, capacity = SceneSpace(settings), settings.max_actions
    else:
        layout = (
            managym.ObservationLayout(limits=managym.ObservationLimits(actions=2))
            if action_overflow == "first-legal"
            else ObservationSpace().layout
        )
        capacity = layout.limits.actions
    count = min(len(obs.action_space.actions), capacity)
    tree = mirror_tree(
        worlds,
        weights(count),
        layout,
        rounded,
        lambda p: p,
        depth=3,
        budget=None,
        seed=7,
        restore=managym.RestoreOptions.exact(),
        skip_trivial=True,
        include_own=False,
        check=lambda: None,
        action_overflow=action_overflow,
        pool_hero=True,
    )
    assert tree.shared_sets > 0
    assert tree.max_shared_prior_delta > 0
    assert (tree.truncated_decisions > 0) == (action_overflow == "first-legal")
