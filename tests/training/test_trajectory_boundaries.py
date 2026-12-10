"""Seat boundaries preserve decision credit and optimizer row order."""

from collections.abc import Iterator
import math
from typing import Literal
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    ObservationConfig,
    RewardConfig,
)
from manabot.policy import returns
from manabot.policy.prepare import Prepared
from manabot.training.learning import DampedPolicyLearning, Learning
from manabot.training.rollout.actions import ActionRows
from manabot.training.rollout.collection import (
    RolloutBatch,
    close_collector,
    collect,
    open_collector,
)
from manabot.training.rollout.snapshot_vector import SnapshotBranch
from manabot.training.updates import damped_policy, ppo
from manabot.training.updates.targets import (
    BatchTargets,
    compute_batch_targets,
    grouped_roots,
)
from manabot.verify.games import INTERACTIVE_DECK
from tests.training.test_snapshot_rollouts import replay_root
from tests.training.test_two_seat_learning import ScriptedGames

Layout = Literal["complete", "one-seat-quota", "two-seat-quota", "snapshot"]
Rule = Literal["ppo", "damped-scalar", "damped-wdl"]


@pytest.fixture(autouse=True)
def bounded_torch() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            yield
    finally:
        torch.set_num_threads(threads)


def collect_case(layout: Layout, rule: Rule) -> tuple[ActorCritic, RolloutBatch]:
    space = ObservationSpace(ObservationConfig(max_actions=64))
    agent = ActorCritic(
        space,
        ModelConfig(
            attention_on=False,
            hidden_dim=8,
            value_kind="categorical_wdl" if rule == "damped-wdl" else "scalar",
        ),
    )
    starts = None
    if layout == "snapshot":
        recipe, _ = replay_root(space)
        match = Match(recipe.match)
        starts = [
            SnapshotBranch(7, recipe, horizon=h, branch_group_id=9, branch_index=i)
            for i, h in enumerate((3, 1))
        ]
    elif layout == "two-seat-quota":
        match = Match(
            MatchConfig(
                hero="hero",
                villain="villain",
                hero_deck=INTERACTIVE_DECK,
                villain_deck=INTERACTIVE_DECK,
            )
        )
    else:
        match = Match()
    collector = open_collector(
        space,
        match,
        Reward(RewardConfig()),
        num_envs=4 if layout == "two-seat-quota" else 2,
        seed=17,
        opponent_mode="self",
        learning_seats="one" if layout == "one-seat-quota" else "both",
        batch_closure="exact-quota" if layout.endswith("quota") else "complete-games",
        snapshots=layout == "snapshot",
        numerics=CollectionSession(device="cpu", seed=0),
    )
    try:
        if layout in ("complete", "one-seat-quota"):
            collector._env = ScriptedGames(collector)
        decisions = {
            "complete": 1,
            "one-seat-quota": 4,
            "two-seat-quota": 8,
            "snapshot": 1,
        }
        return agent, collect(
            collector, agent, decisions[layout], snapshot_starts=starts
        )
    finally:
        close_collector(collector)


def learning_rule(rule: Rule) -> Learning | DampedPolicyLearning:
    if rule == "ppo":
        return Learning(gamma=0.75, epochs=1, minibatches=2, retained_fraction=0.75)
    return DampedPolicyLearning(
        gradient="damped_policy",
        policy_lambda_clock="own-turn",
        value_lambda_clock="phase-segment",
        selection_lambda=0.25,
        selection_lambda_clock="non-pass",
        advantage_quantile=0.25,
        min_advantage=0,
        minibatch_rows=3,
    )


@pytest.mark.parametrize(
    ("terminals", "indexes", "error"),
    [
        ([], [], "nonempty boolean"),
        ([[1]], [[-1]], "nonempty boolean"),
        ([[True]], [-1], "shaped like terminals"),
        ([[True]], [[-1.0]], "signed integers"),
        ([[True]], [[-2]], "signed integers"),
        ([[True]], [[0]], "terminal or a bootstrap cut"),
        ([[False]], [[-1]], "terminal or a bootstrap cut"),
    ],
)
def test_reject_invalid_boundaries(
    terminals: list[list[bool | int]],
    indexes: list[int] | list[list[int | float]],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        returns.TrajectoryBoundaries(np.array(terminals), np.array(indexes))


@pytest.mark.parametrize("rule", ["ppo", "damped-scalar", "damped-wdl"])
def test_packing_preserves_credit_for_the_same_decisions(rule: Rule) -> None:
    agent, rect = collect_case("one-seat-quota", rule)
    packed = rect.as_trajectories()
    learner = Learner(agent, "cpu", minibatch_rows=2, bootstrap_rows=2)
    learning = learning_rule(rule)
    original = compute_batch_targets(learner, AdmittedRollout(agent, rect), learning)
    regrouped = compute_batch_targets(learner, AdmittedRollout(agent, packed), learning)
    order = np.arange(rect.actions.size).reshape(rect.actions.shape).T.ravel()
    distances = original.boundaries.terminal_distances()
    np.testing.assert_array_equal(distances, [[2, 1], [1, 0], [0, 1], [-1, 0]])
    np.testing.assert_array_equal(
        regrouped.boundaries.terminal_distances().ravel(), distances.ravel()[order]
    )
    assert original.boundaries.bootstrapped_tail_fraction == 0.25
    assert regrouped.boundaries.bootstrapped_tail_fraction == 0.25
    np.testing.assert_array_equal(
        regrouped.selected.ravel(), original.selected.ravel()[order]
    )
    for name in ("advantages", "value_targets", "residuals"):
        expected = getattr(original, name).flatten(0, 1)[order]
        actual = getattr(regrouped, name).flatten(0, 1)
        # Compaction can change the batch width of the critic forward on CPU.
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    "layout", ["complete", "one-seat-quota", "two-seat-quota", "snapshot"]
)
@pytest.mark.parametrize("rule", ["ppo", "damped-scalar", "damped-wdl"])
def test_credit_drives_the_update_in_rollout_order(layout: Layout, rule: Rule) -> None:
    agent, batch = collect_case(layout, rule)
    if layout == "complete":
        assert batch.bootstrapped_tail_fraction() == 0
    elif layout == "one-seat-quota":
        assert batch.bootstrapped_tail_fraction() == 0.25
    elif layout == "two-seat-quota":
        assert {
            s.seat for s in batch.trajectory_spans if s.bootstrap_index is not None
        } == {0, 1}
    learner = Learner(agent, "cpu", minibatch_rows=2, bootstrap_rows=2)
    learning = learning_rule(rule)
    rng = np.random.default_rng(54)
    reference_rng = np.random.default_rng(54)
    minibatches: list[list[int]] = []
    bootstrap_chunks: list[int] = []
    used_targets: list[BatchTargets] = []
    prepare_rows = AdmittedRollout.prepare_rows
    next_observations = AdmittedRollout.next_observations

    def record_rows(
        admitted: AdmittedRollout, indexes: np.ndarray
    ) -> tuple[Prepared[np.ndarray], ActionRows]:
        minibatches.append(indexes.tolist())
        return prepare_rows(admitted, indexes)

    def record_bootstrap(
        admitted: AdmittedRollout, device: torch.device, size: int
    ) -> Iterator[Prepared[torch.Tensor]]:
        for obs in next_observations(admitted, device, size):
            bootstrap_chunks.append(len(obs.legal))
            yield obs

    def record_targets(
        learner: Learner,
        admitted: AdmittedRollout,
        learning: Learning | DampedPolicyLearning,
        bootstrap_agent: ActorCritic | None,
    ) -> BatchTargets:
        targets = compute_batch_targets(learner, admitted, learning, bootstrap_agent)
        used_targets.append(targets)
        return targets

    updates = ppo if isinstance(learning, Learning) else damped_policy
    with (
        patch.object(AdmittedRollout, "prepare_rows", record_rows),
        patch.object(AdmittedRollout, "next_observations", record_bootstrap),
        patch.object(updates, "compute_batch_targets", record_targets),
    ):
        if isinstance(learning, Learning):
            result = ppo.update_iteration(learner, batch, learning, 0, rng)
        else:
            result = damped_policy.update_damped_iteration(learner, batch, learning, 1)
    (targets,) = used_targets
    if layout == "snapshot":
        (roots,) = grouped_roots(batch)
        assert len(roots) == 2
        ends = targets.boundaries.last_step[roots, 0]
        assert targets.boundaries.cuts[ends, 0].all()
    retained = targets.retained
    assert 0 < result["retained"] <= batch.actions.size
    assert result["optimizer_exposures"] == result["retained"]
    assert result["bootstrapped_tail_fraction"] == batch.bootstrapped_tail_fraction()
    groups = result["selection_groups"]
    assert sum(g["rows"] for g in groups) == batch.actions.size
    assert sum(g["retained"] for g in groups) == len(retained)
    censored = sum(g["rows"] for g in groups if g["terminal_distance"] == "censored")
    assert censored == (targets.boundaries.terminal_distances() < 0).sum()
    if layout == "complete":
        assert bootstrap_chunks == []
    else:
        assert bootstrap_chunks == [
            min(2, len(batch.next_done) - i) for i in range(0, len(batch.next_done), 2)
        ]
    if isinstance(learning, Learning):
        order = retained[reference_rng.permutation(len(retained))]
        width = math.ceil(len(order) / learning.minibatches)
    else:
        order = np.sort(retained)
        width = 3
    assert minibatches == [
        order[i : i + width].tolist() for i in range(0, len(order), width)
    ]
    assert rng.bit_generator.state == reference_rng.bit_generator.state
    assert result["numerical"]["optimizer_steps"] == len(minibatches)
    assert learner.optimizer.state
