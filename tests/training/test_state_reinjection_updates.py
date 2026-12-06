"""Restart supervision changes critic targets and coverage without changing actor credit."""

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
import torch
from torch import Tensor

from manabot.backends.torch import runtime
from manabot.backends.torch.learner import Learner
from manabot.policy.prepare import Prepared
from manabot.policy.returns import TrajectoryBoundaries
from manabot.training.learning import DampedPolicyLearning, Kickstart
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.update_metrics import metric_row
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.selection import fresh_critic_brier
from tests.training.test_snapshot_rollouts import (
    small_agent,
    terminal_siblings,
    three_choices,
    torch_targets,
)


@pytest.fixture(autouse=True)
def bounded_torch() -> Iterator[None]:
    with runtime.scoped(1, "float32", "cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
def test_only_snapshot_value_targets_use_the_override(
    kind: Literal["scalar", "categorical_wdl"],
) -> None:
    agent = small_agent(kind=kind)
    batch = terminal_siblings(agent)
    sources = np.array([1] * 6 + [0] * 2 + [1] * 3 + [0], np.int8)[:, None]
    batch = replace(
        batch,
        branch_group_id=None,
        episode_source=sources,
        values=np.zeros_like(batch.values),
        outcome_probabilities=(
            np.broadcast_to(
                np.array([0.25, 0.5, 0.25], np.float32), (*sources.shape, 3)
            )
            if kind == "categorical_wdl"
            else None
        ),
    )
    learner = Learner(agent, "cpu", minibatch_rows=12)
    rule = DampedPolicyLearning(gradient="damped_policy")
    baseline = torch_targets(learner, batch, rule)
    targets = torch_targets(
        learner, batch, rule.model_copy(update={"snapshot_value_lambda": 1.0})
    )
    snapshot = sources[:, 0] == 1
    fresh = ~snapshot
    np.testing.assert_array_equal(targets.retained, baseline.retained)
    torch.testing.assert_close(targets.advantages, baseline.advantages, rtol=0, atol=0)
    torch.testing.assert_close(
        targets.value_targets[fresh], baseline.value_targets[fresh], rtol=0, atol=0
    )
    torch.testing.assert_close(
        targets.expected_targets[:, 0],
        torch.tensor([1, 1, 0, 0, -1, -1, 0.8, 1, -1, 0, 1, -1]),
    )
    if kind == "categorical_wdl":
        torch.testing.assert_close(
            targets.value_targets[snapshot, 0],
            torch.eye(3)[torch.tensor([2, 2, 1, 1, 0, 0, 0, 1, 2])],
        )
        torch.testing.assert_close(
            targets.value_targets[6, 0], torch.tensor([0.05, 0.1, 0.85])
        )


@pytest.mark.parametrize("kind", ["scalar", "categorical_wdl"])
def test_full_snapshot_trace_still_bootstraps_an_unfinished_game(
    kind: Literal["scalar", "categorical_wdl"],
) -> None:
    agent = small_agent(kind=kind)
    batch, raw_tails = three_choices(agent)
    learner = Learner(agent, "cpu", minibatch_rows=3)
    rule = DampedPolicyLearning(
        gradient="damped_policy", snapshot_value_lambda=1.0, value_lambda=0.0
    )
    targets = torch_targets(learner, batch, rule)
    expected = raw_tails[[0, 0, 1]]
    if kind == "categorical_wdl":
        expected = expected.softmax(dim=-1)
    else:
        expected = expected.flatten()
    torch.testing.assert_close(targets.value_targets[:, 0], expected)


def test_unanimous_snapshot_groups_train_critic_even_with_empty_actor_filter() -> None:
    agent = small_agent(kind="categorical_wdl")
    batch = terminal_siblings(agent)
    rewards = np.zeros_like(batch.rewards)
    rewards[1:8:2] = 1
    rewards[8:] = -1
    values = np.repeat([0.75, -0.75], [8, 4]).astype(np.float32)[:, None]
    outcomes = np.empty((*values.shape, 3), np.float32)
    outcomes[:8] = [0, 0.25, 0.75]
    outcomes[8:] = [0.75, 0.25, 0]
    weights = np.ones_like(values)
    weights[1] = 0
    batch = replace(
        batch,
        rewards=rewards,
        values=values,
        outcome_probabilities=outcomes,
        sample_weight=weights,
        branch_group_id=np.full(values.shape, 9, np.int64),
    )
    filtered = DampedPolicyLearning(gradient="damped_policy", min_advantage=0.3)
    all_snapshots = filtered.model_copy(update={"snapshot_critic_scope": "all"})
    learner = Learner(agent, "cpu", minibatch_rows=12)
    targets = torch_targets(learner, batch, all_snapshots)
    torch.testing.assert_close(targets.advantages[:8:2], torch.zeros(4, 1))
    control = update_damped_iteration(learner, batch, filtered, 1)
    assert control["skipped"] == "empty advantage filter"
    assert control["source_selection"]["snapshot"]["critic_rows"] == 0

    # Grouped roots have zero actor advantage but nonzero critic error.
    initial_value_head = agent.value_head[-1].weight.detach().clone()
    result = update_damped_iteration(learner, batch, all_snapshots, 1, targets=targets)
    metrics = metric_row(result)
    assert metrics["actor_exposures"] == 0
    assert metrics["critic_exposures"] == 11
    assert metrics["source_selection/snapshot/eligible"] == 11
    assert metrics["source_selection/snapshot/retained"] == 0
    assert metrics["source_selection/snapshot/critic_rows"] == 11
    assert metrics["numerical/optimizer_steps"] == 1
    assert not torch.equal(agent.value_head[-1].weight, initial_value_head)
    assert not any(key.startswith("fresh_critic_brier/") for key in metrics)


def test_policy_only_teacher_skips_critic_only_restart_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = small_agent()
    restart, _ = three_choices(agent, terminal=True)
    fresh = replace(
        restart,
        rewards=np.array([[0], [1], [0]], np.float32),
        values=np.zeros_like(restart.values),
        episode_source=np.zeros_like(restart.episode_source),
        is_root_decision=np.zeros_like(restart.is_root_decision),
        branch_group_id=np.full_like(restart.branch_group_id, -1),
        snapshot_id=np.full_like(restart.snapshot_id, -1),
        sample_weight=np.ones_like(restart.sample_weight),
    )
    restart = replace(
        restart,
        rewards=np.zeros_like(restart.rewards),
        values=np.zeros_like(restart.values),
    )
    batch = RolloutBatch.concatenate([restart, fresh])
    learner = Learner(agent, "cpu", minibatch_rows=6, execution_rows=2)
    teacher = deepcopy(agent)
    forward = teacher.forward_distribution
    forwarded = []

    def record(obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
        forwarded.append(obs.batch)
        return forward(obs)

    monkeypatch.setattr(teacher, "forward_distribution", record)
    rule = DampedPolicyLearning(
        gradient="damped_policy",
        snapshot_critic_scope="all",
        min_advantage=0.8,
        kickstart=Kickstart(policy_weight=0.2, fade_updates=10),
    )
    row = metric_row(update_damped_iteration(learner, batch, rule, 1, teacher=teacher))
    assert forwarded == [1]
    assert row["actor_exposures"] == row["source_selection/fresh/critic_rows"] == 1
    assert row["source_selection/snapshot/critic_rows"] == 3
    assert row["fresh_critic_brier/overall"] == pytest.approx(0.125)
    assert row["fresh_critic_brier/decile_0"] == pytest.approx(0.125)
    assert row["fresh_critic_brier/decile_9"] == pytest.approx(0.25)
    assert "fresh_critic_brier/decile_5" not in row


def test_fresh_brier_weights_unequal_games_and_ignores_restarts_and_cuts() -> None:
    # 21 decisions winning (first one correct, all others wrong), 2 drawing,
    # then a terminal restart and a fresh cut that must not affect any bin.
    values = np.array([5] + [-1] * 20 + [1, 1, -1, -1, 1, 1], np.float32)[:, None]
    rewards = np.zeros_like(values)
    rewards[[20, 24]] = 1
    terminals = np.zeros_like(values, dtype=bool)
    terminals[[20, 22, 24]] = True
    cuts = np.full(values.shape, -1, np.intp)
    cuts[-1] = 0
    sources = np.zeros(values.shape, np.int8)
    sources[23:25] = 1
    boundaries = TrajectoryBoundaries(terminals, cuts)
    result = fresh_critic_brier(values, rewards, boundaries, sources)
    assert result is not None
    assert result["overall"] == pytest.approx((20 / 21 + 0.25) / 2)
    assert result["decile_0"] == pytest.approx((0.5 + 0.25) / 2)
    assert result["decile_5"] == pytest.approx(1)
    assert result["decile_9"] == pytest.approx((1 + 0.25) / 2)
    sources[:25] = 1
    assert fresh_critic_brier(values, rewards, boundaries, sources) is None
