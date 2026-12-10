"""Frozen on-policy targets shared by the PPO and damped updates.

Credit follows same-viewer trajectories. Independent continuations of one
decision supply a leave-one-out actor baseline (Kool et al., 2019) and a shared critic
target at that decision. Selection and scoring use these detached targets
before any optimizer step.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch import Tensor

from manabot.backends.torch import rl
from manabot.backends.torch.arrays import from_numpy, host_tensor, readback, to_numpy
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.observation import ACTION_TYPE_DIM
from manabot.policy.credit_clock import clock_counter
from manabot.policy.returns import (
    TrajectoryBoundaries,
    categorical_lambda_returns,
    transition_gae,
)
from manabot.training.learning import DampedPolicyLearning, Learning
from manabot.training.rollout.collection import (
    RolloutBatch,
    TrajectorySpan,
    trajectory_boundaries,
)
from manabot.training.rollout.signals import BatchSignals
from manabot.training.updates.bootstrap import bootstrap_predictions
from manabot.training.updates.selection import SourceSelection, select_sources


@dataclass(frozen=True)
class BatchTargets:
    """Detached targets and selection for one collected batch and learning rule."""

    batch: RolloutBatch
    boundaries: TrajectoryBoundaries
    learning: Learning | DampedPolicyLearning
    advantages: Tensor
    value_targets: Tensor
    expected_targets: Tensor
    residuals: Tensor
    positive_weight: np.ndarray
    retained: np.ndarray
    source_selection: tuple[SourceSelection, ...]
    signals: BatchSignals

    @property
    def selected(self) -> np.ndarray:
        """Actor mask in rollout order. Retained indexes keep the selection order."""
        mask = np.zeros(self.batch.actions.shape, bool)
        mask.flat[self.retained] = True
        return mask

    @property
    def empty_filter_reason(self) -> str:
        """Discovery skips EMA too. An ordinary empty actor filter still advances it."""
        return (
            "empty advantage filter"
            if self.positive_weight.any()
            else "zero sample weight"
        )

    def check(
        self, batch: RolloutBatch, learning: Learning | DampedPolicyLearning
    ) -> None:
        if self.batch is not batch or self.learning != learning:
            raise ValueError(
                "precomputed targets require the same rollout batch and learning rule"
            )


def grouped_roots(batch: RolloutBatch) -> list[list[int]]:
    """Root decision rows for each group of same-seat snapshot siblings."""
    ids = batch.branch_group_id
    if ids is None or not (ids >= 0).any():
        return []
    if (
        batch.trajectories is None
        or batch.is_root_decision is None
        or batch.snapshot_id is None
    ):
        raise ValueError(
            "branch groups require explicit trajectories, root markers and snapshot IDs"
        )
    groups: dict[int, list[TrajectorySpan]] = defaultdict(list)
    for span in batch.trajectory_spans:
        group = int(ids[span.start, 0])
        if group >= 0:
            roots = groups[group]
            if batch.is_root_decision[span.start, 0]:
                roots.append(span)
    for group, roots in groups.items():
        if not roots:
            raise ValueError(f"branch group {group} has no root")
        identities = {(int(batch.snapshot_id[s.start, 0]), s.seat) for s in roots}
        if len(identities) != 1 or batch.snapshot_id[roots[0].start, 0] < 0:
            raise ValueError(
                f"branch group {group} roots must share a snapshot ID and seat"
            )
    return [[s.start for s in roots] for roots in groups.values() if len(roots) > 1]


def replace_root_targets(
    roots: list[int],
    boundaries: TrajectoryBoundaries,
    rewards: np.ndarray,
    next_value: np.ndarray,
    gamma: float,
    advantages: np.ndarray,
    targets: np.ndarray,
) -> None:
    """Write RLOO advantages and sibling-mean targets into root rows in place."""
    end_steps = boundaries.last_step[roots, 0]
    if targets.ndim == 3:
        # Each endpoint already holds its one-hot outcome or frozen distribution.
        outcomes = targets[end_steps, 0].astype(np.float64)
        returns = outcomes[:, 2] - outcomes[:, 0]
        targets[roots, 0] = outcomes.mean(axis=0)
    else:
        returns = np.empty(len(roots), np.float64)
        for i, (start, end) in enumerate(zip(roots, end_steps, strict=True)):
            index = boundaries.bootstrap_indexes[end, 0]
            value = 0.0 if index < 0 else float(next_value[index])
            path = rewards[start : end + 1, 0]
            if gamma == 1:
                value += path.sum(dtype=np.float64)
            else:
                for reward in path[::-1]:
                    value = float(reward) + gamma * value
            returns[i] = value
        targets[roots, 0] = returns.mean()
    advantages[roots, 0] = returns - (returns.sum() - returns) / (len(roots) - 1)


def batch_signals(
    batch: RolloutBatch, residuals: np.ndarray, action_values: np.ndarray | None
) -> BatchSignals:
    """Score collection distributions; optional action values align with packed legal offers."""
    residuals = residuals.ravel()
    starts = batch.action_data.offsets[:-1]
    logs = batch.action_data.log_probabilities
    policy_entropy = -np.add.reduceat(np.exp(logs) * logs, starts)
    probabilities = batch.outcome_probabilities
    entropy = None
    if probabilities is not None:
        logs_wdl = np.zeros_like(probabilities)
        np.log(probabilities, out=logs_wdl, where=probabilities > 0)
        entropy = -(probabilities * logs_wdl).sum(axis=-1).ravel()
    spread = None
    if action_values is not None:
        if action_values.shape != logs.shape or not np.isfinite(action_values).all():
            raise ValueError(
                "action_values must be finite and aligned with packed legal offers"
            )
        action_values = action_values.astype(np.float64, copy=False)
        spread = np.maximum.reduceat(action_values, starts) - np.minimum.reduceat(
            action_values, starts
        )
    absolute, positive = np.abs(residuals), np.maximum(residuals, 0)
    for array in (absolute, positive, policy_entropy, entropy, spread):
        if array is not None:
            array.setflags(write=False)
    return BatchSignals(absolute, positive, policy_entropy, entropy, spread)


def compute_batch_targets(
    learner: Learner[ActorCritic | ScenePolicy],
    admitted: AdmittedRollout,
    learning: DampedPolicyLearning | Learning,
    bootstrap_agent: ActorCritic | ScenePolicy | None = None,
    *,
    action_values: np.ndarray | None = None,
) -> BatchTargets:
    """Freeze actor/critic targets and scoring signals before learning on this rollout."""
    device = learner.device
    batch = admitted.batch
    policy_counter = value_counter = selection_counter = None
    strata = None
    selection_lambda = None
    if isinstance(learning, Learning):
        gamma, fraction = learning.gamma, learning.retained_fraction
    else:
        gamma, fraction = 1.0, 1 - learning.advantage_quantile
        clocks = {
            learning.policy_lambda_clock,
            learning.value_lambda_clock,
            learning.selection_lambda_clock,
        }
        action_types = None
        if learning.filter_stratify == "action_type" or "non-pass" in clocks:
            action_types = batch.selected_action_types(ACTION_TYPE_DIM)
        if learning.filter_stratify == "action_type":
            strata = action_types
        counters = {
            clock: clock_counter(clock, batch.clock_readings, action_types)
            for clock in clocks
            if clock is not None
        }
        policy_counter = counters[learning.policy_lambda_clock]
        value_counter = counters[learning.value_lambda_clock]
        if learning.selection_lambda_clock is not None and (
            learning.selection_lambda_clock != learning.policy_lambda_clock
            or learning.selection_lambda != learning.policy_lambda
        ):
            selection_counter = counters[learning.selection_lambda_clock]
            selection_lambda = learning.selection_lambda
    boundaries = trajectory_boundaries(batch)
    with torch.no_grad():
        rl.require_finite(
            "nonfinite_collection_values", values=host_tensor(batch.values)
        )
        rl.require_finite("nonfinite_rewards", rewards=host_tensor(batch.rewards))
        categorical = (
            isinstance(learning, DampedPolicyLearning)
            and learner.agent.config.value_kind == "categorical_wdl"
        )
        width = 3 if categorical else 1
        if boundaries.cuts.any():
            raw = bootstrap_predictions(
                learner, admitted, bootstrap_agent or learner.agent
            )
        else:
            raw = torch.empty((0, width), dtype=torch.float32, device=device)
        rl.require_finite("nonfinite_bootstrap", values=raw)
        if raw.shape[-1] != width:
            raise ValueError("bootstrap critic width differs from the learning rule")

        def gae(
            lam: float, counter: np.ndarray | None
        ) -> tuple[np.ndarray, np.ndarray]:
            return transition_gae(
                batch.rewards, batch.values, boundaries, next_value, gamma, lam, counter
            )

        def scalar_returns(lam: float) -> np.ndarray:
            return gae(lam, counter=value_counter)[1]

        if categorical:
            outcomes = batch.outcome_probabilities
            if outcomes is None:
                raise ValueError(
                    "categorical update requires collection outcome probabilities"
                )
            if not np.allclose(
                batch.values, outcomes[..., 2] - outcomes[..., 0], atol=1e-5
            ):
                raise ValueError(
                    "saved value differs from collection outcome probabilities"
                )
            probabilities = rl.outcome_probabilities(raw)
            bootstrap, next_value = readback(
                probabilities, rl.expected_outcome(probabilities)
            )
            value_returns = partial(
                categorical_lambda_returns,
                outcomes,
                batch.rewards,
                boundaries,
                bootstrap,
                counter=value_counter,
            )
        else:
            next_value = to_numpy(raw.squeeze(-1))
            value_returns = scalar_returns

        host_targets = value_returns(learning.value_lambda)
        if (
            isinstance(learning, DampedPolicyLearning)
            and learning.snapshot_value_lambda is not None
            and learning.snapshot_value_lambda != learning.value_lambda
            and batch.episode_source is not None
        ):
            snapshot = batch.episode_source == 1
            if snapshot.any():
                np.copyto(
                    host_targets,
                    value_returns(learning.snapshot_value_lambda),
                    where=snapshot[..., None] if categorical else snapshot,
                )
        host_advantages, _ = gae(learning.policy_lambda, counter=policy_counter)
        selection_advantages = None
        if selection_lambda is not None:
            selection_advantages, _ = gae(selection_lambda, counter=selection_counter)
        for roots in grouped_roots(batch):
            replace_root_targets(
                roots,
                boundaries,
                batch.rewards,
                next_value,
                gamma,
                host_advantages,
                host_targets,
            )
            if selection_advantages is not None:
                # Both traces rank grouped roots by the same leave-one-out return.
                selection_advantages[roots] = host_advantages[roots]
        advantages = from_numpy(host_advantages, device)
        value_targets = from_numpy(host_targets, device)
        rl.require_finite("nonfinite_advantages", advantages=advantages)
        ranking = advantages
        if selection_advantages is not None:
            ranking = from_numpy(selection_advantages, device)
            rl.require_finite("nonfinite_selection_advantages", advantages=ranking)
        rl.require_finite("nonfinite_value_targets", targets=value_targets)
        expected = rl.expected_outcome(value_targets) if categorical else value_targets
        residuals = expected - from_numpy(batch.values, device)
        positive = (
            np.ones(batch.actions.shape, bool)
            if batch.sample_weight is None
            else batch.sample_weight > 0
        )
        eligible = positive
        if learning.root_actor_weight == 0 and batch.is_root_decision is not None:
            eligible = positive & ~batch.is_root_decision
        retained, sources = select_sources(
            ranking,
            eligible,
            batch.episode_source,
            learning.filter_kind,
            fraction,
            learning.min_advantage,
            action_types=strata,
        )
        return BatchTargets(
            batch=batch,
            boundaries=boundaries,
            learning=learning.model_copy(deep=True),
            advantages=advantages,
            value_targets=value_targets,
            expected_targets=expected,
            residuals=residuals,
            positive_weight=positive,
            retained=retained,
            source_selection=sources,
            signals=batch_signals(batch, to_numpy(residuals), action_values),
        )
