"""The PPO update rule: the control the damped rule is measured against.

`update_iteration` is PPO (Schulman et al. 2017) over complete-game GAE:
shuffled minibatches, advantage filtering and normalization, a scalar value
target and optional reference and collection KL penalties. The damped update
shares its rollout admission, selection and diagnostics.
"""

from __future__ import annotations

from functools import partial
import math

import numpy as np
import torch

from manabot.backends.torch import rl, rollout
from manabot.backends.torch.arrays import from_numpy, to_numpy
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.observation import ACTION_TYPE_DIM
from manabot.policy.prepare import reference_distribution
from manabot.training.learning import Learning
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.updates.cohort_telemetry import (
    CohortSums,
    add_cohort_rows,
    cohort_diagnostics,
)
from manabot.training.updates.decision_weights import (
    actor_term,
    batch_weights,
    critic_term,
    logical_weights,
)
from manabot.training.updates.health import (
    MinibatchReadback,
    OptimizerHealth,
    batch_health,
    check_finite_objective,
    failure_tensors,
    minibatch_evidence,
)
from manabot.training.updates.selection import (
    UpdateDiagnostics,
    selection_diagnostics,
    source_diagnostics,
)
from manabot.training.updates.targets import BatchTargets, compute_batch_targets


def update_iteration(
    learner: Learner[ActorCritic | ScenePolicy],
    batch: RolloutBatch,
    learning: Learning,
    progress: float,
    rng: np.random.Generator,
    *,
    iteration: int = 1,
    bootstrap_agent: ActorCritic | ScenePolicy | None = None,
    targets: BatchTargets | None = None,
    row_cohorts: np.ndarray | None = None,
) -> UpdateDiagnostics:
    """Optimize one fresh collector batch on the shared learner and Adam owner."""
    dev = learner.device
    track = learner.profiler.track
    with track("Batch transfer, targets and behavior checks"):
        batch.check_behavior(rollout)
        admitted = AdmittedRollout(learner.agent, batch)
        if targets is None:
            targets = compute_batch_targets(
                learner, admitted, learning, bootstrap_agent
            )
        else:
            targets.check(batch, learning)
        residuals = to_numpy(targets.residuals)
        if batch.assignments is not None:
            batch.target_residuals = residuals
        advantages, returns = (
            targets.advantages.flatten(),
            targets.value_targets.flatten(),
        )
        actions = from_numpy(batch.actions, dev).flatten()
        old_logs = from_numpy(batch.logprobs, dev).flatten()
    with track("Selection and health diagnostics"):
        retained = targets.retained
        actor_rows = targets.selected.ravel()
        training_rows = (
            retained
            if learning.filter_scope == "actor_critic"
            else np.flatnonzero(targets.positive_weight)
        )
        diagnostics: UpdateDiagnostics = {
            "rows": len(advantages),
            "retained": len(retained),
            "source_selection": source_diagnostics(
                targets.source_selection, batch.episode_source, training_rows
            ),
            "optimizer_exposures": 0,
            "actor_exposures": 0,
            "critic_exposures": 0,
            "advantage_abs_mean": float(advantages.abs().mean()),
            "bootstrapped_tail_fraction": targets.boundaries.bootstrapped_tail_fraction,
            "learning_rate": learning.learning_rate.at(progress),
            "tau": learning.tau.at(progress),
            "schedule_progress": progress,
            "schedule_clock": "elapsed-training-budget-fraction",
            "gamma": learning.gamma,
            "policy_lambda": learning.policy_lambda,
            "value_lambda": learning.value_lambda,
            "reference": learning.reference,
            "collection_kl_coefficient": learning.collection_kl,
            "retained_fraction": len(retained) / len(advantages),
            "return_mean": float(returns.mean()),
            "value_residual_abs_mean": float(targets.residuals.abs().mean()),
        }
        types = batch.selected_action_types(ACTION_TYPE_DIM)
        chosen_types = types.reshape(-1)
        diagnostics["selected_action_types"] = np.bincount(
            chosen_types[retained], minlength=ACTION_TYPE_DIM
        ).tolist()
        advantage_rows = to_numpy(advantages)
        diagnostics["selection_groups"] = selection_diagnostics(
            advantage_rows.reshape(types.shape),
            residuals,
            actor_rows.reshape(types.shape),
            targets.boundaries,
            types,
        )
        health = batch_health(
            batch.action_data,
            advantage_rows,
            actor_rows,
            critic_rows=len(training_rows),
        )
        diagnostics["numerical"] = health
    observer = OptimizerHealth(health, iteration, learner.profiler)
    if not len(training_rows):
        diagnostics["skipped"] = targets.empty_filter_reason
        health["skipped_steps"] = learning.epochs * learning.minibatches
        return diagnostics
    mask = from_numpy(actor_rows, dev)
    if len(retained):
        advantages = rl.standardized_advantages(advantages, from_numpy(retained, dev))
    used_learner_weights = bootstrap_agent is None or bootstrap_agent is learner.agent
    batch_actions_host = batch.actions.reshape(-1)
    size = max(1, math.ceil(len(training_rows) / learning.minibatches))
    normalized = batch_weights(
        batch, training_rows, actor_rows, learning.root_actor_weight
    )
    cohort_sums = None if row_cohorts is None else CohortSums(row_cohorts, normalized)
    with track("Minibatches"):
        admitted.admit_rows(training_rows, min(size, learner.execution_rows or size))
        for epoch in range(learning.epochs):
            order = training_rows[rng.permutation(len(training_rows))]
            for start in range(0, len(order), size):
                logical_rows = order[start : start + size]
                execution_rows = learner.execution_rows or size
                split = len(logical_rows) > execution_rows
                actor_count = int(actor_rows[logical_rows].sum())
                track_behavior_ratio = (
                    used_learner_weights and health["optimizer_steps"] == 0
                )
                weights = logical_weights(normalized, logical_rows, actor_count, dev)
                readback = MinibatchReadback()
                with admitted.minibatches(
                    logical_rows, execution_rows, dev
                ) as minibatches:
                    for offset in range(0, len(logical_rows), execution_rows):
                        with track("Preparation wait and transfer"):
                            rows_host, obs, rows = next(minibatches)
                        indices = from_numpy(rows_host, dev)
                        with track("Forward and loss"):
                            valid = rl.legal_mask(admitted.legal(obs))
                            behavior_logs = from_numpy(rows.log_probabilities, dev)
                            reference = from_numpy(
                                reference_distribution(
                                    rows.observation, learning.reference
                                ),
                                dev,
                            )
                            actor_mask = mask[indices]
                            minibatch_actions = actions[indices]
                            minibatch_advantages = advantages[indices]
                            minibatch_targets = returns[indices]
                            policy_weight = int(actor_rows[rows_host].sum()) / max(
                                1, actor_count
                            )
                            value_weight = len(rows_host) / len(logical_rows)
                            coefficients = (
                                None
                                if weights is None
                                else weights[offset : offset + execution_rows]
                            )

                            with learner.forward_precision():
                                logits, value = learner.agent.forward_distribution(obs)
                            logits, value = (
                                logits.float(),
                                value.float().squeeze(-1),
                            )
                            logs = rl.policy_logs(logits, valid, check_numerics=False)
                            log_ratio = (
                                rl.action_logs(logs, minibatch_actions)
                                - old_logs[indices]
                            )
                            policy = actor_term(
                                rl.clipped_surrogate(
                                    log_ratio, minibatch_advantages, learning.clip
                                ),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            )
                            kl_ref = actor_term(
                                rl.reverse_kl(
                                    logs, rl.reference_logs(reference, valid), valid
                                ),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            )
                            kl_behavior = actor_term(
                                rl.reverse_kl(logs, behavior_logs, valid),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            )
                            value_loss = 0.5 * critic_term(
                                rl.squared_value_loss(value, minibatch_targets),
                                value_weight,
                                coefficients,
                            )
                            loss = (
                                policy
                                + learning.value_weight * rl.float64_operand(value_loss)
                                + diagnostics["tau"] * kl_ref
                                + learning.collection_kl * kl_behavior
                            )

                        with track("Minibatch diagnostics"), torch.no_grad():
                            logits, value, logs = map(
                                torch.Tensor.detach, (logits, value, logs)
                            )
                            if track_behavior_ratio:
                                readback.add_behavior(
                                    logs,
                                    rows.log_probabilities,
                                    batch_actions_host[rows_host],
                                )
                            row_entropy = rl.entropy(logs, valid)
                            if cohort_sums is not None and epoch == learning.epochs - 1:
                                add_cohort_rows(
                                    cohort_sums,
                                    rows_host,
                                    actor_mask=actor_mask,
                                    policy=rl.clipped_surrogate(
                                        log_ratio.detach(),
                                        minibatch_advantages,
                                        learning.clip,
                                    ),
                                    value=0.5
                                    * rl.squared_value_loss(value, minibatch_targets),
                                    entropy=row_entropy,
                                    collection_kl=rl.reverse_kl(
                                        logs, behavior_logs, valid
                                    ),
                                )
                            evidence = partial(
                                minibatch_evidence,
                                admitted,
                                rows_host,
                                dev,
                                logits=logits,
                                value_logits=value,
                                valid=valid,
                                actions=minibatch_actions,
                                behavior_logs=behavior_logs,
                                reference=reference,
                                advantages=minibatch_advantages,
                                value_targets=minibatch_targets,
                                actor_selected=actor_mask,
                                indexes=indices,
                            )
                            readback.add(
                                (
                                    partial(rl.check_policy, logits, valid, logs),
                                    partial(check_finite_objective, loss.detach()),
                                ),
                                evidence,
                                dict(
                                    loss=loss,
                                    policy_loss=policy,
                                    value_loss=value_loss,
                                    reference_kl=kl_ref,
                                    collection_kl=kl_behavior,
                                ),
                                row_metrics=dict(
                                    clip_fraction=rl.clip_fraction(
                                        log_ratio, learning.clip
                                    ),
                                    entropy=row_entropy.mean(),
                                ),
                                row_weight=value_weight,
                            )
                        with failure_tensors(evidence):
                            if split:
                                with observer.rejecting():
                                    learner.accumulate(loss, first=offset == 0)
                            if offset + execution_rows >= len(logical_rows):
                                norm = learner.step(
                                    loss,
                                    learning.max_grad_norm,
                                    recorder=observer,
                                    accumulated=split,
                                    validate=partial(readback.finish, health=health),
                                    learning_rate=(
                                        diagnostics["learning_rate"]
                                        if diagnostics["optimizer_exposures"] == 0
                                        else None
                                    ),
                                )
                        del (
                            obs,
                            rows,
                            logits,
                            value,
                            logs,
                            loss,
                            policy,
                            value_loss,
                            kl_ref,
                            kl_behavior,
                            log_ratio,
                            evidence,
                        )
                health["clip_fraction"] = readback.totals.pop("clip_fraction")
                diagnostics.update(readback.totals, gradient_norm=float(norm))
                diagnostics["optimizer_exposures"] += len(logical_rows)
                diagnostics["actor_exposures"] += actor_count
                diagnostics["critic_exposures"] += len(logical_rows)
    if cohort_sums is not None:
        diagnostics["cohort"] = cohort_diagnostics(cohort_sums)
    return diagnostics
