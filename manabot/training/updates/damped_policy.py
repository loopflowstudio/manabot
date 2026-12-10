"""The damped policy rule: what recipes select, with scalar or categorical targets.

The damped update is a clipped likelihood-ratio surrogate with two reverse
KL penalties, not a novel replacement for that surrogate. Targets, behavior
likelihoods and the magnet are constants. Only current policy/critic logits
receive gradients. MTG uses same-viewer transitions and an action-type magnet;
see docs/learning.md#fidelity-to-the-sources for the fidelity boundary and unresolved source details.

The minibatch loss is `minibatch_objective`, equation (6) in `updates.objective.damped_policy_loss`
plus the critic's loss. The learner backpropagates each execution chunk's
contribution to the logical minibatch. Chunks are bounded by rows and, for
Scene rows, by total graph nodes and edges.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch
from torch import Tensor

from manabot.backends.torch import rl, rollout
from manabot.backends.torch.arrays import from_numpy, to_numpy
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.observation import ACTION_TYPE_DIM
from manabot.policy.prepare import reference_distribution
from manabot.policy.spans import ObservationSelection
from manabot.scene.rows import SceneRows
from manabot.training.learning import DampedPolicyLearning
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
    CheckSet,
    MinibatchReadback,
    OptimizerHealth,
    Require,
    batch_health,
    check_finite_objective,
    failure_tensors,
    minibatch_evidence,
)
from manabot.training.updates.objective import check_damped_inputs, minibatch_objective
from manabot.training.updates.selection import (
    UpdateDiagnostics,
    cast_timing_diagnostics,
    fresh_critic_brier,
    selection_diagnostics,
    source_diagnostics,
    value_scale,
)
from manabot.training.updates.targets import BatchTargets, compute_batch_targets


def _teacher_targets(
    learner: Learner[ActorCritic | ScenePolicy],
    teacher: ActorCritic,
    teacher_admitted: AdmittedRollout,
    rows_host: np.ndarray,
    valid: Tensor,
    checks: list[CheckSet],
    *,
    categorical: bool,
    policy_weight: float,
    value_weight: float,
    actor_positions: np.ndarray | None = None,
    behavior_logs: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    """Frozen teacher log-policy and value targets for one execution chunk."""
    if actor_positions is not None and not actor_positions.size:
        # A critic-only chunk contributes no teacher policy loss.
        return behavior_logs, None
    with learner.profiler.track("Teacher forward"), torch.no_grad():
        positions = slice(None)
        if actor_positions is not None:
            positions = from_numpy(actor_positions, learner.device)
            rows_host = rows_host[actor_positions]
        teacher_obs, _ = teacher_admitted.rows(rows_host, learner.device)
        teacher_valid = rl.legal_mask(teacher_admitted.legal(teacher_obs))
        expected = valid[positions]
        width = min(expected.shape[1], teacher_valid.shape[1])

        def check_mask(check: Require) -> None:
            if actor_positions is None:
                check(
                    teacher_valid == valid,
                    "teacher_legal_mask_mismatch",
                    teacher_valid=teacher_valid,
                    valid=valid,
                )
                return
            evidence = dict(teacher_valid=teacher_valid, valid=expected)
            check(
                teacher_valid[:, :width] == expected[:, :width],
                "teacher_legal_mask_mismatch",
                **evidence,
            )
            # The subset can have a smaller padded action dimension.
            for mask in (teacher_valid, expected):
                if mask.shape[1] > width:
                    check(~mask[:, width:], "teacher_legal_mask_mismatch", **evidence)

        checks.append(check_mask)
        with learner.forward_precision():
            raw_logits, raw_values = teacher.forward_distribution(teacher_obs)
        raw_logits, raw_values = raw_logits.float(), raw_values.float()
        teacher_logs = (
            rl.policy_logs(raw_logits, teacher_valid, check_numerics=False)
            if policy_weight > 0.0
            else None
        )
        if teacher_logs is not None:
            checks.append(
                partial(rl.check_policy, raw_logits, teacher_valid, teacher_logs)
            )
            if actor_positions is not None:
                assert behavior_logs is not None
                # Unselected rows have zero actor weight. Behavior logs supply
                # a legal normalized distribution there for the row-wise KL.
                aligned = behavior_logs.clone()
                aligned[positions, :width] = teacher_logs[:, :width]
                teacher_logs = aligned
        teacher_value_targets = None
        if value_weight > 0.0:

            def check_values(check: Require) -> None:
                check(
                    torch.isfinite(raw_values),
                    "nonfinite_teacher_values",
                    values=raw_values,
                )

            checks.append(check_values)
            if categorical:
                if teacher.config.value_kind != "categorical_wdl":
                    raise ValueError(
                        "teacher value distillation for a categorical_wdl student "
                        "requires a categorical_wdl teacher"
                    )
                teacher_value_targets = rl.outcome_probabilities(raw_values)
            elif teacher.config.value_kind == "categorical_wdl":
                teacher_value_targets = rl.expected_outcome(
                    rl.outcome_probabilities(raw_values)
                )
            else:
                teacher_value_targets = raw_values.squeeze(-1)
        return teacher_logs, teacher_value_targets


def _execution_spans(
    count: int, rows: int, *budgets: tuple[np.ndarray, int]
) -> list[tuple[int, int]]:
    """Greedy contiguous [start, stop) chunks of at most `rows` of `count` rows.

    Each budget is (per-row sizes, limit per chunk). A chunk always takes one
    row, so an oversized row runs alone.
    """
    totals = [(np.cumsum(np.r_[0, sizes]), limit) for sizes, limit in budgets]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < count:
        stop = min(start + rows, count)
        for total, limit in totals:
            fits = np.searchsorted(total, total[start] + limit, side="right") - 1
            stop = min(stop, int(fits))
        stop = max(stop, start + 1)
        spans.append((start, stop))
        start = stop
    return spans


def update_damped_iteration(
    learner: Learner[ActorCritic | ScenePolicy],
    batch: RolloutBatch,
    learning: DampedPolicyLearning,
    iteration: int,
    *,
    bootstrap_agent: ActorCritic | ScenePolicy | None = None,
    teacher: ActorCritic | None = None,
    learner_transitions: int | None = None,
    targets: BatchTargets | None = None,
    row_cohorts: np.ndarray | None = None,
) -> UpdateDiagnostics:
    """`learning.epochs` passes (default 1) grouped by native stream count, with frozen targets.

    EMA belongs to the calling stage and advances
    once even on an empty filter. No batch shuffling, advantage normalization,
    replay or hidden truth. Scalar value is an explicit MSE ablation;
    categorical uses equation (5).

    Timed phases end where the code already reads device values (the behavior
    checks, target and diagnostic floats, the objective and gradient checks).
    """
    device = learner.device
    categorical = learner.agent.config.value_kind == "categorical_wdl"
    track = learner.profiler.track
    with track("Batch transfer and behavior checks"):
        batch.check_behavior(rollout)
        admitted = AdmittedRollout(learner.agent, batch)
        actions = from_numpy(batch.actions, device)
    with track("Targets"):
        if targets is None:
            targets = compute_batch_targets(
                learner, admitted, learning, bootstrap_agent
            )
        else:
            targets.check(batch, learning)
        advantage_abs_mean = float(targets.advantages.abs().mean())
    # Which rows the actor trains on, [T,E] on the host.
    actor_rows = targets.selected
    if learning.filter_scope == "actor":
        trained = targets.positive_weight
    elif learning.snapshot_critic_scope == "all" and batch.episode_source is not None:
        trained = actor_rows | (targets.positive_weight & (batch.episode_source == 1))
    else:
        trained = actor_rows
    training_rows = np.flatnonzero(trained)
    rate, tau = learning.rates(iteration, learner_transitions=learner_transitions)
    teacher_policy_weight = 0.0
    teacher_value_weight = 0.0
    if learning.kickstart is not None:
        teacher_policy_weight, teacher_value_weight = learning.kickstart.weights(
            iteration, learner_transitions=learner_transitions
        )
    teacher_active = teacher_policy_weight > 0.0 or teacher_value_weight > 0.0
    if teacher_active and teacher is None:
        raise ValueError("active kickstarting schedule requires a teacher policy")
    diagnostics: UpdateDiagnostics = {
        "gradient": learning.gradient,
        "value_kind": learner.agent.config.value_kind,
        "rows": batch.actions.size,
        "retained": int(actor_rows.sum()),
        "source_selection": source_diagnostics(
            targets.source_selection, batch.episode_source, training_rows
        ),
        "optimizer_exposures": 0,
        "actor_exposures": 0,
        "critic_exposures": 0,
        "iteration": iteration,
        "learning_rate": rate,
        "tau": tau,
        "reference_forward_kl_coefficient": learning.reference_forward_kl,
        "logit_z_loss_coefficient": learning.logit_z_loss,
        "schedule_clock": (
            "learner_transitions"
            if learning.decision_schedule is not None
            else "collection-update-iteration"
        ),
        "reference": learning.reference,
        "advantage_abs_mean": advantage_abs_mean,
        "advantage_scale": learning.advantage_scale,
        "bootstrapped_tail_fraction": targets.boundaries.bootstrapped_tail_fraction,
    }
    if learning.kickstart is not None:
        diagnostics["teacher_policy_weight"] = teacher_policy_weight
        diagnostics["teacher_value_weight"] = teacher_value_weight
    if learning.decision_schedule is not None:
        assert learner_transitions is not None
        diagnostics["schedule_progress"] = min(
            1.0, learner_transitions / learning.decision_schedule.transitions
        )
    with track("Selection and health diagnostics"):
        brier = fresh_critic_brier(
            batch.values, batch.rewards, targets.boundaries, batch.episode_source
        )
        if brier is not None:
            diagnostics["fresh_critic_brier"] = brier
        advantage_rows = to_numpy(targets.advantages)
        if diagnostics["retained"]:
            diagnostics["actor_advantage_abs_mean"] = learning.advantage_scale * float(
                np.abs(advantage_rows[actor_rows]).mean()
            )
        health = batch_health(
            batch.action_data,
            advantage_rows,
            actor_rows,
            critic_rows=len(training_rows),
        )
        diagnostics["numerical"] = health
        observer = OptimizerHealth(health, iteration, learner.profiler)
        expected_rows = to_numpy(targets.expected_targets)
        residuals = to_numpy(targets.residuals)
        if batch.assignments is not None:
            batch.target_residuals = residuals
        action_types = batch.selected_action_types(ACTION_TYPE_DIM)
        diagnostics["selection_groups"] = selection_diagnostics(
            advantage_rows,
            residuals,
            actor_rows,
            targets.boundaries,
            action_types,
        )
        if isinstance(batch.observation_selection, ObservationSelection):
            diagnostics["cast_timing"] = cast_timing_diagnostics(
                batch.observation_selection, advantage_rows, actor_rows, action_types
            )
        diagnostics["value_scale"] = value_scale(
            batch.values,
            expected_rows,
            advantage_rows,
            kind=learning.filter_kind,
            quantile=learning.advantage_quantile,
            minimum=learning.min_advantage,
            sources=targets.source_selection,
        )
    # Compute credit on the original seat trajectories before regrouping rows.
    # When `learning.minibatch_rows` is set, pack trained rows directly into
    # uniform active minibatches; otherwise slice pre-filter windows by the
    # learner's native stream width (`learner.minibatch_rows`).
    packed_minibatches = learning.minibatch_rows is not None
    width = learning.minibatch_rows or learner.minibatch_rows
    actions = actions.flatten(0, 1)
    advantages = targets.advantages.flatten(0, 1)
    value_targets = targets.value_targets.flatten(0, 1)
    actor_rows = actor_rows.reshape(-1)
    if not training_rows.size:
        diagnostics["skipped"] = targets.empty_filter_reason
        if diagnostics["skipped"] == "empty advantage filter":
            learner.set_learning_rate(rate)
        health["skipped_steps"] = (
            learning.epochs
            if packed_minibatches
            else learning.epochs * ((len(actor_rows) + width - 1) // width)
        )
        return diagnostics
    used_learner_weights = bootstrap_agent is None or bootstrap_agent is learner.agent
    batch_actions_host = batch.actions.reshape(-1)
    mask = from_numpy(actor_rows, device)
    normalized = batch_weights(
        batch, training_rows, actor_rows, learning.root_actor_weight
    )
    cohort_sums = None if row_cohorts is None else CohortSums(row_cohorts, normalized)
    teacher_admitted = (
        AdmittedRollout(teacher, batch)
        if teacher_active and teacher is not None
        else None
    )
    actor_teacher_only = (
        teacher_value_weight == 0.0 and training_rows.size > diagnostics["retained"]
    )
    teacher_targets: dict[int, tuple[Tensor | None, Tensor | None]] | None = (
        {} if teacher_admitted is not None and learning.epochs > 1 else None
    )
    graphs = batch.observation_selection
    graph_budgets = (
        (
            (graphs.node_counts, learner.execution_nodes),
            (graphs.edge_counts, learner.execution_edges),
        )
        if isinstance(graphs, SceneRows)
        else ()
    )
    with track("Minibatches"):
        chunk_rows = min(width, learner.execution_rows or width)
        admitted.admit_rows(training_rows, chunk_rows)
        if teacher_admitted is not None:
            teacher_rows = (
                training_rows[actor_rows[training_rows]]
                if actor_teacher_only
                else training_rows
            )
            teacher_admitted.admit_rows(teacher_rows, chunk_rows)
        # The frozen targets belong to these same row groups in every epoch.
        if packed_minibatches:
            boundaries = np.arange(width, training_rows.size, width)
        else:
            # Split the sorted row indexes at the original rollout window edges.
            boundaries = training_rows.searchsorted(
                np.arange(width, trained.size, width)
            )
        batches = [rows for rows in np.split(training_rows, boundaries) if rows.size]
        skipped_per_epoch = len(boundaries) + 1 - len(batches)
        # Every epoch reuses these spans, so teacher targets keep their row groups.
        batch_spans = [
            _execution_spans(
                len(rows),
                learner.execution_rows or len(rows),
                *((sizes[rows], limit) for sizes, limit in graph_budgets),
            )
            for rows in batches
        ]
        for epoch in range(learning.epochs):
            health["skipped_steps"] += skipped_per_epoch
            for logical_rows, spans in zip(batches, batch_spans, strict=True):
                split = len(spans) > 1
                actor_count = int(actor_rows[logical_rows].sum())
                track_behavior_ratio = (
                    used_learner_weights and health["optimizer_steps"] == 0
                )
                weights = logical_weights(normalized, logical_rows, actor_count, device)
                readback = MinibatchReadback()
                for chunk, (start, stop) in enumerate(spans):
                    rows_host = logical_rows[start:stop]
                    with track("Forward and loss"):
                        coefficients = None if weights is None else weights[start:stop]
                        indexes = from_numpy(rows_host, device)
                        minibatch_actions = actions[indexes]
                        minibatch_advantages = advantages[indexes]
                        minibatch_targets = value_targets[indexes]
                        with track("Preparation and transfer"):
                            obs, rows = admitted.rows(rows_host, device)
                        valid = rl.legal_mask(admitted.legal(obs))
                        behavior_logs = from_numpy(rows.log_probabilities, device)
                        reference = from_numpy(
                            reference_distribution(
                                rows.observation, learning.reference
                            ),
                            device,
                        )
                        actor_selected = actor_rows[rows_host]
                        actor_mask = mask[indexes]
                        # Normalize each head over its own logical minibatch rows.
                        policy_weight = int(actor_selected.sum()) / max(1, actor_count)
                        value_weight = len(rows_host) / len(logical_rows)
                        teacher_logs: Tensor | None = None
                        teacher_value_targets: Tensor | None = None
                        checks: list[CheckSet] = []
                        if teacher_targets is not None and epoch > 0:
                            teacher_logs, teacher_value_targets = teacher_targets[
                                int(rows_host[0])
                            ]
                        elif teacher_admitted is not None:
                            assert teacher is not None
                            actor_positions = (
                                np.flatnonzero(actor_selected)
                                if actor_teacher_only and not actor_selected.all()
                                else None
                            )
                            teacher_logs, teacher_value_targets = _teacher_targets(
                                learner,
                                teacher,
                                teacher_admitted,
                                rows_host,
                                valid,
                                checks,
                                categorical=categorical,
                                policy_weight=teacher_policy_weight,
                                value_weight=teacher_value_weight,
                                actor_positions=actor_positions,
                                behavior_logs=behavior_logs,
                            )
                            if teacher_targets is not None:
                                teacher_targets[int(rows_host[0])] = (
                                    teacher_logs,
                                    teacher_value_targets,
                                )

                        with learner.forward_precision():
                            logits, value_logits = learner.agent.forward_distribution(
                                obs
                            )
                        logits, value_logits = (
                            logits.float(),
                            value_logits.float(),
                        )
                        logs, log_partition = rl.policy_logs_and_partition(
                            logits, valid, check_numerics=False
                        )
                        sums = cohort_sums if epoch == learning.epochs - 1 else None
                        row_losses: list[tuple[Tensor, Tensor]] = []
                        loss, policy_loss, value_loss = minibatch_objective(
                            logits,
                            value_logits,
                            valid=valid,
                            actions=minibatch_actions,
                            advantages=minibatch_advantages,
                            value_targets=minibatch_targets,
                            behavior_logs=behavior_logs,
                            reference=reference,
                            actor_mask=actor_mask,
                            categorical=categorical,
                            clip=learning.clip,
                            collection_kl=learning.collection_kl,
                            tau=tau,
                            reference_forward_kl=learning.reference_forward_kl,
                            logit_z_loss=learning.logit_z_loss,
                            advantage_scale=learning.advantage_scale,
                            teacher_logs=teacher_logs,
                            teacher_policy_weight=teacher_policy_weight,
                            teacher_value_targets=teacher_value_targets,
                            teacher_value_weight=teacher_value_weight,
                            policy_weight=policy_weight,
                            value_weight=value_weight,
                            weights=coefficients,
                            logs=logs,
                            log_partition=log_partition,
                            check_numerics=False,
                            observe_rows=(
                                None
                                if sums is None
                                else lambda policy, value: row_losses.append(
                                    (policy, value)
                                )
                            ),
                        )

                    with track("Minibatch diagnostics"), torch.no_grad():
                        logits, value_logits, logs, log_partition = map(
                            Tensor.detach, (logits, value_logits, logs, log_partition)
                        )
                        evidence = partial(
                            minibatch_evidence,
                            admitted,
                            rows_host,
                            device,
                            logits=logits,
                            value_logits=value_logits,
                            valid=valid,
                            actions=minibatch_actions,
                            behavior_logs=behavior_logs,
                            reference=reference,
                            advantages=minibatch_advantages,
                            value_targets=minibatch_targets,
                            actor_selected=actor_mask,
                            indexes=indexes,
                        )
                        checks.append(
                            partial(
                                check_damped_inputs,
                                behavior_logs,
                                reference,
                                valid,
                                minibatch_advantages,
                            )
                        )
                        checks.append(
                            partial(
                                rl.check_policy,
                                logits,
                                valid,
                                logs,
                                log_partition=log_partition,
                            )
                        )
                        if teacher_logs is not None:
                            checks.append(partial(rl.check_logs, teacher_logs, valid))
                        checks.append(partial(check_finite_objective, loss.detach()))
                        if track_behavior_ratio:
                            readback.add_behavior(
                                logs,
                                rows.log_probabilities,
                                batch_actions_host[rows_host],
                            )
                        action_log_ratio = rl.action_logs(
                            logs, minibatch_actions
                        ) - rl.action_logs(behavior_logs, minibatch_actions)
                        if learning.max_log_ratio is not None:

                            def check_log_ratio(
                                check: Require,
                                log_ratio: Tensor = action_log_ratio,
                                limit: float = learning.max_log_ratio,
                            ) -> None:
                                check(
                                    log_ratio.abs() <= limit,
                                    "log_ratio_abs_max_exceeded",
                                    log_ratio=log_ratio,
                                )

                            checks.append(check_log_ratio)
                        magnet_logs = rl.reference_logs(reference, valid)
                        row_entropy = rl.entropy(logs, valid)
                        row_collection_kl = rl.reverse_kl(logs, behavior_logs, valid)
                        if sums is not None:
                            ((policy_rows, value_rows),) = row_losses
                            add_cohort_rows(
                                sums,
                                rows_host,
                                actor_mask=actor_mask,
                                policy=policy_rows,
                                value=value_rows,
                                entropy=row_entropy,
                                collection_kl=row_collection_kl,
                            )
                        metrics = dict(
                            loss=loss,
                            value_loss=value_loss,
                            policy_loss=policy_loss,
                            reference_forward_kl=actor_term(
                                rl.forward_kl(logs, magnet_logs, valid),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            ),
                            logit_z_loss=actor_term(
                                log_partition * log_partition,
                                actor_mask,
                                policy_weight,
                                coefficients,
                            ),
                        )
                        if teacher_logs is not None:
                            metrics["teacher_policy_kl"] = actor_term(
                                rl.forward_kl(logs, teacher_logs, valid),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            )
                        if teacher_value_targets is not None:
                            teacher_value_rows = (
                                rl.categorical_value_loss(
                                    value_logits, teacher_value_targets
                                )
                                if categorical
                                else rl.squared_value_loss(
                                    value_logits, teacher_value_targets
                                )
                            )
                            metrics["teacher_value_loss"] = critic_term(
                                teacher_value_rows, value_weight, coefficients
                            )
                        readback.add(
                            checks,
                            evidence,
                            metrics,
                            row_metrics=dict(
                                entropy=row_entropy.mean(),
                                collection_kl=row_collection_kl.mean(),
                                reference_kl=rl.reverse_kl(
                                    logs, magnet_logs, valid
                                ).mean(),
                                clip_fraction=rl.clip_fraction(
                                    action_log_ratio, learning.clip
                                ),
                            ),
                            row_weight=value_weight,
                        )
                    with failure_tensors(evidence):
                        if split:
                            with observer.rejecting():
                                learner.accumulate(loss, first=chunk == 0)
                        # Clip and Adam stay at the logical boundary, after all contributions.
                        if chunk == len(spans) - 1:
                            norm = learner.step(
                                loss,
                                learning.max_grad_norm,
                                recorder=observer,
                                separate_critic_clip=learning.separate_critic_clip,
                                accumulated=split,
                                validate=partial(readback.finish, health=health),
                                learning_rate=(
                                    rate
                                    if diagnostics["optimizer_exposures"] == 0
                                    else None
                                ),
                            )
                    del (
                        obs,
                        rows,
                        logits,
                        value_logits,
                        loss,
                        policy_loss,
                        value_loss,
                        logs,
                        log_partition,
                        teacher_logs,
                        teacher_value_targets,
                        evidence,
                        checks,
                        metrics,
                    )
                health["clip_fraction"] = readback.totals.pop("clip_fraction")
                diagnostics.update(readback.totals, gradient_norm=float(norm))
                diagnostics["optimizer_exposures"] += len(logical_rows)
                diagnostics["actor_exposures"] += actor_count
                diagnostics["critic_exposures"] += len(logical_rows)
    if cohort_sums is not None:
        diagnostics["cohort"] = cohort_diagnostics(cohort_sums)
    return diagnostics
