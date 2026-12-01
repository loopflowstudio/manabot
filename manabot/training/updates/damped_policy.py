"""The damped policy rule: what recipes select, with scalar or categorical targets.

The damped update is a clipped likelihood-ratio surrogate with two reverse
KL penalties, not a novel replacement for that surrogate. Targets, behavior
likelihoods and the magnet are constants. Only current policy/critic logits
receive gradients. MTG uses same-viewer transitions and an action-type magnet;
see docs/learning.md#fidelity-to-the-sources for the fidelity boundary and unresolved source details.

The update is written once over a backend module (`manabot.backends.torch`,
`manabot.backends.mlx`; the surface it calls is
`manabot.training.updates.backend.UpdateBackend`): array math goes through
`backend.rl`, `backend.learner` and `backend.arrays`, observations are
admitted by `backend.rollout`, and row bookkeeping and diagnostics (which rows train,
minibatch indexes, selection groups, value scale) are NumPy. The minibatch
loss is `minibatch_objective`, equation (6) in `updates.objective.damped_policy_loss`
plus the critic's loss; the learner differentiates it as a closure over the
policy forward (`Learner.loss`), which is how a functional framework takes a
gradient.
"""

from functools import partial

import numpy as np

from manabot.env.observation import ACTION_TYPE_DIM
from manabot.policy.prepare import reference_distribution
from manabot.training.learning import DampedPolicyLearning
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.updates.backend import (
    AdmittedRollout,
    Array,
    Learner,
    Observations,
    Policy,
    UpdateBackend,
)
from manabot.training.updates.decision_weights import (
    actor_subset_term,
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
    selection_diagnostics,
    value_scale,
)
from manabot.training.updates.targets import BatchTargets, compute_batch_targets


def _teacher_targets(
    backend: UpdateBackend,
    learner: Learner,
    teacher: Policy,
    teacher_admitted: AdmittedRollout,
    rows_host: np.ndarray,
    valid: Array,
    checks: list[CheckSet],
    *,
    categorical: bool,
    policy_weight: float,
    value_weight: float,
) -> tuple[Array | None, Array | None]:
    """Frozen teacher log-policy and value targets for one execution chunk.

    `teacher_valid` may use a narrower or wider action-padding width than
    `valid` when student and teacher select different row subsets or action
    buckets; all columns beyond `min(valid.shape[-1], teacher_valid.shape[-1])`
    must be padding, and returned `teacher_logs` has that common width.
    """
    rl, float32 = backend.rl, backend.arrays.float32
    with learner.profiler.track("Teacher forward"), backend.learner.no_grad():
        teacher_obs, _ = teacher_admitted.rows(rows_host, learner.device)
        teacher_valid = rl.legal_mask(teacher_admitted.legal(teacher_obs))
        width = min(valid.shape[-1], teacher_valid.shape[-1])

        def check_mask(check: Require[Array]) -> None:
            check(
                teacher_valid[:, :width] == valid[:, :width],
                "teacher_legal_mask_mismatch",
                teacher_valid=teacher_valid,
                valid=valid,
            )
            if valid.shape[-1] > width:
                check(
                    ~valid[:, width:],
                    "teacher_legal_mask_mismatch",
                    teacher_valid=teacher_valid,
                    valid=valid,
                )
            if teacher_valid.shape[-1] > width:
                check(
                    ~teacher_valid[:, width:],
                    "teacher_legal_mask_mismatch",
                    teacher_valid=teacher_valid,
                    valid=valid,
                )

        checks.append(check_mask)
        with learner.forward_precision():
            raw_logits, raw_values = teacher.forward_distribution(teacher_obs)
        raw_logits, raw_values = float32(raw_logits), float32(raw_values)
        teacher_logs = (
            rl.constant(rl.policy_logs(raw_logits, teacher_valid, check_numerics=False))
            if policy_weight > 0.0
            else None
        )
        if teacher_logs is not None:
            checks.append(
                partial(rl.check_policy, raw_logits, teacher_valid, teacher_logs)
            )
            if teacher_logs.shape[-1] > width:
                teacher_logs = teacher_logs[:, :width]
        teacher_value_targets = None
        if value_weight > 0.0:

            def check_values(check: Require[Array]) -> None:
                check(
                    raw_values.abs() < float("inf"),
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
                teacher_value_targets = rl.constant(
                    rl.outcome_probabilities(raw_values)
                )
            elif teacher.config.value_kind == "categorical_wdl":
                teacher_value_targets = rl.constant(
                    rl.expected_outcome(rl.outcome_probabilities(raw_values))
                )
            else:
                teacher_value_targets = rl.constant(raw_values.squeeze(-1))
        return teacher_logs, teacher_value_targets


def update_damped_iteration(
    backend: UpdateBackend,
    learner: Learner,
    batch: RolloutBatch,
    learning: DampedPolicyLearning,
    iteration: int,
    *,
    bootstrap_agent: Policy | None = None,
    teacher: Policy | None = None,
    learner_transitions: int | None = None,
    targets: BatchTargets | None = None,
) -> UpdateDiagnostics:
    """`learning.epochs` passes (default 1) grouped by native stream count, with frozen targets.

    `backend` is the module whose arrays `learner` holds. EMA belongs to the calling stage and advances
    once even on an empty filter. No batch shuffling, advantage normalization,
    replay or hidden truth. Scalar value is an explicit MSE ablation;
    categorical uses equation (5).

    Timed phases end where the code already reads device values (the behavior
    checks, target and diagnostic floats, the objective and gradient checks).
    """
    rl, to_device = backend.rl, backend.arrays.from_numpy
    to_host, float32 = backend.arrays.to_numpy, backend.arrays.float32
    device = learner.device
    categorical = learner.agent.config.value_kind == "categorical_wdl"
    track = learner.profiler.track
    with track("Batch transfer and behavior checks"):
        batch.check_behavior(backend.rollout)
        admitted = backend.rollout.AdmittedRollout(learner.agent, batch)
        actions = to_device(batch.actions, device)
    with track("Targets"):
        if targets is None:
            targets = compute_batch_targets(
                backend, learner, admitted, learning, bootstrap_agent
            )
        else:
            targets.check(batch, learning)
        advantage_abs_mean = float(targets.advantages.abs().mean())
    # Which rows the actor trains on, [T,E] on the host.
    actor_rows = to_host(targets.selected)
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
        "source_selection": {
            s.source: s.diagnostics() for s in targets.source_selection
        },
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
        "bootstrapped_tail_fraction": batch.bootstrapped_tail_fraction(),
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
        advantage_rows = to_host(targets.advantages)
        health = batch_health(
            batch.action_data,
            advantage_rows,
            actor_rows,
            actor_only=learning.filter_scope == "actor",
        )
        diagnostics["numerical"] = health
        observer = OptimizerHealth(health, iteration, learner.profiler, backend=backend)
        expected_rows = to_host(targets.expected_targets)
        residuals = to_host(targets.residuals)
        if batch.assignments is not None:
            batch.target_residuals = residuals
        diagnostics["selection_groups"] = selection_diagnostics(
            advantage_rows,
            residuals,
            actor_rows,
            batch.dones,
            batch.selected_action_types(ACTION_TYPE_DIM),
            batch.segment_ends(),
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
    width = (
        learning.minibatch_rows
        if learning.minibatch_rows is not None
        else learner.minibatch_rows
    )
    actions = actions.flatten(0, 1)
    advantages = targets.advantages.flatten(0, 1)
    value_targets = targets.value_targets.flatten(0, 1)
    actor_rows = actor_rows.reshape(-1)
    actor_critic = learning.filter_scope == "actor_critic"
    trained = actor_rows if actor_critic else targets.positive_weight.ravel()
    health["critic_rows"] = int(trained.sum())
    if not trained.any():
        diagnostics["skipped"] = targets.empty_filter_reason
        if diagnostics["skipped"] == "empty advantage filter":
            learner.set_learning_rate(rate)
        health["skipped_steps"] = (
            learning.epochs
            if packed_minibatches
            else learning.epochs * ((len(actor_rows) + width - 1) // width)
        )
        return diagnostics
    # Rows each minibatch trains: the actor's under actor_critic scope, else all.
    used_learner_weights = bootstrap_agent is None or bootstrap_agent is learner.agent
    batch_actions_host = batch.actions.reshape(-1)
    training_rows = np.flatnonzero(trained)
    # Policy-only kickstarting under actor-only filtering only uses teacher
    # logits on actor rows; avoid preparing and forwarding critic-only rows.
    teacher_actor_only = teacher_value_weight == 0.0 and not actor_critic
    teacher_rows = (
        np.flatnonzero(actor_rows) if teacher_actor_only else training_rows
    )
    normalized = batch_weights(
        batch, training_rows, actor_rows, learning.root_actor_weight
    )
    teacher_admitted = (
        backend.rollout.AdmittedRollout(teacher, batch)
        if teacher_active and teacher is not None
        else None
    )
    with track("Minibatches"):
        chunk_rows = min(width, learner.execution_rows or width)
        admitted.admit_rows(training_rows, chunk_rows)
        if teacher_admitted is not None and len(teacher_rows):
            teacher_admitted.admit_rows(teacher_rows, chunk_rows)
        for _ in range(learning.epochs):
            if packed_minibatches:
                batches = [
                    training_rows[start : start + width]
                    for start in range(0, len(training_rows), width)
                ]
            else:
                batches = []
                for start in range(0, len(actor_rows), width):
                    window = trained[start : start + width]
                    if not window.any():
                        health["skipped_steps"] += 1
                        continue
                    batches.append(np.arange(start, start + len(window))[window])
            for logical_rows in batches:
                execution_rows = learner.execution_rows or len(logical_rows)
                split = len(logical_rows) > execution_rows
                actor_count = int(actor_rows[logical_rows].sum())
                track_behavior_ratio = (
                    used_learner_weights and health["optimizer_steps"] == 0
                )
                weights = logical_weights(
                    normalized, logical_rows, actor_count, backend.arrays, device
                )
                readback = MinibatchReadback(backend)
                for offset in range(0, len(logical_rows), execution_rows):
                    rows_host = logical_rows[offset : offset + execution_rows]
                    with track("Forward and loss"):
                        coefficients = (
                            None
                            if weights is None
                            else weights[offset : offset + execution_rows]
                        )
                        indexes = to_device(rows_host, device)
                        minibatch_actions = actions[indexes]
                        minibatch_advantages = advantages[indexes]
                        minibatch_targets = value_targets[indexes]
                        obs, rows = admitted.rows(rows_host, device)
                        valid = rl.legal_mask(admitted.legal(obs))
                        behavior_logs = to_device(rows.log_probabilities, device)
                        reference = to_device(
                            reference_distribution(
                                rows.observation, learning.reference
                            ),
                            device,
                        )
                        actor_selected = actor_rows[rows_host]
                        actor_mask = targets.selected.reshape(-1)[indexes]
                        # Actor and critic have different denominators under actor-only filtering.
                        policy_weight = int(actor_selected.sum()) / max(1, actor_count)
                        value_weight = len(rows_host) / len(logical_rows)
                        teacher_logs: Array | None = None
                        teacher_value_targets: Array | None = None
                        teacher_actor_indexes: Array | None = None
                        checks: list[CheckSet] = []
                        if teacher_admitted is not None:
                            assert teacher is not None
                            if teacher_actor_only:
                                actor_positions = np.flatnonzero(actor_selected)
                                if len(actor_positions):
                                    teacher_actor_indexes = to_device(
                                        actor_positions, device
                                    )
                                    teacher_logs, teacher_value_targets = (
                                        _teacher_targets(
                                            backend,
                                            learner,
                                            teacher,
                                            teacher_admitted,
                                            rows_host[actor_positions],
                                            valid[teacher_actor_indexes],
                                            checks,
                                            categorical=categorical,
                                            policy_weight=teacher_policy_weight,
                                            value_weight=0.0,
                                        )
                                    )
                            else:
                                teacher_logs, teacher_value_targets = _teacher_targets(
                                    backend,
                                    learner,
                                    teacher,
                                    teacher_admitted,
                                    rows_host,
                                    valid,
                                    checks,
                                    categorical=categorical,
                                    policy_weight=teacher_policy_weight,
                                    value_weight=teacher_value_weight,
                                )

                        def _objective(
                            obs: Observations = obs,
                            teacher_logs: Array | None = teacher_logs,
                            teacher_actor_indexes: Array | None = teacher_actor_indexes,
                            teacher_value_targets: Array | None = teacher_value_targets,
                        ) -> tuple[Array, ...]:
                            with learner.forward_precision():
                                logits, value_logits = (
                                    learner.agent.forward_distribution(obs)
                                )
                            logits, value_logits = (
                                float32(logits),
                                float32(value_logits),
                            )
                            logs, log_partition = rl.policy_logs_and_partition(
                                logits, valid, check_numerics=False
                            )
                            return (
                                *minibatch_objective(
                                    rl,
                                    logits,
                                    value_logits,
                                    valid,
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
                                    teacher_logs=teacher_logs,
                                    teacher_policy_weight=(
                                        teacher_policy_weight
                                        if teacher_logs is not None
                                        else 0.0
                                    ),
                                    teacher_actor_indexes=teacher_actor_indexes,
                                    teacher_value_targets=teacher_value_targets,
                                    teacher_value_weight=teacher_value_weight,
                                    policy_weight=policy_weight,
                                    value_weight=value_weight,
                                    weights=coefficients,
                                    logs=logs,
                                    log_partition=log_partition,
                                    check_numerics=False,
                                ),
                                logits,
                                value_logits,
                                logs,
                                log_partition,
                            )

                        (
                            loss,
                            policy_loss,
                            value_loss,
                            logits,
                            value_logits,
                            logs,
                            log_partition,
                        ) = learner.loss(_objective)

                    with track("Minibatch diagnostics"), backend.learner.no_grad():
                        logits, value_logits, logs, log_partition = map(
                            rl.constant, (logits, value_logits, logs, log_partition)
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
                                rl,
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
                            if teacher_actor_indexes is not None:
                                teacher_width = teacher_logs.shape[-1]
                                teacher_valid = valid[teacher_actor_indexes][
                                    :, :teacher_width
                                ]
                                checks.append(
                                    partial(rl.check_logs, teacher_logs, teacher_valid)
                                )
                            else:
                                checks.append(
                                    partial(
                                        rl.check_logs,
                                        teacher_logs,
                                        valid[:, : teacher_logs.shape[-1]],
                                    )
                                )
                        checks.append(
                            partial(check_finite_objective, rl.constant(loss))
                        )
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
                                check: Require[Array],
                                log_ratio: Array = action_log_ratio,
                                limit: float = learning.max_log_ratio,
                            ) -> None:
                                check(
                                    log_ratio.abs() <= limit,
                                    "log_ratio_abs_max_exceeded",
                                    log_ratio=log_ratio,
                                )

                            checks.append(check_log_ratio)
                        magnet_logs = rl.reference_logs(reference, valid)
                        metrics = dict(
                            loss=loss,
                            value_loss=value_loss,
                            policy_loss=policy_loss,
                            reference_forward_kl=actor_term(
                                rl,
                                rl.forward_kl(logs, magnet_logs, valid),
                                actor_mask,
                                policy_weight,
                                coefficients,
                            ),
                            logit_z_loss=actor_term(
                                rl,
                                log_partition * log_partition,
                                actor_mask,
                                policy_weight,
                                coefficients,
                            ),
                        )
                        if teacher_logs is not None:
                            if teacher_actor_indexes is not None:
                                teacher_width = teacher_logs.shape[-1]
                                metrics["teacher_policy_kl"] = actor_subset_term(
                                    rl,
                                    rl.forward_kl(
                                        logs[teacher_actor_indexes][:, :teacher_width],
                                        teacher_logs,
                                        valid[teacher_actor_indexes][:, :teacher_width],
                                    ),
                                    teacher_actor_indexes,
                                    policy_weight,
                                    coefficients,
                                )
                            else:
                                teacher_width = teacher_logs.shape[-1]
                                metrics["teacher_policy_kl"] = actor_term(
                                    rl,
                                    rl.forward_kl(
                                        logs[:, :teacher_width],
                                        teacher_logs,
                                        valid[:, :teacher_width],
                                    ),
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
                                rl, teacher_value_rows, value_weight, coefficients
                            )
                        readback.add(
                            checks,
                            evidence,
                            metrics,
                            row_metrics=dict(
                                entropy=rl.entropy(logs, valid).mean(),
                                collection_kl=rl.reverse_kl(
                                    logs, behavior_logs, valid
                                ).mean(),
                                reference_kl=rl.reverse_kl(
                                    logs, magnet_logs, valid
                                ).mean(),
                                clip_fraction=rl.clip_fraction(
                                    action_log_ratio, learning.clip
                                ),
                            ),
                            row_weight=value_weight,
                        )
                    with failure_tensors(evidence, rl.NumericalError):
                        if split:
                            with observer.rejecting():
                                learner.accumulate(loss, first=offset == 0)
                        # Clip and Adam stay at the logical boundary, after all contributions.
                        if offset + execution_rows >= len(logical_rows):
                            norm = learner.step(
                                loss,
                                learning.max_grad_norm,
                                recorder=observer,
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
                        teacher_actor_indexes,
                        teacher_value_targets,
                        _objective,
                        evidence,
                        checks,
                        metrics,
                    )
                if (
                    teacher_policy_weight > 0.0
                    and "teacher_policy_kl" not in readback.totals
                ):
                    readback.totals["teacher_policy_kl"] = 0.0
                health["clip_fraction"] = readback.totals.pop("clip_fraction")
                diagnostics.update(readback.totals, gradient_norm=float(norm))
                diagnostics["optimizer_exposures"] += len(logical_rows)
                diagnostics["actor_exposures"] += actor_count
                diagnostics["critic_exposures"] += len(logical_rows)
    return diagnostics
