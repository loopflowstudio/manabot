"""Differentiable damped policy and critic losses over a framework's RL primitives.

`damped_policy_loss` returns one actor term per row. `minibatch_objective`
combines the selected actor rows and all critic rows with the weights of their
logical minibatch. Both operate directly on the learner's differentiable arrays.
This module can also be used independently of game, rollout and model code.
"""

import math
from typing import Any, Protocol

from manabot.training.updates.decision_weights import (
    actor_subset_term,
    actor_term,
    critic_term,
)
from manabot.training.updates.health import Require

# The framework owns array operations, indexing, reductions and differentiation.
type Array = Any


class LossTerms(Protocol):
    """Framework operations composing the actor and critic objective."""

    def float64_operand(self, tensor: Array) -> Array: ...

    def constant(self, tensor: Array) -> Array: ...

    def legal_mask(self, mask: Array) -> Array: ...

    def policy_logs(
        self, logits: Array, valid: Array, *, check_numerics: bool = True
    ) -> Array: ...

    def check_policy(
        self,
        logits: Array,
        valid: Array,
        logs: Array,
        *,
        check: Require[Array],
        log_partition: Array | None = None,
    ) -> None: ...

    def policy_logs_and_partition(
        self, logits: Array, valid: Array, *, check_numerics: bool = True
    ) -> tuple[Array, Array]: ...

    def action_logs(self, logs: Array, actions: Array) -> Array: ...

    def reference_logs(self, reference: Array, valid: Array) -> Array: ...

    def clipped_surrogate(
        self, log_ratio: Array, advantages: Array, clip: float
    ) -> Array: ...

    def reverse_kl(self, logs: Array, target_logs: Array, valid: Array) -> Array: ...

    def forward_kl(self, logs: Array, target_logs: Array, valid: Array) -> Array: ...

    def squared_value_loss(self, values: Array, targets: Array) -> Array: ...

    def categorical_value_loss(self, value_logits: Array, targets: Array) -> Array: ...

    def check_logs(
        self, logs: Array, valid: Array, *, check: Require[Array] = ...
    ) -> None: ...

    def check_probabilities(
        self,
        probabilities: Array,
        valid: Array,
        *,
        positive: bool,
        check: Require[Array] = ...,
    ) -> None: ...

    def require(self, condition: Array, invariant: str, **tensors: Array) -> None: ...

    def weighted_sum(self, values: Array, weights: Array) -> Array: ...

    def selected_mean(self, values: Array, selected: Array) -> Array: ...


def check_damped_inputs(
    rl: LossTerms,
    behavior_logs: Array,
    reference: Array,
    valid: Array,
    advantages: Array,
    *,
    check: Require[Array],
) -> None:
    rl.check_logs(behavior_logs, valid, check=check)
    rl.check_probabilities(reference, valid, positive=True, check=check)
    check(
        advantages.abs() < float("inf"),
        "nonfinite_advantages",
        advantages=advantages,
        valid=valid,
    )


def damped_policy_loss(
    rl: LossTerms,
    logits: Array,
    actions: Array,
    advantages: Array,
    behavior_logs: Array,
    reference: Array,
    valid: Array,
    *,
    clip: float,
    collection_kl: float,
    tau: float,
    reference_forward_kl: float = 0.0,
    logit_z_loss: float = 0.0,
    teacher_logs: Array | None = None,
    teacher_policy_weight: float = 0.0,
    logs: Array | None = None,
    log_partition: Array | None = None,
    check_numerics: bool = True,
) -> Array:
    """The damped policy objective, equation (6), per row [B] over offers [B,A].

    An optional forward KL keeps a restoring gradient on rare legal offers.
    Optional z-loss penalizes the squared log-partition of legal policy logits.
    An optional decaying kickstarting term (`teacher_policy_weight *
    KL(pi_teacher || pi_student)`) distills from a frozen teacher policy
    (Schmitt et al., 2018).
    Sources and departures: docs/learning.md#fidelity-to-the-sources.

    Ratios use the actual action likelihood at collection, even after earlier
    minibatches change the learner. The reverse KLs sum all legal actions.
    This is per-action reuse correction, not trajectory importance weighting.
    MPS combines these terms on the host to retain float64 surrogate range.
    Callers can reuse precomputed `logs` and their `log_partition` for z-loss.
    The training loop admits sampled actions up front and sets
    `check_numerics=False` to check distributions at the logical optimizer step.
    """
    valid = rl.legal_mask(valid)
    if logits.ndim != 2 or logits.shape != valid.shape:
        raise ValueError("policy logits require [B,A] legal support")
    if logs is not None and logs.shape != valid.shape:
        raise ValueError("policy logs require [B,A] legal support")
    if log_partition is not None and log_partition.shape != logits.shape[:1]:
        raise ValueError("policy log-partition requires [B]")
    if actions.shape != logits.shape[:1] or advantages.shape != actions.shape:
        raise ValueError("actions and advantages require [B]")
    if (
        not 0 < clip < 1
        or collection_kl < 0
        or tau < 0
        or reference_forward_kl < 0
        or logit_z_loss < 0
        or not math.isfinite(logit_z_loss)
        or teacher_policy_weight < 0
    ):
        raise ValueError("invalid damping coefficients")
    if check_numerics:
        check_damped_inputs(
            rl, behavior_logs, reference, valid, advantages, check=rl.require
        )
        if ((actions < 0) | (actions >= logits.shape[-1])).any():
            raise ValueError("action index outside legal support")
    # Admitted behavior logs are finite on legal offers and -inf on padding.
    # Gather before subtracting so padding never contributes -inf - -inf.
    chosen_behavior = rl.action_logs(rl.constant(behavior_logs), actions)
    if check_numerics and not (chosen_behavior > -float("inf")).all():
        raise ValueError("sampled action is not legal")
    if logs is None:
        if logit_z_loss:
            logs, log_partition = rl.policy_logs_and_partition(
                logits, valid, check_numerics=check_numerics
            )
        else:
            logs = rl.policy_logs(logits, valid, check_numerics=check_numerics)
    elif check_numerics:
        rl.check_policy(
            logits, valid, logs, check=rl.require, log_partition=log_partition
        )
    ratio_logs = rl.action_logs(logs, actions) - chosen_behavior
    surrogate = rl.clipped_surrogate(ratio_logs, advantages, clip)
    magnet_logs = rl.reference_logs(reference, valid)
    loss = (
        surrogate
        + collection_kl * rl.float64_operand(rl.reverse_kl(logs, behavior_logs, valid))
        + tau * rl.float64_operand(rl.reverse_kl(logs, magnet_logs, valid))
    )
    if reference_forward_kl:
        loss = loss + reference_forward_kl * rl.float64_operand(
            rl.forward_kl(logs, magnet_logs, valid)
        )
    if logit_z_loss:
        if log_partition is None:
            raise ValueError("z-loss requires a log-partition with precomputed logs")
        loss = loss + logit_z_loss * rl.float64_operand(log_partition * log_partition)
    if teacher_policy_weight:
        if teacher_logs is None:
            raise ValueError("teacher policy weight requires teacher_logs")
        if check_numerics:
            rl.check_logs(teacher_logs, valid)
        loss = loss + teacher_policy_weight * rl.float64_operand(
            rl.forward_kl(logs, teacher_logs, valid)
        )
    return loss


def minibatch_objective(
    rl: LossTerms,
    logits: Array,
    value_logits: Array,
    valid: Array,
    *,
    actions: Array,
    advantages: Array,
    value_targets: Array,
    behavior_logs: Array,
    reference: Array,
    actor_mask: Array,
    categorical: bool,
    clip: float,
    collection_kl: float,
    tau: float,
    reference_forward_kl: float = 0.0,
    logit_z_loss: float = 0.0,
    teacher_logs: Array | None = None,
    teacher_policy_weight: float = 0.0,
    teacher_actor_indexes: Array | None = None,
    teacher_value_targets: Array | None = None,
    teacher_value_weight: float = 0.0,
    policy_weight: float = 1.0,
    value_weight: float = 1.0,
    weights: Array | None = None,
    logs: Array | None = None,
    log_partition: Array | None = None,
    check_numerics: bool = True,
) -> tuple[Array, Array, Array]:
    """The damped rule's loss on one minibatch: (loss, policy loss, value loss).

    `rl` is a backend's `rl` module and every array is that backend's:
    float32 `logits` [B,A] and critic output ([B,1], or [B,3] outcome logits
    when `categorical`) from the current forward, the legal mask [B,A], and
    the constants `actions` [B], `advantages` [B], `value_targets` ([B] or
    [B,3]), `behavior_logs` [B,A], `reference` probabilities [B,A] and the
    actor-selected rows [B]. Optional [B,2] coefficients include the actor
    and critic weights and their logical minibatch denominators. When
    `teacher_actor_indexes` [K] is provided, `teacher_logs` [K,A'] covers only
    those actor rows (with any trailing padding columns omitted). Gradients
    reach only `logits` and `value_logits`.
    """
    if teacher_value_weight < 0 or teacher_policy_weight < 0:
        raise ValueError("invalid teacher weight")
    subset_teacher = teacher_actor_indexes is not None
    policy_loss = actor_term(
        rl,
        damped_policy_loss(
            rl,
            logits,
            actions,
            advantages,
            behavior_logs,
            reference,
            valid,
            clip=clip,
            collection_kl=collection_kl,
            tau=tau,
            reference_forward_kl=reference_forward_kl,
            logit_z_loss=logit_z_loss,
            teacher_logs=None if subset_teacher else teacher_logs,
            teacher_policy_weight=0.0 if subset_teacher else teacher_policy_weight,
            logs=logs,
            log_partition=log_partition,
            check_numerics=check_numerics,
        ),
        actor_mask,
        policy_weight,
        weights,
    )
    if subset_teacher and teacher_policy_weight:
        if teacher_logs is None:
            raise ValueError("teacher policy weight requires teacher_logs")
        resolved_valid = rl.legal_mask(valid)
        resolved_logs = (
            rl.policy_logs(logits, resolved_valid, check_numerics=check_numerics)
            if logs is None
            else logs
        )
        width = teacher_logs.shape[-1]
        actor_valid = resolved_valid[teacher_actor_indexes][:, :width]
        if check_numerics:
            rl.check_logs(teacher_logs, actor_valid)
        teacher_kl = rl.float64_operand(
            rl.forward_kl(
                resolved_logs[teacher_actor_indexes][:, :width],
                teacher_logs,
                actor_valid,
            )
        )
        policy_loss = policy_loss + teacher_policy_weight * actor_subset_term(
            rl, teacher_kl, teacher_actor_indexes, policy_weight, weights
        )
    if categorical:
        value_rows = rl.categorical_value_loss(value_logits, value_targets)
    else:
        # Representation ablation, not the paper's outcome objective.
        value_rows = rl.squared_value_loss(value_logits, value_targets)
    if teacher_value_weight:
        if teacher_value_targets is None:
            raise ValueError("teacher value weight requires teacher_value_targets")
        teacher_constant = rl.constant(teacher_value_targets)
        teacher_value_rows = (
            rl.categorical_value_loss(value_logits, teacher_constant)
            if categorical
            else rl.squared_value_loss(value_logits, teacher_constant)
        )
        value_rows = value_rows + teacher_value_weight * teacher_value_rows
    value_loss = critic_term(rl, value_rows, value_weight, weights)
    return policy_loss + rl.float64_operand(value_loss), policy_loss, value_loss
