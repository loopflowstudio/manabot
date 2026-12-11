"""Distill a search improvement from per-world scores, not from its acting policy."""

from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from math import ceil, sqrt
from statistics import fmean, stdev

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import torch
from torch import Tensor

from manabot.backends.torch import rl
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.compile import eager_forward
from manabot.backends.torch.learner import Learner, execution_spans
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared, reference_distribution
from manabot.policy.spans import BatchRow
from manabot.scene.rows import SceneRow, SceneRows
from managym.search import FloatArray, regularized_update


class SearchTargetLearning(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    target_beta: float = Field(default=0.1, gt=0)
    outcome_blend: float = Field(default=0.5, ge=0, le=1)
    value_coef: float = Field(default=0.5, ge=0)
    logit_z_loss: float = Field(default=1e-4, ge=0)
    tau: float = Field(default=0.01, ge=0)
    epochs: int = Field(default=2, ge=1)


@dataclass(frozen=True)
class SearchScores:
    """Evidence for a label, with one score per world and retained offer."""

    prior: FloatArray  # full legal support before pruning
    actions: list[int]  # original offer indices, one per score column
    values: FloatArray
    raw_value: float


@dataclass(frozen=True)
class SearchTarget(SearchScores):
    observation: BatchRow | SceneRow
    viewer: int
    played_action: int
    decision_index: int  # zero-based position in the live game's action trace
    outcome: int | None = None


def search_policy(
    prior: FloatArray, actions: list[int], q: FloatArray, *, alpha: float, beta: float
) -> FloatArray:
    """Return probabilities in score-column order.

    A uniform magnet on the original legal support or on the retained support
    differs by a constant in the objective, so only retained columns are needed.
    """
    base = prior[actions]
    base /= base.sum()
    return regularized_update(
        base, q, np.full_like(base, 1 / len(base)), alpha=alpha, beta=beta
    )


def distillation_policy(
    prior: FloatArray, actions: list[int], q: FloatArray, *, alpha: float, beta: float
) -> FloatArray:
    """Redistribute only the prior mass for which the teacher has scores."""
    policy = prior.copy()
    policy[actions] = prior[actions].sum() * search_policy(
        prior, actions, q, alpha=alpha, beta=beta
    )
    return policy


def cross_fitted_value(
    prior: FloatArray,
    actions: list[int],
    scores: FloatArray,
    *,
    alpha: float,
    beta: float,
) -> float:
    """Score the distribution from one world half on the other half's Q."""
    a, b = (half.mean(axis=0) for half in np.array_split(scores, 2))
    pa = search_policy(prior, actions, a, alpha=alpha, beta=beta)
    pb = search_policy(prior, actions, b, alpha=alpha, beta=beta)
    return float((pa @ b + pb @ a) / 2)


def held_out_q_gain(
    prior: FloatArray,
    actions: list[int],
    fit: FloatArray,
    judge: FloatArray,
    *,
    alpha: float,
    beta: float,
) -> float:
    """Compare the fitted policy to the restricted prior on disjoint judge worlds."""
    base = prior[actions]
    base /= base.sum()
    policy = search_policy(prior, actions, fit.mean(axis=0), alpha=alpha, beta=beta)
    return float((policy - base) @ judge.mean(axis=0))


def paired_game_gain(
    differences: Sequence[float], game_seeds: Sequence[int]
) -> tuple[float, float | None]:
    """Weight each sampled game equally and estimate SE across game means."""
    by_game = defaultdict(list)
    for gain, seed in zip(differences, game_seeds, strict=True):
        by_game[seed].append(gain)
    means = [fmean(values) for values in by_game.values()]
    return fmean(means), stdev(means) / sqrt(len(means)) if len(means) > 1 else None


def search_target_quality(
    targets: Sequence[SearchScores],
    *,
    alpha: float,
    target_beta: float,
    entropy_betas: tuple[float, ...],
) -> dict[str, float | int]:
    """Assess the student's targets across independent world halves."""
    agreements = overrides = override_agreements = reproducible_overrides = 0
    gap_se = []
    discarded_mass = []
    kl = value_delta = gain = top_gain = 0.0
    top_comparisons = 0
    entropy = dict.fromkeys(entropy_betas, 0.0)
    for target in targets:
        prior, actions, values = target.prior, target.actions, target.values
        q = values.mean(axis=0)
        policy = distillation_policy(prior, actions, q, alpha=alpha, beta=target_beta)
        raw_top, label_top = int(prior.argmax()), int(policy.argmax())
        fit, judge = np.array_split(values, 2)
        q_fit, q_judge = fit.mean(0), judge.mean(0)
        fit_top, judge_top = (
            int(
                distillation_policy(
                    prior, actions, half, alpha=alpha, beta=target_beta
                ).argmax()
            )
            for half in (q_fit, q_judge)
        )
        agreements += fit_top == judge_top
        if label_top != raw_top:
            overrides += 1
            override_agreements += fit_top == judge_top
            reproducible_overrides += fit_top == judge_top == label_top

        # Both columns see the same worlds. Pair before estimating noise so
        # shared world difficulty cancels instead of inflating the gap SE.
        top, second = np.argsort(-q, kind="stable")[:2]
        gap = values[:, top] - values[:, second]
        gap_se.append(gap.std(ddof=1) / np.sqrt(len(gap)))
        discarded_mass.append(1 - prior[actions].sum())
        gain += (
            held_out_q_gain(prior, actions, fit, judge, alpha=alpha, beta=target_beta)
            + held_out_q_gain(prior, actions, judge, fit, alpha=alpha, beta=target_beta)
        ) / 2
        if all(action in actions for action in (raw_top, fit_top, judge_top)):
            raw_col, fit_col, judge_col = map(
                actions.index, (raw_top, fit_top, judge_top)
            )
            top_gain += (
                q_judge[fit_col] - q_judge[raw_col] + q_fit[judge_col] - q_fit[raw_col]
            ) / 2
            top_comparisons += 1
        support = policy > 0
        kl += float(
            policy[support] @ (np.log(policy[support]) - np.log(prior[support]))
        )
        value_delta += abs(
            cross_fitted_value(prior, actions, values, alpha=alpha, beta=target_beta)
            - target.raw_value
        )
        for temp in entropy:
            p = distillation_policy(prior, actions, q, alpha=alpha, beta=temp)
            p = p[p > 0]
            entropy[temp] -= float(p @ np.log(p))

    n = len(targets)
    return {
        "split_half_agreement": agreements / n,
        "override_roots": overrides,
        "override_rate": overrides / n,
        **(
            {"override_split_half_agreement": override_agreements / overrides}
            if overrides
            else {}
        ),
        "reproducible_overrides": reproducible_overrides,
        "median_top_two_gap_se": float(np.median(gap_se)),
        "mean_top_two_gap_se": float(np.mean(gap_se)),
        "mean_discarded_prior_mass": float(np.mean(discarded_mass)),
        "max_discarded_prior_mass": float(max(discarded_mass)),
        "held_out_q_gain": gain / n,
        **(
            {"held_out_top_q_gain": top_gain / top_comparisons}
            if top_comparisons
            else {}
        ),
        "kl_search_to_raw": kl / n,
        "abs_value_delta": value_delta / n,
        **{f"entropy_beta_{temp:g}": total / n for temp, total in entropy.items()},
    }


def search_target_loss(
    logits: Tensor,
    value: Tensor,
    valid: Tensor,
    policy_target: Tensor,
    value_target: Tensor | None,
    reference: Tensor | None,
    learning: SearchTargetLearning,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return loss, cross-entropy and MSE over the minibatch (all float32)."""
    logs, partition = rl.policy_logs_and_partition(logits.float(), valid)
    rl.require_finite("nonfinite_search_critic", value=value)
    cross_entropy = -(policy_target * logs.masked_fill(~valid, 0)).sum(-1).mean()
    loss = cross_entropy + learning.logit_z_loss * partition.square().mean()
    if reference is not None:
        loss = (
            loss
            + learning.tau
            * rl.reverse_kl(logs, rl.reference_logs(reference, valid), valid).mean()
        )
    # Leave the critic disconnected, not just multiplied by zero. Adam can
    # move parameters with zero gradients via momentum from earlier RL steps.
    if value_target is None:
        value_loss = logits.new_zeros((), dtype=torch.float32)
    else:
        value_loss = (value.float() - value_target).square().mean()
        loss = loss + learning.value_coef * value_loss
    return loss, cross_entropy, value_loss


def _target_inputs(
    learner: Learner[ActorCritic | ScenePolicy],
    observations: Sequence[BatchRow] | Sequence[SceneRow],
    layout: InferenceLayout | None,
) -> tuple[Prepared[Tensor], np.ndarray | SceneRows]:
    """Prepare differentiable inputs, and the host rows the reference reads."""
    agent, device = learner.agent, learner.device
    if isinstance(agent, ScenePolicy):
        capacity = agent.observation_space.settings.max_actions
        rows = SceneRows(tuple(observations), capacity)
        return on_device(agent.prepare(rows), device), rows
    batch = observations[0][0].gather(observations)
    return on_device(agent.prepare(batch, layout=layout), device), batch


def _graph_spans(
    learner: Learner[ActorCritic | ScenePolicy],
    observations: Sequence[BatchRow] | Sequence[SceneRow],
) -> list[tuple[int, int]]:
    """Split a Scene minibatch that exceeds the learner's forward budgets."""
    count = len(observations)
    if not isinstance(learner.agent, ScenePolicy):
        return [(0, count)]
    return execution_spans(
        count,
        learner.execution_rows or count,
        (
            np.array([row.node_count for row in observations]),
            learner.execution_nodes,
        ),
        (
            np.array([row.edge_count for row in observations]),
            learner.execution_edges,
        ),
    )


def update_search_target_iteration(
    learner: Learner[ActorCritic | ScenePolicy],
    targets: Sequence[SearchTarget],
    learning: SearchTargetLearning,
    rng: np.random.Generator,
    *,
    alpha: float,
    learning_rate: float,
    max_grad_norm: float,
    minibatch_rows: int,
    layout: InferenceLayout | None,
    warmup_steps: int = 0,
) -> dict[str, float | int]:
    """Derive detached targets once, then step Adam over shuffled minibatches."""
    agent = learner.agent
    capacity = (
        agent.observation_space.settings.max_actions
        if isinstance(agent, ScenePolicy)
        else targets[0].observation[0].layout.limits.actions
    )
    policy = np.zeros((len(targets), capacity), dtype=np.float32)
    value = np.empty(len(targets), dtype=np.float32) if learning.value_coef else None
    beta = learning.target_beta
    for row, target in enumerate(targets):
        policy[row, : len(target.prior)] = distillation_policy(
            target.prior,
            target.actions,
            target.values.mean(axis=0),
            alpha=alpha,
            beta=beta,
        )
        if value is not None:
            if target.outcome is None:
                raise ValueError("search targets require a completed game")
            search_value = cross_fitted_value(
                target.prior, target.actions, target.values, alpha=alpha, beta=beta
            )
            value[row] = (
                1 - learning.outcome_blend
            ) * search_value + learning.outcome_blend * target.outcome

    totals = np.zeros(4, dtype=np.float64)
    steps = 0
    ramp = min(warmup_steps, learning.epochs * ceil(len(targets) / minibatch_rows))
    device = learner.device
    for _ in range(learning.epochs):
        order = rng.permutation(len(targets))
        for start in range(0, len(targets), minibatch_rows):
            indices = order[start : start + minibatch_rows]
            observations = [targets[row].observation for row in indices]
            spans = _graph_spans(learner, observations)
            split = len(spans) > 1
            sums = torch.zeros(3, device=device)
            for chunk, (first, last) in enumerate(spans):
                chunk_rows = indices[first:last]
                prepared, host_rows = _target_inputs(
                    learner, observations[first:last], layout
                )
                reference = (
                    torch.from_numpy(
                        reference_distribution(host_rows, "action_type_uniform")
                    ).to(device)
                    if learning.tau
                    else None
                )
                policy_target = torch.from_numpy(policy[chunk_rows]).to(device)
                value_target = (
                    torch.from_numpy(value[chunk_rows]).to(device)
                    if value is not None
                    else None
                )
                with (
                    eager_forward() if len(chunk_rows) == 1 else nullcontext(),
                    learner.forward_precision(),
                ):
                    if isinstance(agent, ScenePolicy):
                        logits, scores = agent.forward_distribution(prepared)
                        scores = scores[:, 0]
                    else:
                        logits, scores = agent(prepared)
                loss, ce, mse = search_target_loss(
                    logits,
                    scores,
                    prepared.legal,
                    policy_target,
                    value_target,
                    reference,
                    learning,
                )
                # Every term is a row mean, so row shares sum to the minibatch's.
                if split:
                    share = len(chunk_rows) / len(indices)
                    loss, ce, mse = loss * share, ce * share, mse * share
                    learner.accumulate(loss, first=chunk == 0)
                sums += torch.stack([loss.detach(), ce.detach(), mse.detach()])
            steps += 1
            rate = learning_rate * steps / ramp if steps < ramp else learning_rate
            norm = learner.step(
                loss, max_grad_norm, learning_rate=rate, accumulated=split
            )
            totals += [*sums.tolist(), norm.item()]
    return {
        **dict(
            zip(
                ("loss", "policy_ce", "value_mse", "gradient_norm"),
                totals / steps,
                strict=True,
            )
        ),
        "optimizer_steps": steps,
        "optimizer_exposures": len(targets) * learning.epochs,
        "learning_rate": rate,
    }
