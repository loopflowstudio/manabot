"""Independent checks of supplement S3.4 equations 5–6 and MTG boundaries.

The paper's move update uses a clipped likelihood ratio and two reverse KLs.
These analytic checks establish objective fidelity, not equilibrium or strength.
Return tests use the MTG adaptation of consecutive decisions by one learner.
Stored outcome order is loss/draw/win (a permutation of the paper prose order).
"""

from collections.abc import Iterator

import pytest
import torch

import manabot.backends.torch.rl as rl
from manabot.backends.torch.rl import (
    categorical_lambda_returns,
    selected_moves,
)
from manabot.training.updates.objective import damped_policy_loss


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_paired_policy_logs_keep_normalization_at_large_absolute_logits() -> None:
    logits = torch.tensor([[1e8, 1e8, float("nan")]])
    valid = torch.tensor([[True, True, False]])
    logs, partition = rl.policy_logs_and_partition(logits, valid)
    torch.testing.assert_close(logs, rl.policy_logs(logits, valid))
    torch.testing.assert_close(logs.exp(), torch.tensor([[0.5, 0.5, 0.0]]))
    torch.testing.assert_close(partition, torch.tensor([1e8]))


@pytest.mark.parametrize(
    "advantages", [[0.7, -0.3, 0.2], [-0.7, 0.3, -0.2], [0.0, 0.0, 0.0]]
)
def test_enumerated_mixed_policy_gradient(advantages: list[float]) -> None:
    """Integrate sampled-action gradients under the actual behavior distribution."""
    p = torch.tensor([0.65, 0.1, 0.25], dtype=torch.float64)
    behavior = torch.tensor([0.3, 0.4, 0.3], dtype=torch.float64)
    reference = torch.tensor([0.2, 0.2, 0.6], dtype=torch.float64)
    advantage = torch.tensor(advantages, dtype=torch.float64, requires_grad=True)
    logits = p.log().requires_grad_()
    saved_behavior = behavior.expand(3, -1).clone().requires_grad_()
    saved_reference = reference.expand(3, -1).clone().requires_grad_()
    losses = damped_policy_loss(
        rl,
        logits.expand(3, -1),
        torch.arange(3),
        advantage,
        saved_behavior.log(),
        saved_reference,
        torch.ones((3, 3), dtype=torch.bool),
        clip=0.2,
        collection_kl=0.17,
        tau=0.23,
    )
    assert losses.shape == (3,)
    (losses * behavior).sum().backward()

    ratio = p / behavior
    active = ~(
        ((advantage.detach() > 0) & (ratio > 1.2))
        | ((advantage.detach() < 0) & (ratio < 0.8))
    )
    effective = advantage.detach() * active
    expected = p * (-effective + (p * effective).sum())
    for coefficient, target in [(0.17, behavior), (0.23, reference)]:
        log_ratio = (p / target).log()
        expected += coefficient * p * (log_ratio - (p * log_ratio).sum())
    torch.testing.assert_close(logits.grad, expected, rtol=1e-10, atol=1e-12)
    assert advantage.grad is None
    assert saved_behavior.grad is None
    assert saved_reference.grad is None


def test_padding_and_action_permutation_preserve_loss_and_gradient() -> None:
    logits = torch.tensor(
        [[0.3, -0.4, 900.0, 0.7]], dtype=torch.float64, requires_grad=True
    )
    valid = torch.tensor([[True, True, False, True]])
    behavior = torch.tensor([[0.2, 0.5, 0.0, 0.3]], dtype=torch.float64)
    reference = torch.tensor([[0.4, 0.2, 0.0, 0.4]], dtype=torch.float64)
    action = torch.tensor([3])
    advantages = torch.tensor([0.6], dtype=torch.float64)
    original = damped_policy_loss(
        rl,
        logits,
        action,
        advantages,
        behavior.log(),
        reference,
        valid,
        clip=0.2,
        collection_kl=0.1,
        tau=0.05,
    )
    original.sum().backward()
    assert logits.grad is not None
    assert logits.grad[0, 2] == 0
    assert torch.isfinite(logits.grad).all()
    permutation = torch.tensor([3, 2, 0, 1])
    moved_logits = logits.detach()[:, permutation].requires_grad_()
    moved = damped_policy_loss(
        rl,
        moved_logits,
        torch.tensor([0]),
        advantages,
        behavior[:, permutation].log(),
        reference[:, permutation],
        valid[:, permutation],
        clip=0.2,
        collection_kl=0.1,
        tau=0.05,
    )
    moved.sum().backward()
    torch.testing.assert_close(moved, original)
    torch.testing.assert_close(moved_logits.grad, logits.grad[:, permutation])


@pytest.mark.parametrize(
    "bad", [[0.0, 1.0], [0.2, 0.2], [-0.1, 1.1], [float("nan"), 0.5]]
)
@pytest.mark.parametrize("which", ["behavior", "reference"])
def test_invalid_distribution_rejected(bad: list[float], which: str) -> None:
    valid_distribution = torch.tensor([[0.4, 0.6]])
    invalid = torch.tensor([bad])
    with pytest.raises(ValueError):
        damped_policy_loss(
            rl,
            torch.zeros((1, 2)),
            torch.tensor([0]),
            torch.ones(1),
            (invalid if which == "behavior" else valid_distribution).log(),
            invalid if which == "reference" else valid_distribution,
            torch.ones((1, 2), dtype=torch.bool),
            clip=0.2,
            collection_kl=0.1,
            tau=0.05,
        )


def test_mass_on_padding_rejected() -> None:
    with pytest.raises(ValueError):
        damped_policy_loss(
            rl,
            torch.zeros((1, 2)),
            torch.tensor([0]),
            torch.ones(1),
            torch.tensor([[0.9, 0.1]]).log(),
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[True, False]]),
            clip=0.2,
            collection_kl=0.1,
            tau=0.05,
        )


@pytest.mark.parametrize("trace_lambda", [0.0, 0.4, 1.0])
def test_categorical_terminal_reset_and_tail(trace_lambda: float) -> None:
    """A draw cuts the trace; the next episode cannot change its preceding row."""
    probabilities = torch.tensor(
        [
            [[0.2, 0.3, 0.5]],
            [[0.6, 0.1, 0.3]],
            [[0.1, 0.8, 0.1]],
            [[0.2, 0.2, 0.6]],
            [[0.4, 0.4, 0.2]],
        ],
        requires_grad=True,
    )
    bootstrap = torch.tensor([[0.7, 0.2, 0.1]], requires_grad=True)
    rewards = torch.tensor([[0.0], [0.0], [-1.0], [0.0], [0.0]])
    ends = torch.tensor([[False], [True], [True], [False], [False]])
    result = categorical_lambda_returns(
        probabilities, rewards, ends, bootstrap, trace_lambda
    )
    draw = torch.tensor([0.0, 1.0, 0.0])
    loss = torch.tensor([1.0, 0.0, 0.0])
    expected = torch.stack(
        [
            (1 - trace_lambda) * probabilities.detach()[1, 0] + trace_lambda * draw,
            draw,
            loss,
            (1 - trace_lambda) * probabilities.detach()[4, 0]
            + trace_lambda * bootstrap.detach()[0],
            bootstrap.detach()[0],
        ]
    )[:, None]
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result.sum(-1), torch.ones((5, 1)))
    assert torch.all(result >= 0)
    assert not result.requires_grad


def test_terminal_outcomes_ignore_bootstrap_and_other_streams() -> None:
    probabilities = torch.full((1, 3, 3), 1 / 3)
    result = categorical_lambda_returns(
        probabilities,
        torch.tensor([[1.0, -1.0, 0.0]]),
        torch.ones((1, 3), dtype=torch.bool),
        torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        1.0,
    )
    torch.testing.assert_close(result[0], torch.eye(3)[torch.tensor([2, 0, 1])])


def test_quantile_filter_keeps_ties_without_advantage_normalization() -> None:
    advantages = torch.tensor([0.0, -0.2, 0.2, 0.2])
    assert selected_moves(advantages, 0.75, 0.01).tolist() == [False, True, True, True]
    assert not selected_moves(torch.zeros(4), 0.75, 0.01).any()
    assert selected_moves(advantages, 0.75, 0.3).sum() == 0


@pytest.mark.parametrize("gap", [20.0, 120.0])
def test_forward_floor_restores_rare_offers(gap: float) -> None:
    # Two offers of one action type and one of another split the magnet 1:1:2.
    logits = torch.tensor([[gap, 0.0, 0.0, 900.0]], requires_grad=True)
    valid = torch.tensor([[True, True, True, False]])
    magnet = torch.tensor([[0.25, 0.25, 0.5, 0.0]], requires_grad=True)
    args = (
        logits,
        torch.tensor([0]),
        torch.zeros(1),
        magnet.detach().log(),
        magnet,
        valid,
    )
    loss = damped_policy_loss(
        rl, *args, clip=0.2, collection_kl=0, tau=0, reference_forward_kl=0.002
    )
    loss.sum().backward()
    target = magnet.detach()[valid].double()
    legal_logs = logits.detach()[valid].double().log_softmax(0)
    assert loss.item() == pytest.approx(
        0.002 * (target * (target.log() - legal_logs)).sum().item()
    )
    probabilities = logits.detach().masked_fill(~valid, -torch.inf).softmax(-1)
    torch.testing.assert_close(logits.grad, 0.002 * (probabilities - magnet.detach()))
    assert magnet.grad is None
    default = damped_policy_loss(rl, *args, clip=0.2, collection_kl=0.1, tau=0.05)
    explicit = damped_policy_loss(
        rl, *args, clip=0.2, collection_kl=0.1, tau=0.05, reference_forward_kl=0
    )
    assert torch.equal(default, explicit)
    with pytest.raises(ValueError, match="invalid damping coefficients"):
        damped_policy_loss(
            rl, *args, clip=0.2, collection_kl=0, tau=0, reference_forward_kl=-1
        )


@pytest.mark.parametrize("coefficient", [0.0, 0.002])
def test_forward_floor_reopens_two_offer_choice_within_60_steps(
    coefficient: float,
) -> None:
    logits = torch.tensor([[20.0, 0.0]], requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.1)
    magnet = torch.full_like(logits, 0.5)
    valid = torch.ones_like(logits, dtype=torch.bool)
    for _ in range(60):
        optimizer.zero_grad()
        loss = damped_policy_loss(
            rl,
            logits,
            torch.tensor([0]),
            torch.zeros(1),
            logits.detach().log_softmax(-1),
            magnet,
            valid,
            clip=0.2,
            collection_kl=0,
            tau=0.05,
            reference_forward_kl=coefficient,
        )
        loss.sum().backward()
        optimizer.step()
    gap = (logits[0, 0] - logits[0, 1]).item()
    if coefficient:
        assert gap < 9.2
    else:
        assert gap > 9.2


def test_logit_z_loss_penalizes_the_legal_shift_and_masks_padding() -> None:
    logits = torch.tensor(
        [[1.4, -0.6, float("nan")]], dtype=torch.float64, requires_grad=True
    )
    valid = torch.tensor([[True, True, False]])
    behavior = torch.tensor([[0.5, 0.5, 0.0]], dtype=logits.dtype)
    args = (
        rl,
        logits,
        torch.tensor([0]),
        torch.zeros(1),
        behavior.log(),
        behavior,
        valid,
    )
    options = dict(clip=0.2, collection_kl=0.1, tau=0.05)
    coefficient = 1e-4
    default = damped_policy_loss(*args, **options)
    explicit_zero = damped_policy_loss(*args, **options, logit_z_loss=0)
    assert torch.equal(default, explicit_zero)
    regularized = damped_policy_loss(*args, **options, logit_z_loss=coefficient)
    penalty = regularized - default
    legal = logits.detach()[valid]
    partition = legal.logsumexp(0)
    assert penalty.item() == pytest.approx(coefficient * partition.square().item())
    (gradient,) = torch.autograd.grad(penalty.sum(), logits)
    torch.testing.assert_close(
        gradient[valid], 2 * coefficient * partition * legal.softmax(0)
    )
    assert gradient[~valid].item() == 0
    assert gradient.sum().item() == pytest.approx(2 * coefficient * partition.item())
    for invalid in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="invalid damping coefficients"):
            damped_policy_loss(*args, **options, logit_z_loss=invalid)


def test_advantage_scale_changes_only_the_surrogate_gradient() -> None:
    logits = torch.tensor([[0.4, -0.6], [-0.2, 0.3]], requires_grad=True)
    actions = torch.tensor([0, 1])
    advantages = torch.tensor([0.8, -1.2])
    behavior = torch.tensor([[0.6, 0.4], [0.5, 0.5]])
    reference = torch.full_like(behavior, 0.5)
    valid = torch.ones_like(behavior, dtype=torch.bool)
    options = dict(clip=0.2, collection_kl=0.1, tau=0.05, logit_z_loss=1e-4)

    def gradient(advantages: torch.Tensor, scale: float) -> torch.Tensor:
        loss = damped_policy_loss(
            rl,
            logits,
            actions,
            advantages,
            behavior.log(),
            reference,
            valid,
            advantage_scale=scale,
            **options,
        )
        return torch.autograd.grad(loss.sum(), logits)[0]

    regularizers = gradient(torch.zeros_like(advantages), 1.0)
    surrogate = gradient(advantages, 1.0) - regularizers
    assert (surrogate != 0).any() and (regularizers != 0).any()
    torch.testing.assert_close(
        gradient(advantages, 0.35), regularizers + 0.35 * surrogate
    )
