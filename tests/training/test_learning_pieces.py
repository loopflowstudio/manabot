"""Directed checks of the public loss and update-step pieces on small tensors."""

from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy

import pytest
import torch

from manabot.backends.torch.learner import gradient_step, update_ema
from manabot.backends.torch.rl import (
    NumericalError,
    categorical_value_loss,
    clip_fraction,
    entropy,
    expected_outcome,
    policy_logs,
    reference_logs,
    reverse_kl,
    squared_value_loss,
    standardized_advantages,
    transition_gae,
)
from manabot.training.updates.health import (
    NumericalHealth,
    OptimizerHealth,
    StepRecorder,
    StepSample,
)


def test_squared_value_loss_accepts_column_predictions() -> None:
    targets = torch.tensor([1.0, -1.0, 0.0])
    expected = torch.tensor([0.25, 4.0, 0.0])
    flat = torch.tensor([0.5, 1.0, 0.0])
    torch.testing.assert_close(squared_value_loss(flat, targets), expected)
    torch.testing.assert_close(squared_value_loss(flat[:, None], targets), expected)
    with pytest.raises(ValueError):
        squared_value_loss(torch.zeros(2), targets)


def test_categorical_value_loss_is_cross_entropy_against_mixtures() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, -1.0]])
    targets = torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])
    logs = logits.log_softmax(-1)
    expected = torch.stack([-logs[0, 2], -(0.5 * logs[1, 0] + 0.5 * logs[1, 1])])
    torch.testing.assert_close(categorical_value_loss(logits, targets), expected)
    with pytest.raises(ValueError):
        categorical_value_loss(logits[:, :2], targets[:, :2])


def test_entropy_reads_only_legal_offers() -> None:
    valid = torch.tensor([[True, True, False, False], [True, False, False, False]])
    logs = policy_logs(torch.tensor([[0.0, 0.0, 9.0, -9.0], [3.0, 1.0, 0, 0]]), valid)
    torch.testing.assert_close(
        entropy(logs, valid), torch.tensor([torch.log(torch.tensor(2.0)), 0.0])
    )


def test_reference_logs_give_a_finite_reverse_kl_target_on_padding() -> None:
    valid = torch.tensor([[True, True, False]])
    reference = torch.tensor([[0.25, 0.75, 0.0]])
    target = reference_logs(reference, valid)
    torch.testing.assert_close(target, torch.tensor([[0.25, 0.75, 1.0]]).log())
    logs = policy_logs(torch.zeros(1, 3), valid)
    expected = 0.5 * (torch.tensor(0.5 / 0.25).log() + torch.tensor(0.5 / 0.75).log())
    torch.testing.assert_close(reverse_kl(logs, target, valid), expected[None])


def test_clip_fraction_counts_ratios_outside_the_clip_band() -> None:
    ratios = torch.tensor([1.0, 1.1, 1.3, 0.7, 1e6])
    assert clip_fraction(ratios.log(), 0.2) == pytest.approx(0.6)


def test_expected_outcome_is_win_minus_loss() -> None:
    mixtures = torch.tensor([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]])
    torch.testing.assert_close(expected_outcome(mixtures), torch.tensor([0.3, -1.0]))


def _health() -> NumericalHealth:
    return NumericalHealth(
        optimizer_steps=0, rejected_steps=0, skipped_steps=0, sampled_steps=0
    )


def test_transition_gae_refuses_shapes_it_would_broadcast() -> None:
    rewards = torch.zeros(3, 2)
    ends = torch.zeros(3, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"\[T,E\]"):
        transition_gae(rewards, torch.zeros(3, 1), ends, torch.zeros(2), 1.0, 1.0)
    with pytest.raises(ValueError, match=r"\[T,E\]"):
        transition_gae(rewards, torch.zeros(3, 2), ends, torch.zeros(1), 1.0, 1.0)


def test_standardized_advantages_take_statistics_from_the_selected_rows() -> None:
    advantages = torch.tensor([1.0, 3.0, 100.0, -50.0])
    everywhere = standardized_advantages(advantages)
    assert torch.allclose(everywhere.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(everywhere.std(unbiased=False), torch.tensor(1.0))

    selected = torch.tensor([0, 1])
    subset = standardized_advantages(advantages, selected)
    # Mean 2 and population std 1 over the selected rows rescale every row.
    assert torch.equal(subset, torch.tensor([-1.0, 1.0, 98.0, -52.0]))


def test_standardized_advantages_centre_a_constant_batch() -> None:
    advantages = torch.full((5,), 0.25)
    assert torch.equal(standardized_advantages(advantages), torch.zeros(5))


def test_gradient_step_clips_steps_and_records_when_observed() -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    control = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    loss = model(torch.full((1, 2), 10.0)).sum()
    health = _health()
    norm = gradient_step(
        loss,
        model,
        optimizer,
        1.0,
        recorder=OptimizerHealth(health, 1),
    )
    control(torch.full((1, 2), 10.0)).sum().backward()
    expected = torch.nn.utils.get_total_norm([p.grad for p in control.parameters()])
    torch.testing.assert_close(norm, expected)
    # One SGD step of a gradient clipped to unit norm moves parameters by one.
    moved = torch.cat(
        [(a - b).flatten() for a, b in zip(model.parameters(), control.parameters())]
    )
    torch.testing.assert_close(moved.norm(), torch.tensor(1.0))
    assert health["optimizer_steps"] == 1 and health["sampled_steps"] == 1


@pytest.mark.parametrize(
    "readouts", [("value_head", "value_readout"), ("value", "value_node")]
)
@pytest.mark.parametrize("separate_critic_clip", [False, True])
def test_critic_clipping_preserves_the_shared_gradient_budget(
    readouts: tuple[str, str], separate_critic_clip: bool
) -> None:
    model = torch.nn.ModuleDict(
        {name: torch.nn.Linear(1, 1, bias=False) for name in (*readouts, "actor")}
    )
    token = torch.nn.Parameter(torch.zeros(1))
    model.register_parameter("value_token", token)
    first, second = (model[name].weight for name in readouts)
    actor = model["actor"].weight
    loss = (3 * first + 4 * second + 0.5 * actor + 0.75 * token).sum()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    health = _health()

    norm = gradient_step(
        loss,
        model,
        optimizer,
        1.0,
        recorder=OptimizerHealth(health, 1),
        separate_critic_clip=separate_critic_clip,
    )

    global_norm = (25 + 0.5**2 + 0.75**2) ** 0.5
    assert norm.item() == pytest.approx(global_norm)
    assert health["gradient_norm_before"] == pytest.approx(global_norm)
    assert health["gradient_norm_critic_readout"] == pytest.approx(5.0)
    critic_scale = 1 / 5 if separate_critic_clip else 1 / global_norm
    shared_scale = 1 if separate_critic_clip else 1 / global_norm
    for param, expected in (
        (first, 3 * critic_scale),
        (second, 4 * critic_scale),
        (actor, 0.5 * shared_scale),
        (token, 0.75 * shared_scale),
    ):
        assert param.grad is not None
        assert param.grad.item() == pytest.approx(expected)


class _Sections:
    """A recorder for a model with no critic: it only counts what it sees."""

    def __init__(self) -> None:
        self.sections: list[str] = []
        self.sampled_norms: list[float] = []
        self.steps = 0

    def track(self, section: str) -> AbstractContextManager[object]:
        self.sections.append(section)
        return nullcontext()

    def rejecting(self) -> AbstractContextManager[object]:
        return nullcontext()

    def sampling(self) -> bool:
        return not self.sampled_norms

    def record_sample(self, sample: StepSample) -> None:
        if "gradient_norm_before" in sample:
            self.sampled_norms.append(sample["gradient_norm_before"])

    def record_step(self) -> None:
        self.steps += 1


def test_gradient_step_serves_any_model_through_a_recorder() -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.Adam(model.parameters())
    recorder: StepRecorder = _Sections()
    for _ in range(2):
        loss = model(torch.randn(5, 3)).logsumexp(-1).mean()
        gradient_step(loss, model, optimizer, 0.5, recorder=recorder)
    assert isinstance(recorder, _Sections)
    assert recorder.steps == 2 and len(recorder.sampled_norms) == 1
    assert (
        recorder.sections
        == [
            "Backward and gradient clipping",
            "Optimizer step",
        ]
        * 2
    )


def test_gradient_step_refuses_detached_loss_without_stepping() -> None:
    model = torch.nn.Linear(1, 1)
    before = deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    with pytest.raises(NumericalError, match="detached_objective"):
        gradient_step(model(torch.ones(1, 1)).sum().detach(), model, optimizer, 1.0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_update_ema_moves_parameters_by_one_minus_rate() -> None:
    model = torch.nn.Linear(1, 1)
    averaged = deepcopy(model)
    with torch.no_grad():
        model.weight.add_(4.0)
    start = averaged.weight.detach().clone()
    update_ema(averaged, model, rate=0.75)
    torch.testing.assert_close(averaged.weight, start + 1.0)
    with pytest.raises(ValueError):
        update_ema(averaged, model, rate=1.0)


def test_damped_policy_ema_defaults_and_decay_ramp():
    import pytest

    from manabot.training.learning import DampedPolicyLearning, Learning, ema_decay

    damped = DampedPolicyLearning(gradient="damped_policy", min_advantage=0)
    assert (damped.ema, damped.ema_warmup) == (0.99, True)
    assert ema_decay(damped, 0) == pytest.approx(0.1)
    assert ema_decay(damped, 2) == pytest.approx(3 / 12)
    assert ema_decay(damped, 1000) == 0.99
    assert ema_decay(damped, 500) == pytest.approx(501 / 510)
    flat = damped.model_copy(update={"ema_warmup": False})
    assert ema_decay(flat, 0) == 0.99
    with pytest.raises(ValueError):
        ema_decay(Learning(), 0)


def test_counts_ema_age_includes_fork_offset_and_stays_off_the_wire():
    from manabot.training.loops.self_play import Counts

    fresh = Counts(updates=3)
    assert fresh.ema_updates() == 3
    assert "ema_update_offset" not in fresh.model_dump()
    forked = Counts(updates=2, ema_update_offset=1000)
    assert forked.ema_updates() == 1002
    assert "ema_update_offset" not in forked.coordinates()


def test_default_ema_tracks_a_moved_policy_within_fifty_updates() -> None:
    from manabot.training.learning import DampedPolicyLearning, ema_decay

    damped = DampedPolicyLearning(gradient="damped_policy")
    flat = damped.model_copy(update={"ema_warmup": False})

    def retained(learning: DampedPolicyLearning, updates: int) -> float:
        """Weight the initial parameters keep in the average after `updates` blends."""
        kept = 1.0
        for completed in range(updates):
            kept *= ema_decay(learning, completed)
        return kept

    assert retained(damped, 50) < 1e-9
    assert retained(flat, 50) == pytest.approx(0.605, abs=1e-3)
    assert retained(flat.model_copy(update={"ema": 0.999}), 50) == pytest.approx(
        0.951, abs=1e-3
    )
