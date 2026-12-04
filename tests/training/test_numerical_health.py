"""Deterministic numerical controls, including real collection and failed runs.

Set MANABOT_NUMERICS_DEVICE=cuda for the bounded CUDA admission suite. An
explicit unavailable CUDA request fails; CPU results never count as CUDA proof.
"""

from collections.abc import Iterator
import json
import math
import os
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import Tensor

import manabot.backends.torch as torch_backend
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.learner import Learner, gradient_step, set_learning_rate
from manabot.backends.torch.policy import ActorCritic
import manabot.backends.torch.rl as rl
from manabot.backends.torch.rl import (
    NumericalError,
    check_behavior,
    check_probabilities,
    legal_mask,
    policy_logs,
    selected_moves,
)
import manabot.backends.torch.rollout as torch_rollout
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    ObservationConfig,
    RewardConfig,
)
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.training.learning import DampedPolicyLearning, Learning
from manabot.training.rollout.actions import PackedActions
from manabot.training.rollout.collection import (
    close_collector,
    collect,
    open_collector,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.health import (
    BehaviorLogRatioAccumulator,
    NumericalHealth,
    OptimizerHealth,
    batch_health,
    behavior_log_ratio,
)
from manabot.training.updates.objective import damped_policy_loss, minibatch_objective
from manabot.training.updates.ppo import update_iteration
from manabot.training.updates.selection import value_scale
from manabot.verify.text_observation import priority_root
from tests.model.prepared_routes import device_input

DEVICE = os.environ.get("MANABOT_NUMERICS_DEVICE", "cpu")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _runtime() -> Iterator[None]:
    assert DEVICE in {"cpu", "cuda"}
    if DEVICE == "cuda":
        assert torch.cuda.is_available(), "CUDA admission requested without CUDA"
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _tensor(
    values: list[list[float]], *, grad: bool = False, double: bool = False
) -> Tensor:
    return torch.tensor(
        values,
        device=DEVICE,
        dtype=torch.float64 if double else torch.float32,
        requires_grad=grad,
    )


@pytest.mark.parametrize("gap", [0.0, 80.0, 104.0, 1000.0])
def test_extreme_logs_loss_and_gradients_match_double(gap: float) -> None:
    valid = torch.tensor([[True, True, False]], device=DEVICE)
    behavior_logs = policy_logs(_tensor([[0.0, -gap, 900.0]]), valid)
    actions = torch.tensor([0], device=DEVICE)
    check_behavior(behavior_logs, actions, behavior_logs[:, 0], valid)
    # Moving away from concentrated behavior exercises reverse KL on the
    # underflowed alternative, which cannot be recovered from behavior.exp().
    logits = _tensor([[-0.3, 0.4, 900.0]], grad=True)
    reference = _tensor([[0.5, 0.5, 0.0]])
    loss = damped_policy_loss(
        rl,
        logits,
        actions,
        _tensor([[0.7]]).flatten(),
        behavior_logs,
        reference,
        valid,
        clip=0.2,
        collection_kl=0.1,
        tau=0.05,
    )
    loss.sum().backward()
    expected_logits = logits.detach().double().requires_grad_()
    expected = damped_policy_loss(
        rl,
        expected_logits,
        actions,
        _tensor([[0.7]], double=True).flatten(),
        policy_logs(_tensor([[0.0, -gap, 900.0]], double=True), valid),
        reference.double(),
        valid,
        clip=0.2,
        collection_kl=0.1,
        tau=0.05,
    )
    expected.sum().backward()
    torch.testing.assert_close(loss, expected, rtol=2e-6, atol=2e-6)
    assert logits.grad is not None and expected_logits.grad is not None
    torch.testing.assert_close(
        logits.grad.double(), expected_logits.grad, rtol=2e-6, atol=2e-6
    )
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 2] == 0
    if gap >= 104:
        assert behavior_logs.exp()[0, 1] == 0


def test_extreme_sampled_ratio_does_not_overflow_float32() -> None:
    # A float32 subnormal action is still sampleable on a non-flushing kernel.
    logits = _tensor([[0.0, 0.0]], grad=True)
    behavior = _tensor([[0.0, -100.0]])
    loss = damped_policy_loss(
        rl,
        logits,
        torch.tensor([1], device=DEVICE),
        _tensor([[1.0]]).flatten(),
        behavior,
        _tensor([[0.5, 0.5]]),
        torch.ones_like(logits, dtype=torch.bool),
        clip=0.2,
        collection_kl=0.1,
        tau=0,
    )
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "probabilities, invariant",
    [
        ([[float("nan"), 0.5, 0]], "nonfinite_probabilities"),
        ([[-0.1, 1.1, 0]], "negative_probabilities"),
        ([[1.0, 0.0, 0]], "nonpositive_legal_support"),
        ([[0.4, 0.5, 0.1]], "illegal_probability_mass"),
        ([[0.2, 0.2, 0]], "probability_normalization"),
    ],
)
def test_each_original_invariant_is_identified(
    probabilities: list[list[float]], invariant: str
) -> None:
    valid = torch.tensor([[True, True, False]], device=DEVICE)
    with pytest.raises(NumericalError, match=invariant) as caught:
        check_probabilities(_tensor(probabilities), valid, positive=True)
    assert "failed" in caught.value.tensors


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_and_empty_legal_support(bad: float) -> None:
    logits = _tensor([[0.0, bad]])
    with pytest.raises(NumericalError, match="nonfinite_legal_logits"):
        policy_logs(logits, torch.ones_like(logits, dtype=torch.bool))
    with pytest.raises(NumericalError, match="empty_legal_support"):
        policy_logs(logits, torch.zeros_like(logits, dtype=torch.bool))


def test_forced_action_is_finite_with_exact_zero_gradient() -> None:
    logits = _tensor([[1e9, -1e9, 0]], grad=True)
    valid = torch.tensor([[False, True, False]], device=DEVICE)
    logs = policy_logs(logits.detach(), valid)
    loss = damped_policy_loss(
        rl,
        logits,
        torch.tensor([1], device=DEVICE),
        _tensor([[1.0]]).flatten(),
        logs,
        logs.exp(),
        valid,
        clip=0.2,
        collection_kl=0.1,
        tau=0.1,
    )
    loss.sum().backward()
    assert logits.grad is not None and not logits.grad.any()
    assert torch.isfinite(loss).all()


def five_offers() -> ObservationSelection:
    """A real decision with exactly five legal offers, in a five-offer space."""
    env = priority_root(("Plains", "Island", "Swamp", "Mountain"), ())
    obs = env.observation_for_player(env.current_agent_index())
    assert len(obs.action_space.actions) == 5
    space = ObservationSpace(ObservationConfig(max_actions=5))
    return ObservationSelection(space, ((encode_policy_batch(space, [obs]), 0),))


@pytest.mark.parametrize("gap", [87.5, 92.0, 94.75, 103.9, 104.0, 124.0])
def test_behavior_logs_admit_subnormal_and_underflowed_alternatives(gap: float) -> None:
    # Incident 2be568a65518: the unsampled -94.75 alternative's device/host
    # exponentials differed by one subnormal spacing (5046 vs 5047).
    logits = torch.tensor([[0.0, -6.0, -15.0, -93.0, -gap]])
    logs = policy_logs(logits, torch.ones_like(logits, dtype=torch.bool)).numpy()
    obs = five_offers()
    packed = PackedActions.pack(obs, logs, validator=torch_rollout)
    torch_rollout.check_packed(
        packed, np.array([0]), logs[:, 0], action_counts=obs.action_counts
    )
    health = batch_health(packed, np.ones(1), np.ones(1, dtype=bool), actor_only=False)
    weights = np.exp(logs)
    assert health["legal_probability_min"] == float(weights.min())
    assert health["legal_underflow_count"] == int((weights == 0).sum())
    if gap < 104:
        assert 0 < health["legal_probability_min"] < np.finfo(np.float32).tiny
    else:
        assert health["legal_underflow_count"] == 1


def test_behavior_rejects_corrupt_logs_and_actions() -> None:
    valid = torch.tensor([[True, True, False]], device=DEVICE)
    logs = policy_logs(_tensor([[0.0, -104.0, 0.0]]), valid)
    action = torch.tensor([0], device=DEVICE)
    with pytest.raises(NumericalError, match="selected_log_mismatch"):
        check_behavior(logs, action, logs[:, 0] - 1, valid)
    with pytest.raises(NumericalError, match="illegal_sampled_action"):
        check_behavior(logs, action + 2, logs[:, 0], valid)
    with pytest.raises(NumericalError, match="log_normalization"):
        check_behavior(logs - 1, action, logs[:, 0] - 1, valid)


def _health() -> NumericalHealth:
    return NumericalHealth(
        optimizer_steps=0, rejected_steps=0, skipped_steps=0, sampled_steps=0
    )


@pytest.mark.parametrize(
    "mode", ["learning", "zero_rate", "detached", "zero", "invalid"]
)
def test_known_learning_and_ineffective_controls(mode: str) -> None:
    # A fully enumerated two-action reward objective is an exact, low-noise
    # positive learning control. It claims no improvement at playing MTG.
    model = torch.nn.Linear(1, 2, bias=False, device=DEVICE)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0 if mode == "zero_rate" else 0.05
    )
    health = _health()
    observer = OptimizerHealth(health, iteration=1, backend=torch_backend)
    before_rng = torch.get_rng_state().clone()
    valid = torch.ones((2, 2), device=DEVICE, dtype=torch.bool)
    initial = model.weight.detach().clone()
    for _ in range(12):
        logits = model(torch.ones((2, 1), device=DEVICE))
        behavior = policy_logs(logits.detach(), valid)
        loss = (
            damped_policy_loss(
                rl,
                logits,
                torch.arange(2, device=DEVICE),
                torch.tensor([1.0, -1.0], device=DEVICE),
                behavior,
                torch.full_like(logits, 0.5),
                valid,
                clip=0.2,
                collection_kl=0.1,
                tau=0,
            )
            * behavior.exp()[0]
        ).sum()
        if mode == "detached":
            with pytest.raises(NumericalError, match="detached_objective"):
                gradient_step(loss.detach(), model, optimizer, 1.0, recorder=observer)
            assert health["rejected_steps"] == 1
            break
        if mode == "invalid":
            with pytest.raises(NumericalError, match="nonfinite_objective"):
                gradient_step(
                    loss * float("nan"), model, optimizer, 1.0, recorder=observer
                )
            break
        gradient_step(
            loss * 0 if mode == "zero" else loss,
            model,
            optimizer,
            1.0,
            recorder=observer,
        )
    torch.testing.assert_close(torch.get_rng_state(), before_rng)
    if mode == "learning":
        assert model(torch.ones((1, 1), device=DEVICE)).softmax(-1)[0, 0] > 0.7
        assert (
            health["parameter_delta_l2"] > 0 and health["gradient_nonzero_tensors"] > 0
        )
    else:
        torch.testing.assert_close(model.weight, initial)
    if mode == "zero_rate":
        assert health["gradient_norm_before"] > 0 and health["parameter_delta_l2"] == 0
    if mode == "zero":
        assert (
            health["gradient_zero_tensors"] == 1
            and health["gradient_missing_tensors"] == 0
        )


def test_missing_and_frozen_components_and_unsampled_cadence() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)).to(DEVICE)
    model[1].bias.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters())
    health = _health()
    loss = model[0](torch.ones((1, 1), device=DEVICE)).square().mean()
    gradient_step(
        loss,
        model,
        optimizer,
        0.01,
        recorder=OptimizerHealth(health, 1, backend=torch_backend),
    )
    assert health["gradient_missing_tensors"] == 1
    assert health["frozen_parameter_tensors"] == 1
    assert health["gradient_norm_after"] <= 0.010001
    assert health["module_gradient_norm"]["1"] == 0.0
    health = _health()
    gradient_step(
        model(torch.ones((1, 1), device=DEVICE)).square().mean(),
        model,
        optimizer,
        1.0,
        recorder=OptimizerHealth(health, 2, backend=torch_backend),
    )
    assert health["sampled_steps"] == 0 and "parameter_delta_l2" not in health
    assert (
        "module_gradient_norm" not in health and "module_parameter_norm" not in health
    )


def test_module_norms_show_a_single_attention_layer_collapse() -> None:
    extra_attention = [torch.nn.Linear(1, 1, bias=False) for _ in range(7)]
    model = torch.nn.ModuleDict(
        {
            "attention": torch.nn.Linear(1, 1, bias=False),
            "extra_attention": torch.nn.ModuleList(extra_attention),
            "policy_head": torch.nn.Linear(1, 64, bias=False),
        }
    ).to(DEVICE)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    def measure(iteration: int) -> NumericalHealth:
        health = _health()
        loss = torch.stack([p.square().sum() for p in model.parameters()]).sum()
        gradient_step(
            loss,
            model,
            optimizer,
            0.5,
            recorder=OptimizerHealth(health, iteration, backend=torch_backend),
        )
        return health

    first = measure(1)
    with torch.no_grad():
        extra_attention[3].weight.div_(7)
    later = measure(25)
    modules = {*(f"attention_{i}" for i in range(8)), "policy_head"}
    for key, total in (
        ("module_parameter_norm", math.sqrt(72)),
        ("module_gradient_norm", first["gradient_norm_before"]),
    ):
        assert first[key].keys() == later[key].keys() == modules
        assert math.hypot(*first[key].values()) == pytest.approx(total)
        assert later[key]["attention_4"] == pytest.approx(first[key]["attention_4"] / 7)
        for name in modules - {"attention_4"}:
            assert later[key][name] == first[key][name]
        assert math.hypot(*later[key].values()) / total == pytest.approx(1, rel=0.01)
    assert math.hypot(*later["module_gradient_norm"].values()) == pytest.approx(
        later["gradient_norm_before"]
    )


def test_max_module_relative_delta_flags_a_single_module_jump() -> None:
    extra_attention = [torch.nn.Linear(1, 1, bias=False) for _ in range(7)]
    model = torch.nn.ModuleDict(
        {
            "attention": torch.nn.Linear(1, 1, bias=False),
            "extra_attention": torch.nn.ModuleList(extra_attention),
            "policy_head": torch.nn.Linear(1, 64, bias=False),
        }
    ).to(DEVICE)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)
    # Move only attention_4 by 6/7 in a single step while every other module stays put.
    optimizer = torch.optim.SGD(model.parameters(), lr=6.0 / 7.0)
    health = _health()
    loss = extra_attention[3].weight.sum()
    gradient_step(
        loss,
        model,
        optimizer,
        10.0,
        recorder=OptimizerHealth(health, 1, backend=torch_backend),
    )
    assert health["module_parameter_relative_delta_max"] == pytest.approx(6.0 / 7.0)
    assert health["parameter_relative_delta"] == pytest.approx(
        (6.0 / 7.0) / math.sqrt(72)
    )
    assert (
        health["module_parameter_relative_delta_max"]
        > 8 * health["parameter_relative_delta"]
    )


@pytest.mark.parametrize("aggregation", ["value_token", "masked_mean"])
def test_critic_readout_norm_excludes_the_shared_value_token(
    aggregation: Literal["value_token", "masked_mean"],
) -> None:
    torch.manual_seed(252)
    agent = ActorCritic(
        ObservationSpace(), ModelConfig(value_aggregation=aggregation)
    ).to(DEVICE)
    env = priority_root(("Lightning Bolt",), ("Mountain",))
    obs = device_input(agent, env.scenario_refresh())
    optimizer = torch.optim.Adam(agent.parameters())

    def measure(loss: Literal["policy", "value"]) -> NumericalHealth:
        logits, values = agent.forward_distribution(obs)
        valid = obs.legal > 0
        objective = (
            -policy_logs(logits, valid)[:, 0].mean()
            if loss == "policy"
            else values.square().sum()
        )
        health = _health()
        gradient_step(
            objective,
            agent,
            optimizer,
            1e9,
            recorder=OptimizerHealth(health, iteration=1, backend=torch_backend),
        )
        return health

    policy = measure("policy")
    value = measure("value")
    # A policy-only loss never reaches critic-only parameters; a value-only
    # loss does.
    assert policy["gradient_norm_critic_readout"] == 0
    assert value["gradient_norm_critic_readout"] > 0
    if aggregation == "value_token":
        # Actor logits read the token through attention: policy loss reaches it.
        assert policy["gradient_norm_value_token"] > 0
        assert value["gradient_norm_value_token"] > 0
    else:
        assert "gradient_norm_value_token" not in policy


class ExtremeAgent(ActorCritic):
    def forward_distribution(self, obs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        logits, values = super().forward_distribution(obs)
        # Keep real game/observation/learner flow, make one legal alternative
        # numerically vanish in a deterministic regression, not by long training.
        order = torch.arange(logits.shape[-1], device=logits.device)
        return logits - order * 110.0, values


def test_extreme_real_collector_to_learner() -> None:
    torch.manual_seed(213)
    space = ObservationSpace()
    agent = ExtremeAgent(space, ModelConfig(hidden_dim=8, num_attention_heads=2)).to(
        DEVICE
    )
    collector = open_collector(
        space,
        Match(MatchConfig()),
        Reward(RewardConfig()),
        num_envs=2,
        opponent_mode="self",
        # This numerical fixture needs four decisions per stream. Complete-game
        # closure waits for whole games, which this extreme policy can stall.
        learning_seats="one",
        batch_closure="exact-quota",
        numerics=TorchCollectionSession(device=DEVICE, seed=0, precision="float32"),
    )
    batch = collect(collector, agent, 4)
    assert np.isfinite(batch.action_data.log_probabilities).all()
    trainer = Learner(agent, DEVICE, minibatch_rows=collector.num_envs)

    learning = DampedPolicyLearning(
        gradient="damped_policy", advantage_quantile=0, min_advantage=0
    )
    result = update_damped_iteration(torch_backend, trainer, batch, learning, 1)
    assert result["numerical"]["legal_underflow_count"] > 0
    assert (
        result["numerical"]["optimizer_steps"]
        == (batch.actions.size + collector.num_envs - 1) // collector.num_envs
    )
    assert result["numerical"]["parameter_delta_l2"] > 0
    assert all(torch.isfinite(p).all() for p in agent.parameters())
    critic = result["numerical"]["gradient_norm_critic_readout"]
    assert 0 < critic <= result["numerical"]["gradient_norm_before"]
    scale = result["value_scale"]
    # Quantile 0 with no floor keeps every row: the threshold is the least |A|.
    threshold = scale["selection_threshold"]
    assert threshold is not None and scale["floor_binds"] is False
    assert threshold <= result["advantage_abs_mean"]
    assert result["retained"] == result["rows"]
    assert scale["advantage_std"] > 0 and scale["prediction_std"] >= 0


def test_value_scale_reports_target_fit_and_binding_floor() -> None:
    targets = torch.tensor([[1.0, -1.0], [0.5, -0.5]])
    predictions = torch.tensor([[0.5, -0.5], [0.5, -0.5]])
    advantages = torch.tensor([[0.001, -0.002], [0.003, 0.004]])
    scale = value_scale(
        predictions, targets, advantages, kind="quantile", quantile=0.75, minimum=0.01
    )
    # Residual variance 0.125 of target variance 0.625.
    assert scale["explained_variance"] == pytest.approx(0.8)
    assert scale["target_mean"] == 0 and scale["prediction_std"] == 0.5
    assert scale["selection_threshold"] == 0.01 and scale["floor_binds"] is True
    assert not selected_moves(advantages, 0.75, 0.01).any()
    constant = value_scale(
        predictions,
        torch.zeros_like(targets),
        advantages,
        kind="top_count",
        quantile=0.75,
        minimum=0.01,
    )
    assert constant["explained_variance"] is None
    assert constant["selection_threshold"] is None and constant["floor_binds"] is None


@pytest.mark.parametrize("bad", [float("nan"), -1.0, 0.5])
def test_mask_corruption_is_not_reinterpreted_as_legality(bad: float) -> None:
    with pytest.raises(NumericalError, match="invalid_action_mask"):
        legal_mask(_tensor([[1.0, bad]]))


@pytest.mark.parametrize("precompute", [False, True])
def test_nonfinite_learner_logits_use_incident_error(precompute: bool) -> None:
    valid = torch.tensor([[True, True]], device=DEVICE)
    logs = policy_logs(_tensor([[0.0, 0.0]]), valid) if precompute else None
    with pytest.raises(NumericalError, match="nonfinite_legal_logits"):
        damped_policy_loss(
            rl,
            _tensor([[float("nan"), 0.0]]),
            torch.tensor([0], device=DEVICE),
            _tensor([[1.0]]).flatten(),
            _tensor([[0.5, 0.5]]).log(),
            _tensor([[0.5, 0.5]]),
            valid,
            clip=0.2,
            collection_kl=0.1,
            tau=0.1,
            logs=logs,
        )


def test_precomputed_policy_logs_do_not_skip_sampled_action_check() -> None:
    logits = _tensor([[0.0, 0.0]])
    valid = torch.tensor([[True, False]], device=DEVICE)
    logs = policy_logs(logits, valid)
    with pytest.raises(ValueError, match="sampled action is not legal"):
        minibatch_objective(
            rl,
            logits,
            _tensor([[0.0]]),
            valid,
            actions=torch.tensor([1], device=DEVICE),
            advantages=_tensor([[1.0]]).flatten(),
            value_targets=_tensor([[0.0]]).flatten(),
            behavior_logs=logs,
            reference=_tensor([[1.0, 0.0]]),
            actor_mask=valid[:, 0],
            categorical=False,
            clip=0.2,
            collection_kl=0.1,
            tau=0.1,
            logs=logs,
        )


def test_nonfinite_gradient_rejects_before_adam() -> None:
    model = torch.nn.Linear(1, 1, bias=False, device=DEVICE)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Adam(model.parameters())
    health = _health()
    loss = model.weight.sqrt().sum()  # finite loss, infinite derivative at zero
    with pytest.raises(NumericalError, match="nonfinite_gradients") as caught:
        gradient_step(
            loss,
            model,
            optimizer,
            1.0,
            recorder=OptimizerHealth(health, 1, backend=torch_backend),
        )
    assert caught.value.health["rejected_steps"] == 1
    assert "module_gradient_norm" not in caught.value.health
    assert not optimizer.state
    assert torch.isfinite(model.weight).all()


def test_post_step_refusal_keeps_the_clipped_gradient_sample() -> None:
    model = torch.nn.Linear(1, 1, bias=False, device=DEVICE)
    with torch.no_grad():
        model.weight.fill_(2.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=float("inf"))
    health = _health()
    with pytest.raises(
        NumericalError, match="nonfinite_parameters_after_step"
    ) as caught:
        gradient_step(
            model.weight.sum(),
            model,
            optimizer,
            0.5,
            recorder=OptimizerHealth(health, 1, backend=torch_backend),
        )
    assert caught.value.health == health
    assert health["optimizer_steps"] == 0 and health["rejected_steps"] == 1
    assert health["sampled_steps"] == 1
    assert health["gradient_norm_after"] == pytest.approx(0.5, abs=1e-6)
    assert health["module_gradient_norm"] == {"weight": 1.0}
    assert health["module_parameter_norm"] == {"weight": 2.0}
    assert "parameter_delta_l2" not in health
    assert "module_parameter_relative_delta_max" not in health
    health["module_gradient_norm"]["weight"] = 0.0
    health["module_parameter_norm"]["weight"] = 0.0
    assert caught.value.health["module_gradient_norm"] == {"weight": 1.0}
    assert caught.value.health["module_parameter_norm"] == {"weight": 2.0}


def test_optimizer_health_preserves_exact_updates_and_device_rng() -> None:
    model = torch.nn.Linear(2, 2, device=DEVICE)
    control = torch.nn.Linear(2, 2, device=DEVICE)
    control.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    baseline = torch.optim.Adam(control.parameters(), lr=0.01)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if DEVICE == "cuda" else None
    for iteration in (1, 2, 25):
        before = torch.cat(
            [p.detach().flatten() for p in control.parameters()]
        ).double()
        health = _health()
        loss = model(torch.ones((4, 2), device=DEVICE)).square().mean()
        gradient_step(
            loss,
            model,
            optimizer,
            0.5,
            recorder=OptimizerHealth(health, iteration, backend=torch_backend),
        )
        baseline.zero_grad(set_to_none=True)
        control(torch.ones((4, 2), device=DEVICE)).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(
            control.parameters(), 0.5, error_if_nonfinite=True
        )
        baseline.step()
        if iteration in (1, 25):
            after = torch.cat(
                [p.detach().flatten() for p in control.parameters()]
            ).double()
            assert health["parameter_relative_delta"] == pytest.approx(
                float((after - before).norm() / before.norm()), rel=1e-12
            )
    for actual, expected in zip(model.parameters(), control.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
    if cuda_rng is not None:
        torch.testing.assert_close(torch.cuda.get_rng_state(), cuda_rng, rtol=0, atol=0)


def run_health_updates(
    root: Path,
    *,
    updates: int,
    backend_name: Literal["torch", "mlx"] = "mlx",
    resume: bool = False,
    streams: int = 2,
) -> None:
    from manabot.backends import resolve
    from manabot.training.loops.self_play import CLOCKS, self_play
    from tests.fixtures.self_play import bounded_self_play
    from tests.fixtures.training_records import recording

    base = bounded_self_play()
    settings = base.model_copy(
        update={
            "device": "cpu",
            "precision": "float32",
            "streams": streams,
            "transitions": 2,
            "learning": base.learning.model_copy(update={"filter_scope": "actor"}),
        }
    )
    with (
        patch.dict(os.environ, ETUDE_OUT=str(root / "out")),
        recording(
            experiment="health",
            run=backend_name,
            seed=19,
            clocks=CLOCKS,
            directory=root / "track",
            resume=resume,
        ) as run,
    ):
        self_play(settings, run, updates=updates, backend=resolve(backend_name))


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_module_norms_persist_in_sampled_update_metrics(
    tmp_path: Path, backend_name: Literal["torch", "mlx"]
) -> None:
    if backend_name == "mlx":
        pytest.importorskip("mlx.core")
    from etude.train.read import read

    from manabot.reports.update_metrics import updates_from_run
    from manabot.training.panels import ML

    run_health_updates(tmp_path, updates=2, backend_name=backend_name)
    rows = updates_from_run(read(tmp_path / "track", "health", backend_name))
    plotted = {key for panel in ML for key in panel.keys}
    modules: dict[str, set[str]] = {}
    for measure in ("gradient", "parameter"):
        prefix = f"numerical/module_{measure}_norm/"
        norms = {
            key.removeprefix(prefix): float(value)
            for key, value in rows[1].items()
            if key.startswith(prefix)
        }
        modules[measure] = set(norms)
        assert {
            "policy_head",
            "value_head",
            "action_layer",
            "attention_0",
            "attention_1",
        } <= norms.keys()
        assert all(math.isfinite(value) for value in norms.values())
        assert not any(key.startswith(prefix) for key in rows[2])
        assert f"{prefix}policy_head" in plotted and f"{prefix}attention_1" in plotted
        if measure == "gradient":
            assert math.hypot(*norms.values()) == pytest.approx(
                rows[1]["numerical/gradient_norm_before"]
            )
        else:
            assert norms["policy_head"] > 0 and norms["attention_1"] > 0
    assert modules["gradient"] == modules["parameter"]
    assert (
        rows[1]["numerical/module_parameter_relative_delta_max"]
        >= rows[1]["numerical/parameter_relative_delta"]
        > 0
    )
    assert "numerical/module_parameter_relative_delta_max" not in rows[2]
    assert "numerical/module_parameter_relative_delta_max" in plotted


def test_mlx_health_preserves_draws_and_weights(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from etude.train.state import read_state

    run_health_updates(tmp_path / "sampled", updates=2)
    with patch.object(OptimizerHealth, "sampling", return_value=False):
        run_health_updates(tmp_path / "unsampled", updates=2)
    sampled, unsampled = [
        read_state(tmp_path / arm / "out/state") for arm in ("sampled", "unsampled")
    ]
    assert sampled is not None and unsampled is not None
    # Committed native actions, host RNGs and the next private sampling key,
    # along with the raw/EMA weights and Adam state after the next collection.
    assert (sampled.path / "continuation.json").read_bytes() == (
        unsampled.path / "continuation.json"
    ).read_bytes()
    for file in ("learner.safetensors", "sampling.safetensors"):
        expected = mx.load(sampled.path / file)
        actual = mx.load(unsampled.path / file)
        assert expected.keys() == actual.keys()
        if file == "learner.safetensors":
            assert int(expected["adam/step"]) > 0
        for name, value in expected.items():
            np.testing.assert_array_equal(actual[name], value, err_msg=name)


@pytest.mark.parametrize(
    "invariant,adam_steps",
    [("nonfinite_gradients", 0), ("nonfinite_parameters_after_step", 1)],
)
def test_mlx_optimizer_refusal_preserves_last_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invariant: str, adam_steps: int
) -> None:
    mx = pytest.importorskip("mlx.core")
    from etude.train.tracking import Stopped
    from mlx.utils import tree_map

    from manabot.backends.mlx.learner import Learner as MLXLearner
    from manabot.backends.mlx.rl import NumericalError as MLXError

    stop = tmp_path / "stop"
    stop.touch()
    monkeypatch.setenv("ETUDE_STOP_FILE", str(stop))
    with pytest.raises(Stopped):
        run_health_updates(tmp_path, updates=1, streams=17)
    stop.unlink()

    out = tmp_path / "out"
    pointer = out / "state/current.json"
    committed = pointer.read_bytes()
    policies = out / "policies"
    exports = {p: p.read_bytes() for p in policies.iterdir()}
    assert {p.name for p in exports} == {
        "00000000-raw.safetensors",
        "00000000-ema.safetensors",
        "00000000-learner.safetensors",
    }
    if invariant == "nonfinite_gradients":
        gradients = MLXLearner._gradients

        def bad_gradients(learner: MLXLearner, loss: mx.array) -> dict[str, object]:
            return tree_map(lambda g: g * float("nan"), gradients(learner, loss))

        monkeypatch.setattr(MLXLearner, "_gradients", bad_gradients)
    else:
        set_rate = MLXLearner.set_learning_rate
        monkeypatch.setattr(
            MLXLearner,
            "set_learning_rate",
            lambda self, rate: set_rate(self, float("inf")),
        )
    with pytest.raises(MLXError, match=invariant) as caught:
        run_health_updates(tmp_path, updates=1, resume=True, streams=17)
    assert not getattr(caught.value, "__notes__", [])
    (receipt,) = (out / "numerical-incident").glob("*/incident.json")
    info = json.loads(receipt.read_text())
    assert info["invariant"] == invariant
    assert (info["completed_updates"], info["iteration"]) == (0, 1)
    health = info["health"]
    assert health["rejected_steps"] == 1 and health["optimizer_steps"] == 0
    assert health["sampled_steps"] == adam_steps
    assert "parameter_delta_l2" not in health
    assert "module_parameter_relative_delta_max" not in health
    if adam_steps:
        assert 0 < health["gradient_norm_after"] <= health["gradient_norm_before"]
        assert (
            health["module_gradient_norm"].keys()
            == health["module_parameter_norm"].keys()
        )
        assert health["module_parameter_norm"]["attention_0"] > 0
        assert math.hypot(*health["module_gradient_norm"].values()) == pytest.approx(
            health["gradient_norm_before"]
        )
    else:
        assert (
            "module_gradient_norm" not in health
            and "module_parameter_norm" not in health
        )
    assert {Path(p) for p in info["last_valid_exports"]} == exports.keys()
    assert {p: p.read_bytes() for p in policies.iterdir()} == exports
    assert pointer.read_bytes() == committed

    rows = info["tensors"]["batch_layout"]["selected_flat_indexes"]
    evidence = mx.load(receipt.with_name("tensors.safetensors"))
    assert len(rows) == len(evidence["batch/actions"]) == 16
    assert info["tensors"]["logits"]["shape"][0] == 17
    assert evidence["logits"].shape[0] == 16
    np.testing.assert_array_equal(evidence["minibatch_indexes"], rows)
    assert (
        sum(v.nbytes for v in evidence.values())
        <= info["evidence_limit_bytes"]
        == 32 * 1024**2
    )
    prefix = "parameter/" if adam_steps else "gradient/"
    assert any(
        not np.isfinite(np.asarray(value)).all()
        for name, value in evidence.items()
        if name.startswith(prefix)
    )
    state = mx.load(receipt.with_name("state.safetensors"))
    assert int(state["adam.step"]) == adam_steps
    assert sum(v.nbytes for v in state.values()) == info["state_tensor_bytes"]
    assert info["state_tensor_bytes"] <= info["state_limit_bytes"] == 512 * 1024**2


def test_mlx_gradient_sample_counts_leaves_and_separates_value_token() -> None:
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    from manabot.backends.mlx.learner import step_health

    model = nn.Module()
    model.value_readout = nn.Linear(1, 1, bias=False)
    model.value_readout.weight = mx.array([[2.0]])
    for key in ("value_token", "unused", "zero", "tiny", "frozen"):
        setattr(model, key, mx.zeros(1))
    model.freeze(keys="frozen")
    gradients = {
        "value_readout": {"weight": mx.array([[3.0]])},
        "value_token": mx.array([4.0]),
        "zero": mx.zeros(1),
        "tiny": mx.array([1e-30]),  # Its float32 square underflows to zero.
    }
    clipped = tree_map(lambda g: 0.5 * g, gradients)
    sample = step_health(
        gradients,
        clipped,
        model,
        dict(tree_flatten(model.parameters())),
    )
    assert sample == {
        "gradient_norm_before": 5.0,
        "gradient_norm_after": 2.5,
        "gradient_norm_critic_readout": 3.0,
        "gradient_norm_value_token": 4.0,
        "module_gradient_norm": {
            "value_readout": 3.0,
            "value_token": 4.0,
            "unused": 0.0,
            "zero": 0.0,
            "tiny": 0.0,
            "frozen": 0.0,
        },
        "module_parameter_norm": {
            "value_readout": 2.0,
            "value_token": 0.0,
            "unused": 0.0,
            "zero": 0.0,
            "tiny": 0.0,
            "frozen": 0.0,
        },
        "gradient_missing_tensors": 1,
        "gradient_zero_tensors": 1,
        "gradient_nonzero_tensors": 3,
        "frozen_parameter_tensors": 1,
    }


BEHAVIOR_LOG_RATIO_KEYS = (
    "behavior_log_ratio_abs_max",
    "behavior_log_ratio_abs_p99",
    "behavior_log_ratio_abs_mean",
    "behavior_log_ratio_selected_abs_max",
)


def _small_rollout(
    *,
    seed: int = 213,
    opponent_mode: Literal["self", "random"] = "self",
    num_envs: int = 2,
    transitions: int = 6,
) -> tuple[ActorCritic, object]:
    torch.manual_seed(seed)
    space = ObservationSpace()
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2)).to(
        DEVICE
    )
    collector = open_collector(
        space,
        Match(MatchConfig()),
        Reward(RewardConfig()),
        num_envs=num_envs,
        opponent_mode=opponent_mode,
        learning_seats="one",
        batch_closure="exact-quota",
        numerics=TorchCollectionSession(device=DEVICE, seed=0, precision="float32"),
    )
    try:
        batch = collect(collector, agent, transitions)
    finally:
        close_collector(collector)
    return agent, batch


def test_behavior_log_ratio_masks_padding_and_matches_split_chunks() -> None:
    logs = np.array(
        [
            [-0.5, -1.0, -np.inf],
            [-0.2, -1.8, -0.9],
            [-0.1, -np.inf, -np.inf],
        ],
        dtype=np.float32,
    )
    behavior = np.array(
        [
            [-0.5, -1.2, -np.inf],
            [-0.7, -1.8, -1.0],
            [-0.1, -np.inf, -np.inf],
        ],
        dtype=np.float32,
    )
    actions = np.array([0, 2, 0], dtype=np.int64)
    whole = behavior_log_ratio(logs, behavior, actions)
    assert all(np.isfinite(whole[k]) for k in BEHAVIOR_LOG_RATIO_KEYS)
    assert whole["behavior_log_ratio_abs_max"] == pytest.approx(0.5, abs=1e-6)
    assert whole["behavior_log_ratio_selected_abs_max"] == pytest.approx(0.1, abs=1e-6)

    acc = BehaviorLogRatioAccumulator()
    acc.add(logs[:2], behavior[:2], actions[:2])
    acc.add(logs[2:], behavior[2:], actions[2:])
    split = acc.summary()
    assert split == pytest.approx(whole, abs=1e-7)


@pytest.mark.parametrize("rule", ["damped", "ppo"])
def test_behavior_log_ratio_tracks_clean_perturbed_gated_and_two_epoch(
    rule: Literal["damped", "ppo"],
) -> None:
    from copy import deepcopy

    agent, batch = _small_rollout(opponent_mode="random")
    base_state = deepcopy(agent.state_dict())

    def _run(
        *,
        bootstrap: ActorCritic | None,
        epochs: int = 2,
        execution_rows: int | None = None,
        empty: bool = False,
        lr_scale: float = 1.0,
    ) -> dict[str, object]:
        model = deepcopy(agent)
        model.load_state_dict(base_state)
        trainer = Learner(
            model,
            DEVICE,
            minibatch_rows=2,
            execution_rows=execution_rows,
        )
        boot = model if bootstrap is agent else bootstrap
        if rule == "damped":
            cfg = DampedPolicyLearning(
                gradient="damped_policy",
                advantage_quantile=0.0,
                min_advantage=1e9 if empty else 0.0,
                epochs=epochs,
                learning_rate_max=1e-3 * lr_scale,
                learning_rate_scale=0.5 * lr_scale,
            )
            return update_damped_iteration(
                torch_backend, trainer, batch, cfg, 1, bootstrap_agent=boot
            )
        cfg_ppo = Learning(
            horizon=10,
            filter_kind="quantile",
            retained_fraction=1.0,
            min_advantage=1e9 if empty else 0.0,
            epochs=epochs,
            minibatches=2,
        )
        return update_iteration(
            torch_backend,
            trainer,
            batch,
            cfg_ppo,
            0.0,
            np.random.default_rng(7),
            iteration=1,
            bootstrap_agent=boot,
        )

    # 1. Clean current-self / random on 2 epochs (and split execution chunks):
    # first-minibatch-only pre-step drift stays near float32 noise even though
    # later steps and epoch 2 move the weights.
    clean = _run(bootstrap=agent, epochs=2, execution_rows=2)
    health = clean["numerical"]
    assert all(key in health for key in BEHAVIOR_LOG_RATIO_KEYS)
    assert health["behavior_log_ratio_abs_max"] < 1e-5
    assert health["behavior_log_ratio_selected_abs_max"] < 1e-5

    # 2. bootstrap_agent=None also records (direct caller / default current-self).
    implicit = _run(bootstrap=None, epochs=1)
    assert all(key in implicit["numerical"] for key in BEHAVIOR_LOG_RATIO_KEYS)
    assert implicit["numerical"]["behavior_log_ratio_abs_max"] < 1e-5

    # 3. ema-self (distinct bootstrap agent) omits all four keys (never zero).
    ema = deepcopy(agent)
    ema_out = _run(bootstrap=ema, epochs=1)
    assert all(key not in ema_out["numerical"] for key in BEHAVIOR_LOG_RATIO_KEYS)

    # 4. Zero-trained-row update omits all four keys.
    skipped = _run(bootstrap=agent, epochs=1, empty=True)
    assert all(key not in skipped["numerical"] for key in BEHAVIOR_LOG_RATIO_KEYS)

    # 5. Suppress the least likely legal offer in each row before step 1.
    # This changes the distribution on any row with multiple choices.
    class PerturbedPolicy(ActorCritic):
        def forward_distribution(self, obs: Prepared[Tensor]) -> tuple[Tensor, Tensor]:
            logits, values = super().forward_distribution(obs)
            least_likely = logits.masked_fill(~obs.legal, torch.inf).argmin(
                dim=1, keepdim=True
            )
            return logits.scatter_add(
                1, least_likely, -torch.ones_like(logits[:, :1])
            ), values

    perturbed = PerturbedPolicy(agent.observation_space, agent.config).to(DEVICE)
    perturbed.load_state_dict(base_state)
    trainer = Learner(perturbed, DEVICE, minibatch_rows=2)
    if rule == "damped":
        drift = update_damped_iteration(
            torch_backend,
            trainer,
            batch,
            DampedPolicyLearning(
                gradient="damped_policy", advantage_quantile=0.0, min_advantage=0.0
            ),
            1,
            bootstrap_agent=perturbed,
        )["numerical"]
    else:
        drift = update_iteration(
            torch_backend,
            trainer,
            batch,
            Learning(
                horizon=10,
                filter_kind="quantile",
                retained_fraction=1.0,
                min_advantage=0.0,
                epochs=1,
                minibatches=2,
            ),
            0.0,
            np.random.default_rng(7),
            iteration=1,
            bootstrap_agent=perturbed,
        )["numerical"]
    assert drift["behavior_log_ratio_abs_max"] > 1e-2
    assert drift["behavior_log_ratio_abs_mean"] > 0.0
    assert (
        drift["behavior_log_ratio_abs_mean"]
        <= drift["behavior_log_ratio_abs_p99"]
        <= drift["behavior_log_ratio_abs_max"]
    )


@pytest.mark.parametrize("rule", ["damped", "ppo"])
def test_behavior_log_ratio_preserved_on_first_step_numerical_error(
    rule: Literal["damped", "ppo"],
) -> None:
    agent, batch = _small_rollout()
    trainer = Learner(agent, DEVICE, minibatch_rows=2)
    # Force nonfinite_parameters_after_step on step 0 via infinite learning rate.
    with patch(
        "manabot.backends.torch.learner.set_learning_rate",
        side_effect=lambda optimizer, _rate: set_learning_rate(optimizer, float("inf")),
    ):
        with pytest.raises(
            NumericalError, match="nonfinite_parameters_after_step"
        ) as caught:
            if rule == "damped":
                update_damped_iteration(
                    torch_backend,
                    trainer,
                    batch,
                    DampedPolicyLearning(
                        gradient="damped_policy",
                        advantage_quantile=0.0,
                        min_advantage=0.0,
                    ),
                    1,
                    bootstrap_agent=agent,
                )
            else:
                update_iteration(
                    torch_backend,
                    trainer,
                    batch,
                    Learning(
                        horizon=10,
                        filter_kind="quantile",
                        retained_fraction=1.0,
                        min_advantage=0.0,
                        epochs=1,
                        minibatches=2,
                    ),
                    0.0,
                    np.random.default_rng(7),
                    iteration=1,
                    bootstrap_agent=agent,
                )
    assert all(key in caught.value.health for key in BEHAVIOR_LOG_RATIO_KEYS)
    assert caught.value.health["optimizer_steps"] == 0
    assert caught.value.health["rejected_steps"] == 1


def test_packed_minibatch_rows_and_optional_max_log_ratio_guard() -> None:
    from copy import deepcopy

    agent, batch = _small_rollout(num_envs=2, transitions=6)
    default_cfg = DampedPolicyLearning(
        gradient="damped_policy", advantage_quantile=0.0, min_advantage=0.0
    )
    assert default_cfg.model_dump()["minibatch_rows"] is None
    assert default_cfg.model_dump()["max_log_ratio"] is None

    packed_cfg = default_cfg.model_copy(update={"minibatch_rows": 6})
    assert packed_cfg.model_dump()["minibatch_rows"] == 6

    unpacked = update_damped_iteration(
        torch_backend,
        Learner(deepcopy(agent), DEVICE, minibatch_rows=2),
        batch,
        default_cfg,
        1,
    )
    packed = update_damped_iteration(
        torch_backend,
        Learner(deepcopy(agent), DEVICE, minibatch_rows=2),
        batch,
        packed_cfg,
        1,
    )
    assert packed["optimizer_exposures"] == unpacked["optimizer_exposures"]
    assert packed["numerical"]["optimizer_steps"] == ((packed["retained"] + 5) // 6)
    assert (
        packed["numerical"]["optimizer_steps"]
        < unpacked["numerical"]["optimizer_steps"]
    )

    # Opt-in max_log_ratio rejects a perturbed policy before stepping.
    perturbed = deepcopy(agent)
    with torch.no_grad():
        for param in perturbed.policy_head.parameters():
            param.add_(1.0)
    guarded_cfg = default_cfg.model_copy(update={"max_log_ratio": 1e-4})
    with pytest.raises(NumericalError, match="log_ratio_abs_max_exceeded") as caught:
        update_damped_iteration(
            torch_backend,
            Learner(perturbed, DEVICE, minibatch_rows=2, execution_rows=1),
            batch,
            guarded_cfg,
            1,
            bootstrap_agent=perturbed,
        )
    assert all(key in caught.value.health for key in BEHAVIOR_LOG_RATIO_KEYS)
    assert caught.value.health["optimizer_steps"] == 0
    assert caught.value.health["rejected_steps"] == 1
