"""Admitted checkpoints become trainable on the shared optimizer path."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import BACKEND, load_checkpoint, save_checkpoint
from manabot.backends.torch.learner import Learner, validate_precision
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.state import adam_state, load_adam
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    cuda_bf16_model_supported,
)
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.training.learning import (
    DampedPolicyLearning,
    recommended_training_precision,
)
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.objective import damped_policy_loss
from manabot.training.updates.selection import UpdateDiagnostics
from tests.fixtures.self_play import legacy_capture


def test_checkpoint_admission_restores_training_mode(tmp_path: Path) -> None:
    space = ObservationSpace()
    path = tmp_path / "policy.pt"
    save_checkpoint(
        ActorCritic(space, ModelConfig(hidden_dim=8, num_attention_heads=2)),
        space,
        path,
        player_configs=Match(MatchConfig()).to_rust(),
    )
    admitted, _ = load_checkpoint(str(path))
    assert not admitted.training
    learner = Learner(admitted, "cpu", minibatch_rows=2)
    assert all(module.training for module in learner.agent.modules())
    assert all(group["eps"] == 1e-5 for group in learner.optimizer.param_groups)
    assert isinstance(learner.optimizer, torch.optim.Adam)


@pytest.mark.parametrize(
    ("device", "backend", "model", "expected"),
    [
        # CUDA torch requires attention_on, hidden_dim >= 160, and 8-aligned heads.
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=160, num_attention_heads=5),
            "bf16",
        ),
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=192, num_attention_heads=8),
            "bf16",
        ),
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=256, num_attention_heads=8),
            "bf16",
        ),
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=160, num_attention_heads=8),
            "float32",
        ),
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=128, num_attention_heads=4),
            "float32",
        ),
        (
            "cuda",
            "torch",
            ModelConfig(hidden_dim=160, num_attention_heads=5, attention_on=False),
            "float32",
        ),
        # Torch MPS and CPU stay float32.
        (
            "mps",
            "torch",
            ModelConfig(hidden_dim=256, num_attention_heads=8),
            "float32",
        ),
        (
            "cpu",
            "torch",
            ModelConfig(hidden_dim=256, num_attention_heads=8),
            "float32",
        ),
        # MLX MPS uses hidden_dim >= 160 regardless of head alignment; CPU stays float32.
        (
            "mps",
            "mlx",
            ModelConfig(hidden_dim=160, num_attention_heads=8),
            "bf16",
        ),
        (
            "mps",
            "mlx",
            ModelConfig(hidden_dim=128, num_attention_heads=4),
            "float32",
        ),
        (
            "cpu",
            "mlx",
            ModelConfig(hidden_dim=256, num_attention_heads=8),
            "float32",
        ),
    ],
)
def test_recommended_training_precision(
    device: Literal["cpu", "mps", "cuda"],
    backend: Literal["torch", "mlx"],
    model: ModelConfig,
    expected: str,
) -> None:
    assert recommended_training_precision(device, model, backend=backend) == expected
    if backend == "torch" and device == "cuda":
        assert cuda_bf16_model_supported(model) == (expected == "bf16")


def test_recommended_training_precision_rejects_mlx_cuda() -> None:
    with pytest.raises(ValueError, match="MLX training does not support CUDA"):
        recommended_training_precision(
            "cuda",
            ModelConfig(hidden_dim=160, num_attention_heads=5),
            backend="mlx",
        )


def test_validate_precision_checks_cuda_bf16_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(ValueError, match="not supported on this CUDA device"):
        validate_precision("bf16", torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    validate_precision("bf16", torch.device("cuda"))


@pytest.mark.parametrize("fused", [False, True])
def test_load_adam_restores_and_steps_unfused_and_fused_optimizers(
    fused: bool,
) -> None:
    space = ObservationSpace()
    model = ModelConfig(hidden_dim=8, num_attention_heads=2)
    source = Learner(ActorCritic(space, model), "cpu", minibatch_rows=2)
    source_params = list(source.agent.parameters())
    loss = sum(p.square().sum() for p in source_params)
    loss.backward()
    source.optimizer.step()
    source.optimizer.zero_grad(set_to_none=True)
    saved = adam_state(source, step=1)

    target = Learner(ActorCritic(space, model), "cpu", minibatch_rows=2)
    target_params = list(target.agent.parameters())
    target.optimizer = torch.optim.Adam(target_params, lr=2.5e-4, eps=1e-5, fused=fused)
    load_adam(target, saved)

    for param in target_params:
        entry = target.optimizer.state[param]
        assert entry["step"].device == (param.device if fused else torch.device("cpu"))
        assert float(entry["step"].item()) == 1.0

    # Stepping after restore succeeds without device mismatch for both unfused & fused.
    step_loss = sum(p.square().sum() for p in target_params)
    step_loss.backward()
    target.optimizer.step()
    assert all(
        float(target.optimizer.state[p]["step"].item()) == 2.0 for p in target_params
    )


def test_load_adam_places_step_per_parameter_group() -> None:
    space = ObservationSpace()
    model = ModelConfig(hidden_dim=8, num_attention_heads=2)
    source = Learner(ActorCritic(space, model), "cpu", minibatch_rows=2)
    loss = sum(p.square().sum() for p in source.agent.parameters())
    loss.backward()
    source.optimizer.step()
    saved = adam_state(source, step=1)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    target = Learner(ActorCritic(space, model), device, minibatch_rows=2)
    params = list(target.agent.parameters())
    first_group = params[: len(params) // 2]
    second_group = params[len(params) // 2 :]
    # Mixed optimizer: only the first group requests device-resident step tensors.
    target.optimizer = torch.optim.Adam(
        [
            {"params": first_group, "fused": True},
            {"params": second_group, "fused": False},
        ],
        lr=2.5e-4,
        eps=1e-5,
    )
    load_adam(target, saved)
    for param in first_group:
        assert target.optimizer.state[param]["step"].device == param.device
    for param in second_group:
        assert target.optimizer.state[param]["step"].device == torch.device("cpu")
    step_loss = sum(p.square().sum() for p in params)
    step_loss.backward()
    target.optimizer.step()
    assert all(float(target.optimizer.state[p]["step"].item()) == 2.0 for p in params)


def test_learner_defaults_fused_adam_by_device() -> None:
    space = ObservationSpace()
    model = ModelConfig(hidden_dim=8, num_attention_heads=2)
    cpu_learner = Learner(ActorCritic(space, model), "cpu", minibatch_rows=2)
    assert cpu_learner.optimizer.param_groups[0]["fused"] is False

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    mps_learner = Learner(ActorCritic(space, model), "mps", minibatch_rows=2)
    assert mps_learner.optimizer.param_groups[0]["fused"] is True
    loss = sum(p.square().sum() for p in mps_learner.agent.parameters())
    loss.backward()
    mps_learner.optimizer.step()
    saved = adam_state(mps_learner, step=1)
    reloaded = Learner(ActorCritic(space, model), "mps", minibatch_rows=2)
    load_adam(reloaded, saved)
    step_loss = sum(p.square().sum() for p in reloaded.agent.parameters())
    step_loss.backward()
    reloaded.optimizer.step()
    assert all(
        float(reloaded.optimizer.state[p]["step"].item()) == 2.0
        for p in reloaded.agent.parameters()
    )

    unfused = Learner(
        ActorCritic(space, model), "mps", minibatch_rows=2, fused_adam=False
    )
    assert unfused.optimizer.param_groups[0]["fused"] is False


LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    advantage_quantile=0.5,
    reference_forward_kl=0.002,
    min_advantage=0,
    max_grad_norm=0.01,
)


@pytest.fixture(scope="module")
def captured() -> tuple[PolicyCheckpoint, RolloutBatch]:
    return legacy_capture(seed=7, num_envs=2, decisions=6)


def test_nonfinite_advantage_keeps_the_failed_rows_and_legal_support() -> None:
    backend = BACKEND
    array = backend.arrays.from_numpy
    valid = np.array([[True, False], [True, True]])
    behavior = np.array([[0.0, -np.inf], [-np.log(2), -np.log(2)]], np.float32)
    advantages = np.array([0.5, np.nan], np.float32)
    with pytest.raises(
        backend.rl.NumericalError, match="nonfinite_advantages"
    ) as caught:
        damped_policy_loss(
            backend.rl,
            array(np.zeros_like(behavior)),
            array(np.array([0, 1])),
            array(advantages),
            array(behavior),
            array(np.exp(behavior)),
            array(valid),
            clip=0.2,
            collection_kl=0.1,
            tau=0.05,
        )
    evidence = caught.value.tensors
    for field, expected in {
        "failed": [False, True],
        "valid": valid,
        "advantages": advantages,
    }.items():
        np.testing.assert_array_equal(
            backend.arrays.to_numpy(evidence[field]), expected
        )


# Amplify the nearly zero forward KL so it is measurable in the float32 loss.
@pytest.mark.parametrize(
    ("term", "penalty_weight"), [("reference_forward_kl", 100.0), ("logit_z_loss", 1.0)]
)
def test_actor_filtered_penalty_matches_its_reported_value(
    term: Literal["reference_forward_kl", "logit_z_loss"],
    penalty_weight: float,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    weights, batch = captured
    backend = BACKEND
    # Fresh policy logits are near uniform. Increase their spread so the
    # comparison exercises a KL penalty above float32 cancellation noise.
    policy_readout = "policy_head.2.weight"
    weights = replace(
        weights,
        parameters={
            **weights.parameters,
            policy_readout: 200 * weights.parameters[policy_readout],
        },
    )
    results: list[UpdateDiagnostics] = []
    for coefficient in (0.0, penalty_weight):
        learning = LEARNING.model_copy(
            update={"filter_scope": "actor", term: coefficient}
        )
        _, learner = backend.load(
            weights,
            minibatch_rows=batch.actions.size,
            execution_rows=2,
            bootstrap_rows=1,
        )
        results.append(update_damped_iteration(backend, learner, batch, learning, 1))
    control, regularized = results
    assert 0 < regularized["actor_exposures"] < regularized["critic_exposures"]
    assert regularized[term] == control[term] > 0
    assert regularized["policy_loss"] - control["policy_loss"] == pytest.approx(
        penalty_weight * regularized[term], rel=1e-2
    )
