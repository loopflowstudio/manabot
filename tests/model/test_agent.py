"""
test_agent.py

This module provides comprehensive testing for the ManaBot ActorCritic architecture.
Tests are organized into logical groups that mirror the agent's processing pipeline:

1. Basic functionality (forward pass, gradient flow)
2. Component-specific tests (embeddings, attention, action processing)
3. Integration tests (action selection, policy outputs)
4. Numerical stability tests

Each test aims to verify a specific aspect of the agent's behavior while
maintaining robustness to architectural changes.
"""

from contextlib import closing
from dataclasses import replace
import logging

import pytest
import torch
import torch.nn as nn

from manabot.backends.torch.policy import ActorCritic

# Local imports
from manabot.env.failures import RecordedVectorEnv
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, step_buffers
from manabot.infra.config import ModelConfig
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from tests.model.prepared_routes import device_input

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Test Fixtures and Utilities
# -----------------------------------------------------------------------------


@pytest.fixture
def observation_space() -> ObservationSpace:
    """Create an observation space with default hypers (must match Rust encoder)."""
    return ObservationSpace()


@pytest.fixture
def agent_config() -> ModelConfig:
    """Create agent hyperparameters optimized for testing."""
    return ModelConfig(
        hidden_dim=4,  # Small embedding dimension for fast testing
        num_attention_heads=2,  # Multiple heads but keep it small
    )


@pytest.fixture
def agent(
    observation_space: ObservationSpace, agent_config: ModelConfig
) -> ActorCritic:
    """Create an agent instance with controlled randomization."""
    torch.manual_seed(42)  # Ensure reproducible initialization
    return ActorCritic(observation_space, agent_config)


@pytest.fixture
def real_observation(
    observation_space: ObservationSpace, agent: ActorCritic
) -> Prepared[torch.Tensor]:
    """Prepare two real vector decisions for the model."""
    with closing(
        RecordedVectorEnv(num_envs=2, player_policies=("agent", "random"))
    ) as vector:
        vector.set_observation_layout(step_buffers(2), layout=observation_space.layout)
        vector.reset_all_into_buffers(Match().to_rust())
        return device_input(
            agent,
            ObservationSelection(observation_space, tuple(vector.observation_rows())),
        )


# -----------------------------------------------------------------------------
# Basic Functionality Tests
# -----------------------------------------------------------------------------


def test_forward_pass_shapes(
    agent: ActorCritic,
    real_observation: Prepared[torch.Tensor],
    observation_space: ObservationSpace,
):
    """
    Verify that a basic forward pass produces outputs of the correct shape.
    This is our most fundamental sanity check.
    """
    obs = real_observation  # Provided by the real_observation fixture (batch_size=2)

    # Execute forward pass
    logits, value = agent(obs)
    batch_size = obs.batch

    # Check output shapes
    assert logits.shape == (
        batch_size,
        observation_space.config.max_actions,
    ), (
        f"Expected logits shape {(batch_size, observation_space.config.max_actions)}, got {logits.shape}"
    )
    assert value.shape == (batch_size,), (
        f"Expected value shape {(batch_size,)}, got {value.shape}"
    )

    # Check for any degenerate values
    assert not torch.isnan(logits).any(), "NaN in logits"
    assert not torch.isinf(logits).any(), "fInf in logits"
    assert not torch.isnan(value).any(), "NaN in value"
    assert not torch.isinf(value).any(), "Inf in value"


def test_gradient_flow(agent: ActorCritic, real_observation: Prepared[torch.Tensor]):
    """
    Verify that gradients flow properly through the entire network.
    """
    obs = real_observation
    logits, value = agent(obs)
    loss = logits.mean() + value.mean()
    loss.backward()

    # Program and shared-effect reducers keep absent (never zero) gradients
    # until an observation carries a program or an effect record; an opening
    # observation has neither.
    unused = ("facts.program_", "shared_effects.")
    for name, param in agent.named_parameters():
        if name.startswith(unused):
            assert param.grad is None, f"Unexpected gradient for parameter {name}"
            continue
        assert param.grad is not None, f"No gradient for parameter {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in parameter {name}"
        assert not torch.isinf(param.grad).any(), (
            f"Infinite gradient in parameter {name}"
        )


# -----------------------------------------------------------------------------
# Component-Specific Tests
# -----------------------------------------------------------------------------


def test_object_embeddings(
    agent: ActorCritic,
    real_observation: Prepared[torch.Tensor],
    observation_space: ObservationSpace,
) -> None:
    """
    Verify that object embeddings maintain proper dimensionality and masking.
    """
    obs = real_observation
    state = agent._gather_object_embeddings(obs)
    objects, is_agent, validity = state.objects, state.is_agent, state.validity

    expected_objects = (
        2  # Two players
        + observation_space.config.max_cards_per_player * 2  # Cards for both players
        + observation_space.config.max_permanents_per_player
        * 2  # Permanents for both players
        + observation_space.config.max_stack_objects  # One shared stack (v11)
    )
    batch_size = obs.batch
    assert objects.shape == (
        batch_size,
        expected_objects,
        agent.config.hidden_dim,
    ), f"Wrong shape for objects tensor: {objects.shape}"
    assert is_agent.shape == (
        batch_size,
        expected_objects,
    ), f"Wrong shape for is_agent tensor: {is_agent.shape}"
    assert validity.shape == (
        batch_size,
        expected_objects,
    ), f"Wrong shape for validity tensor: {validity.shape}"

    # Players should always be valid
    assert torch.all(validity[:, :2] == 1), "Players should always be valid"

    # Invalid objects should have zero embeddings
    invalid_mask = ~validity.bool()
    if invalid_mask.any():
        assert torch.all(objects[invalid_mask] == 0), (
            "Invalid objects should have zero embeddings"
        )


def test_attention_mechanism(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
) -> None:
    """
    Verify the attention mechanism's behavior and output properties.
    """
    obs = real_observation
    state = agent._gather_object_embeddings(obs)
    objects, is_agent, validity = state.objects, state.is_agent, state.validity
    key_padding_mask = validity == 0
    attended = agent.attention(objects, is_agent, key_padding_mask=key_padding_mask)

    assert attended.shape == objects.shape, (
        f"Attention changed shape from {objects.shape} to {attended.shape}"
    )
    assert not torch.isnan(attended).any(), "NaN in attention output"
    assert not torch.isinf(attended).any(), "Inf in attention output"

    if key_padding_mask.any():
        masked_positions = key_padding_mask.unsqueeze(-1).expand_as(attended)
        assert torch.all(attended[masked_positions] == 0), (
            "Attention leaked through mask"
        )


def test_focus_object_incorporation(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
) -> None:
    """
    Verify that focus objects are correctly incorporated into action representations.
    """
    obs = real_observation
    state = agent._gather_object_embeddings(obs)
    objects, is_agent, validity = state.objects, state.is_agent, state.validity
    key_padding_mask = validity == 0
    post_attention = agent.attention(
        objects, is_agent, key_padding_mask=key_padding_mask
    )

    features = agent._gather_informed_actions(obs, post_attention, state)
    assert features.shape == (len(obs.legal_slots), agent.config.hidden_dim)
    # Read the first focus slot directly so the randomly initialized ReLU
    # cannot mask the effect of a correct gather.
    width = agent.config.hidden_dim
    first, _, last = agent.action_layer.projection
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        nn.init.eye_(first.weight[:, width : 2 * width])
        nn.init.eye_(last.weight)
        last.bias.zero_()

    # Changing a legal focus changes the action feature; absent focus has no
    # dependence on object row zero (the clamped gather location).
    changed = replace(obs, focus_mask=torch.zeros_like(obs.focus_mask))
    absent = agent._gather_informed_actions(changed, post_attention, state)
    mutated = post_attention.clone()
    mutated[:, 0] += 10
    torch.testing.assert_close(
        absent, agent._gather_informed_actions(changed, mutated, state)
    )
    focus_mask = changed.focus_mask.clone()
    focus_mask[:, 0] = 1
    focus = changed.focus.clone()
    focus[:, 0] = obs.legal_batches * state.objects.shape[1]
    changed = replace(changed, focus=focus, focus_mask=focus_mask)
    focused = agent._gather_informed_actions(changed, mutated, state)
    expected = mutated[obs.legal_batches, 0].relu()
    assert torch.count_nonzero(expected) > 0
    torch.testing.assert_close(focused, expected)


# -----------------------------------------------------------------------------
# Action Selection Tests
# -----------------------------------------------------------------------------


def test_action_masking(agent: ActorCritic, real_observation: Prepared[torch.Tensor]):
    """Verify that action masking properly prevents selection of invalid actions."""
    obs = real_observation
    with torch.no_grad():
        action, _, _, _ = agent.get_action_and_value(obs)

    action_mask = obs.legal
    batch_size = action_mask.shape[0]
    for i in range(batch_size):
        chosen_action = action[i].item()
        assert action_mask[i, chosen_action].item() == 1, (
            f"Selected invalid action {chosen_action} in batch {i}"
        )


# -----------------------------------------------------------------------------
# Numerical Stability Tests
# -----------------------------------------------------------------------------


def test_value_estimate_range(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
):
    """
    Verify that value estimates stay within reasonable bounds.
    """
    obs = real_observation
    with torch.no_grad():
        _, value = agent(obs)
    assert not torch.isnan(value).any(), "NaN in value estimates"
    assert not torch.isinf(value).any(), "Inf in value estimates"
    assert torch.all(value > -1000) and torch.all(value < 1000), (
        "Value estimates outside reasonable range"
    )


def test_probability_distribution(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
):
    """
    Verify that action probabilities form a valid distribution.
    """
    obs = real_observation
    with torch.no_grad():
        logits, _ = agent(obs)
        probs = torch.softmax(logits, dim=-1)
    assert not torch.isnan(probs).any(), "NaN in probabilities"
    assert not torch.isinf(probs).any(), "Inf in probabilities"
    assert torch.all(probs >= 0), "Negative probabilities found"
    prob_sums = probs.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums)), (
        "Probabilities do not sum to 1"
    )

    valid_mask = obs.legal.bool()
    invalid_mask = ~valid_mask
    if invalid_mask.any():
        assert torch.all(probs[invalid_mask] == 0), (
            "Non-zero probability for invalid actions"
        )


def test_policy_head_initial_logits(agent: ActorCritic):
    """Final policy layer should have small initial scale for exploration."""
    final_layer = agent.policy_head[2]
    assert isinstance(final_layer, nn.Linear)
    assert final_layer.weight.norm().item() < 0.1


def test_attention_stability(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
) -> None:
    """
    Verify that the attention mechanism produces stable outputs across multiple forward passes.
    """
    obs = real_observation
    state = agent._gather_object_embeddings(obs)
    objects, is_agent, validity = state.objects, state.is_agent, state.validity
    key_padding_mask = validity == 0
    outputs = []
    for _ in range(5):
        attended = agent.attention(objects, is_agent, key_padding_mask=key_padding_mask)
        outputs.append(attended)
    for i in range(1, len(outputs)):
        assert torch.allclose(outputs[0], outputs[i], rtol=1e-5), (
            "Attention outputs not consistent across forward passes"
        )


# -----------------------------------------------------------------------------
# Policy Output Tests
# -----------------------------------------------------------------------------


def test_policy_output_consistency(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor]
):
    """
    Verify consistency between direct forward pass and action sampling interface.
    """
    obs = real_observation
    with torch.no_grad():
        logits_direct, value_direct = agent(obs)
        _, _, _, value_action = agent.get_action_and_value(obs)
    assert torch.allclose(value_direct, value_action), (
        "Inconsistent values between forward and get_action_and_value"
    )


def test_action_entropy(agent: ActorCritic, real_observation: Prepared[torch.Tensor]):
    """
    Verify that action distribution entropy behaves reasonably.
    """
    obs = real_observation
    with torch.no_grad():
        _, _, entropy, _ = agent.get_action_and_value(obs)
    assert torch.all(entropy >= 0), "Negative entropy found"
    valid_actions = obs.legal.sum(dim=-1)
    max_entropy = torch.log(valid_actions)
    assert torch.all(entropy <= max_entropy + 1e-5), (
        "Entropy exceeds theoretical maximum"
    )


def test_categorical_logits(
    agent: ActorCritic, real_observation: Prepared[torch.Tensor], monkeypatch
):
    """Action distribution should be built from logits for numerical stability."""
    call_kwargs = {}
    original_categorical = torch.distributions.Categorical

    class CategoricalSpy(original_categorical):
        def __init__(self, *args, **kwargs):
            call_kwargs.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(torch.distributions, "Categorical", CategoricalSpy)
    with torch.no_grad():
        agent.get_action_and_value(real_observation)

    assert "logits" in call_kwargs
    assert "probs" not in call_kwargs


if __name__ == "__main__":
    pytest.main([__file__])
