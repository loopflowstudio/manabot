"""Bounded damped-policy recipe for training continuation fixtures."""

from collections.abc import Mapping

import numpy as np
import torch

from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.policy.checkpoint import PolicyCheckpoint, from_torch_state
from manabot.policy.protocol import BackendPolicy
from manabot.recipes import baseline
from manabot.training.loops.self_play import SelfPlay
from manabot.training.rollout.collection import (
    RolloutBatch,
    close_collector,
    collect,
    open_collector,
)
from manabot.training.rollout.numerics import CollectionSession
import managym


def bounded_self_play() -> SelfPlay:
    return baseline.settings(baseline.BaselineConfig(device="cpu")).model_copy(
        update={
            "streams": 2,
            "transitions": 8,
            "learning_seats": "one",
            "batch_closure": "exact-quota",
            "bucketed_shapes": True,
            "checkpoint_every": 1,
        }
    )


def same_arrays(
    left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]
) -> None:
    assert left.keys() == right.keys()
    for name, array in left.items():
        np.testing.assert_array_equal(array, right[name], strict=True, err_msg=name)


def policy_weights(agent: ActorCritic) -> PolicyCheckpoint:
    return from_torch_state(
        agent.config,
        agent.observation_space.config,
        {name: tensor.numpy().copy() for name, tensor in agent.state_dict().items()},
        parameter_names=dict(agent.named_parameters()),
        readings=agent.readings,
    )


def self_play_batch(
    policy: BackendPolicy,
    match: Match,
    numerics: CollectionSession,
    decisions: int,
    *,
    num_envs: int = 2,
) -> RolloutBatch:
    collector = open_collector(
        policy.observation_space,
        match,
        Reward(RewardConfig()),
        num_envs=num_envs,
        opponent_mode="self",
        learning_seats="one",
        batch_closure="exact-quota",
        numerics=numerics,
    )
    try:
        return collect(collector, policy, decisions)
    finally:
        close_collector(collector)


def legacy_capture(
    *, seed: int, num_envs: int, decisions: int
) -> tuple[PolicyCheckpoint, RolloutBatch]:
    torch.manual_seed(seed)
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            value_aggregation="masked_mean",
            world=managym.WORLD_SETUP,
        ),
    )
    return policy_weights(agent), self_play_batch(
        agent,
        Match(),
        TorchCollectionSession(device="cpu", seed=0),
        decisions,
        num_envs=num_envs,
    )
