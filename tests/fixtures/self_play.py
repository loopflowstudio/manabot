"""Small Torch self-play runs and checkpoints for learner and continuation tests."""

from collections.abc import Iterator, Mapping
import os
from pathlib import Path
from unittest.mock import patch

from etude.train.state import RestoredState, read_state
from etude.train.tracking import Stopped, TrainingRun
import numpy as np
import pytest
import torch

from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig, RewardConfig
from manabot.policy.checkpoint import PolicyCheckpoint, from_torch_state
from manabot.recipes import baseline
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import SelfPlay
from manabot.training.rollout.collection import (
    RolloutBatch,
    close_collector,
    collect,
    open_collector,
)
import managym
from tests.fixtures.training_records import recording


def bounded_self_play() -> SelfPlay:
    return baseline.settings(baseline.BaselineConfig(device="cpu")).model_copy(
        update={
            "streams": 2,
            "transitions": 8,
            "learning_seats": "one",
            "batch_closure": "exact-quota",
            "checkpoint_every": 1,
        }
    )


def same_arrays(
    left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]
) -> None:
    assert left.keys() == right.keys()
    for name, array in left.items():
        np.testing.assert_array_equal(array, right[name], strict=True, err_msg=name)


def attempt(root: Path, *, resume: bool = False) -> TrainingRun:
    return recording(
        experiment="test",
        run="portable",
        seed=19,
        clocks=loop.CLOCKS,
        directory=root / "track",
        resume=resume,
    )


def latest(root: Path) -> RestoredState:
    saved = read_state(root / "out/state")
    assert saved is not None
    return saved


def train(
    root: Path,
    settings: SelfPlay,
    *,
    updates: int,
    resume: bool = False,
) -> Path:
    with (
        patch.dict(os.environ, ETUDE_OUT=str(root / "out")),
        attempt(root, resume=resume) as run,
    ):
        return loop.self_play(settings, run, updates=updates)


def stop_after(root: Path, settings: SelfPlay, update: int) -> None:
    stop = root / "stop"
    with (
        patch.dict(os.environ, ETUDE_OUT=str(root / "out"), ETUDE_STOP_FILE=str(stop)),
        pytest.raises(Stopped),
        attempt(root) as run,
    ):
        steps = run.steps

        def request_stop(clock: str, *, to: int) -> Iterator[int]:
            for current in steps(clock, to=to):
                yield current
                if current == update:
                    stop.touch()

        with patch.object(run, "steps", request_stop):
            loop.self_play(settings, run, updates=update + 1)
    assert latest(root).record.at["updates"] == update


def captured_rollout() -> tuple[PolicyCheckpoint, RolloutBatch]:
    """Starting weights and six decisions per stream from one CPU collection."""
    torch.manual_seed(7)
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
    weights = from_torch_state(
        agent.config,
        space.config,
        {name: tensor.numpy().copy() for name, tensor in agent.state_dict().items()},
        parameter_names=dict(agent.named_parameters()),
        readings=agent.readings,
    )
    collector = open_collector(
        space,
        Match(),
        Reward(RewardConfig()),
        num_envs=2,
        opponent_mode="self",
        learning_seats="one",
        batch_closure="exact-quota",
        numerics=CollectionSession(device="cpu", seed=0),
    )
    try:
        return weights, collect(collector, agent, 6)
    finally:
        close_collector(collector)
