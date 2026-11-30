"""Observation admission: checked once where observations enter, never in forward."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import pytest
import torch

import manabot.backends.torch as torch_backend
from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationBuffers, ObservationSpace
from manabot.infra.config import RewardConfig
from manabot.policy import admission
from manabot.policy.buckets import BucketedObservation
from manabot.policy.prepare import PackedBuffers, PackedInput, PackedOptions
from manabot.training.learning import DampedPolicyLearning, Learning
from manabot.training.rollout.collection import (
    RolloutBatch,
    collect,
    open_collector,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.ppo import update_iteration
import managym
from tests.model.policy_fixture import recipe
from tests.model.prepared_routes import device_input, host_inputs


def _policy(*, history: bool = True) -> tuple[ActorCritic, RolloutBatch]:
    torch.set_num_threads(1)
    torch.manual_seed(299)
    config = recipe()
    config.agent.value_aggregation = "masked_mean"
    if history:
        config.observation.policy_history_version = 1
        config.agent.recent_events = True
    space = ObservationSpace(config.observation)
    agent = ActorCritic(space, config.agent).eval()
    collector = open_collector(
        space,
        Match(config.match),
        Reward(RewardConfig()),
        num_envs=2,
        seed=91,
        opponent_mode="self",
        numerics=TorchCollectionSession(device="cpu", seed=91, precision="float32"),
    )
    return agent, collect(collector, agent, 8)


def _observation(batch: RolloutBatch) -> dict[str, torch.Tensor]:
    rows = batch.observations(np.arange(batch.actions.size))
    return {
        key: torch.from_numpy(value).float()
        if key == "action_focus"
        else torch.from_numpy(value)
        for key, value in rows.observation.items()
    }


def test_forward_rejects_unadmitted_and_foreign_observations() -> None:
    agent, batch = _policy()
    obs = _observation(batch)
    with pytest.raises(TypeError, match="Prepared"):
        agent(obs)
    with pytest.raises(TypeError, match="Prepared"):
        agent.get_action_and_value(obs)
    admitted = device_input(agent, obs)
    # A copy with the same configuration (a restored or bootstrap model) reads it.
    agent(admitted)
    deepcopy(agent)(admitted)
    other = deepcopy(agent)
    other.config = other.config.model_copy(update={"policy_film": True})
    with pytest.raises(ValueError, match="different policy configuration"):
        other(admitted)


@contextmanager
def _validation_reads() -> Iterator[list[str]]:
    """Record host reads that only validation used: scalar and equality reads.

    Compaction keeps nonzero/tolist/cpu reads to choose its work.
    """
    reads: list[str] = []
    patched: list[tuple[object, str, Callable[..., object]]] = [
        (torch.Tensor, "__bool__", torch.Tensor.__bool__),
        (torch.Tensor, "item", torch.Tensor.item),
        (torch, "equal", torch.equal),
    ]

    def recording(name: str, original: Callable[..., object]) -> Callable[..., object]:
        def read(*args: object, **kwargs: object) -> object:
            reads.append(name)
            return original(*args, **kwargs)

        return read

    for owner, name, original in patched:
        setattr(owner, name, recording(name, original))
    try:
        yield reads
    finally:
        for owner, name, original in patched:
            setattr(owner, name, original)


@pytest.mark.parametrize("grad", [False, True])
def test_admitted_forward_performs_no_validation_reads(grad: bool) -> None:
    agent, batch = _policy()
    obs = _observation(batch)
    if grad:
        agent.train()
        admitted = device_input(agent, obs)
        with _validation_reads() as reads:
            agent.forward_distribution(admitted)
    else:
        with PolicyInference(agent) as scope, torch.no_grad():
            prepared = scope.prepare(host_inputs(obs))
            agent(prepared)  # The first forward encodes the cached catalog.
            with _validation_reads() as reads:
                agent(prepared)
    assert reads == []


@pytest.mark.parametrize("rule", ["ppo", "damped"])
def test_learning_admits_each_trained_row_once(
    monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    admit = admission.admit
    packed_input = admission.Spec.packed_input

    def admitted_rows(epochs: int) -> list[int]:
        monkeypatch.setattr(admission, "admit", admit)
        monkeypatch.setattr(admission.Spec, "packed_input", packed_input)
        agent, batch = _policy(history=False)
        rows: list[int] = []

        def counting_checks(
            obs: ObservationBuffers,
            spec: admission.Spec,
            legal: np.ndarray,
            *,
            bucketed: bool,
        ) -> BucketedObservation | None:
            rows.append(len(legal))
            return admit(obs, spec, legal, bucketed=bucketed)

        class CountingInput:
            def __init__(self, plan: PackedInput) -> None:
                self.plan = plan

            def admit(self, obs: managym.ObservationBatch) -> None:
                self.plan.admit(obs)
                rows.append(obs.batch_size)

            def prepare(
                self, obs: managym.ObservationBatch, options: PackedOptions, admit: bool
            ) -> PackedBuffers:
                result = self.plan.prepare(obs, options, admit)
                if admit:
                    rows.append(obs.batch_size)
                return result

        def counting_input(spec: admission.Spec) -> PackedInput:
            return CountingInput(packed_input.__get__(spec))

        monkeypatch.setattr(admission, "admit", counting_checks)
        monkeypatch.setattr(admission.Spec, "packed_input", property(counting_input))
        learner = Learner(agent, "cpu", minibatch_rows=2)
        if rule == "ppo":
            update_iteration(
                torch_backend,
                learner,
                batch,
                Learning(epochs=epochs, minibatches=2),
                0.5,
                np.random.default_rng(3),
            )
        else:
            update_damped_iteration(
                torch_backend,
                learner,
                batch,
                DampedPolicyLearning(gradient="damped_policy"),
                1,
            )
        # Bootstrap rows first, then trained rows in minibatch-sized chunks.
        assert rows[0] == len(batch.next_done)
        assert 0 < sum(rows[1:]) <= batch.actions.size
        return rows

    once = admitted_rows(1)
    if rule == "ppo":
        assert admitted_rows(3) == once
