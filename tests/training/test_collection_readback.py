"""Torch collection admits outputs before committing a sampling group."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
import torch

import manabot.backends.torch.collection as collection
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rl import NumericalError
from manabot.env.match import Match
from manabot.env.memory_store import MemoryStore, PrefixIdentity
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.infra.profiler import Profiler
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.training.rollout.numerics import SampledRows
import managym
from tests.model.test_decision_memory import memory_root, policy
from tests.training.memory_chunks import capacities, chunk_input
from tests.training.test_memory_collection_fold import retained


def _sample(
    scope: collection.CollectionScope, rows: ObservationSelection, pipelined: bool
) -> SampledRows:
    if not pipelined:
        return scope.sample(rows, Profiler(), execution_rows=2)
    with ThreadPoolExecutor(max_workers=1) as worker:
        for infer in scope.prepare_step(rows, Profiler(), cohort=1, execution_rows=2):
            result = worker.submit(infer).result()
    assert result.sampled is not None
    return result.sampled


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "failure",
    [
        "empty_legal_support",
        "nonfinite_legal_logits",
        "nonfinite_legal_logs",
        "nonfinite_collection_values",
    ],
)
@pytest.mark.parametrize("pipelined", [False, True])
def test_rejected_chunk_keeps_diagnostics_and_rng(
    device: str, failure: str, pipelined: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = ObservationSpace()
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, attention_on=False)).to(device)
    env = managym.Env(seed=111)
    env.reset(Match().to_rust())
    batch = managym.encode_observation_batch([env], space.layout)
    tail = batch
    if failure == "empty_legal_support":
        restore, (layout, count, tables) = batch.__reduce__()
        for key in ("actions", "action_focus", "name_candidates"):
            tables[key] = False, bytes(8), b""
        tail = restore(layout, count, tables)
    rows = ObservationSelection(space, ((batch, 0), (batch, 0), (tail, 0)))
    widths: list[int] = []
    forward = agent.forward_distribution

    def corrupt_tail(obs: Prepared[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = forward(obs)
        widths.append(len(logits))
        if len(logits) == 1:
            if failure == "nonfinite_legal_logits":
                logits[:, 0] = torch.nan
            elif failure == "nonfinite_legal_logs":
                logits[:, 0] = torch.finfo(logits.dtype).max
                logits[:, 1] = -torch.finfo(logits.dtype).max
            elif failure == "nonfinite_collection_values":
                values.fill_(torch.nan)
        return logits, values

    monkeypatch.setattr(agent, "forward_distribution", corrupt_tail)
    session = CollectionSession(device=device, seed=17)
    rng = session.snapshot_rng()
    with (
        session.scope(agent) as scope,
        pytest.raises(NumericalError, match=failure) as caught,
    ):
        _sample(scope, rows, pipelined)
    assert widths == [2, 1, 1]
    tensors = caught.value.tensors
    assert tensors["failed"].any() and len(tensors["valid"]) == 1
    if failure == "nonfinite_collection_values":
        assert tensors["values"].isnan().all()
    else:
        assert torch.equal(tensors["observation//legal"], tensors["valid"])
        assert len(tensors["logits"]) == 1
    assert torch.equal(session.snapshot_rng(), rng)


@pytest.mark.parametrize("pipelined", [False, True])
def test_rejected_gru_chunk_diagnoses_from_uncached_history(
    pipelined: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    space, raw = chunk_input(3)
    store = MemoryStore(capacities(space))
    prefix = store.capture(raw, 0, PrefixIdentity("game", 0, "root"))
    rows = retained(raw, [prefix])
    agent = policy(space, "gru", 1)
    forward = agent.forward_distribution
    calls = 0

    def corrupt_values(
        obs: Prepared[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        assert obs.memory is not None and obs.memory.fold is not None
        fold = obs.memory.fold
        assert fold.root_states is None
        if calls == 1:
            retain = fold.retain
            assert retain is not None

            def poison_states(states: torch.Tensor, references: torch.Tensor) -> None:
                retain(torch.full_like(states, torch.nan), references)

            obs = replace(
                obs,
                memory=replace(obs.memory, fold=replace(fold, retain=poison_states)),
            )
        logits, values = forward(obs)
        return logits, values.fill_(torch.nan)

    monkeypatch.setattr(agent, "forward_distribution", corrupt_values)
    session = CollectionSession(device="cpu", seed=17)
    rng = session.snapshot_rng()
    with session.scope(agent) as scope:
        with pytest.raises(
            NumericalError, match="nonfinite_collection_values"
        ) as caught:
            _sample(scope, rows, pipelined)
    assert all(not memory.nodes for memory in scope._cohort_memory)
    assert calls == 2
    assert caught.value.tensors["values"].isnan().all()
    assert torch.equal(session.snapshot_rng(), rng)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pipelined", [False, True])
def test_cuda_collection_defers_sync_until_readback(
    monkeypatch: pytest.MonkeyPatch,
    pipelined: bool,
) -> None:
    space, _ = memory_root()
    env = managym.Env(seed=111, decision_memory=True)
    env.reset(Match().to_rust())
    early = env.clone_env()
    for _ in range(4):
        env.step(0)
    batch = managym.encode_observation_batch([early, env, env], space.layout)
    rows = ObservationSelection(space, tuple((batch, i) for i in range(3)))
    config = ModelConfig(
        world=managym.WORLD_SETUP,
        hidden_dim=16,
        attention_layers=2,
        decision_memory="transformer",
        decision_memory_summaries=1,
        policy_film=True,
        value_aggregation="masked_mean",
        value_kind="categorical_wdl",
    )
    agent = ActorCritic(space, config, bucketed_shapes=True, live_tokens=True).to(
        "cuda"
    )
    session = CollectionSession(device="cuda", seed=17)
    readback = collection.readback
    previous = torch.cuda.get_sync_debug_mode()
    copies = 0

    def allow_readback(*tensors: torch.Tensor) -> tuple[np.ndarray, ...]:
        nonlocal copies
        assert torch.cuda.get_sync_debug_mode() == 2
        copies += 1
        torch.cuda.set_sync_debug_mode(previous)
        return readback(*tensors)

    monkeypatch.setattr(collection, "readback", allow_readback)
    with session.scope(agent) as scope:
        try:
            torch.cuda.set_sync_debug_mode("error")
            sampled = _sample(scope, rows, pipelined)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    assert copies == 1 and sampled.outcomes is not None
    assert sampled.actions.dtype == np.int64
    np.testing.assert_array_equal(
        sampled.logprobs, sampled.log_probabilities[np.arange(3), sampled.actions]
    )
    np.testing.assert_array_equal(
        sampled.values, sampled.outcomes[:, 2] - sampled.outcomes[:, 0]
    )
