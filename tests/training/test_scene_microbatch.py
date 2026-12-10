"""Scene learning splits large boards into chunks without changing the update."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import TorchBackend
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import (
    Edges,
    SceneBlock,
    ScenePolicy,
    _index_add,
)
from manabot.env.match import Match, Reward
from manabot.infra.config import RewardConfig
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.learning import DampedPolicyLearning
from manabot.training.rollout.collection import (
    RolloutBatch,
    close_collector,
    collect,
    open_collector,
)
from manabot.training.updates.damped_policy import (
    _execution_spans,
    update_damped_iteration,
)
from manabot.training.updates.targets import compute_batch_targets


@pytest.fixture(autouse=True)
def float32_cpu() -> Iterator[None]:
    with TorchBackend().runtime.scoped(1, "float32", "cpu"):
        yield


def scene_batch(streams: int, horizon: int) -> tuple[ScenePolicy, RolloutBatch]:
    torch.manual_seed(609)
    space = SceneSpace()
    agent = ScenePolicy(16, 2, depth=2, space=space)
    collector = open_collector(
        space,
        Match(),
        Reward(RewardConfig()),
        num_envs=streams,
        seed=609,
        opponent_mode="self",
        numerics=CollectionSession(device="cpu", seed=609),
    )
    try:
        return agent, collect(collector, agent, horizon)
    finally:
        close_collector(collector)


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({}, [(0, 5)]),
        ({"max_nodes": 8}, [(0, 2), (2, 3), (3, 5)]),
        ({"max_edges": 90}, [(0, 3), (3, 5)]),
        ({"rows": 2, "max_edges": 90}, [(0, 2), (2, 4), (4, 5)]),
        # Row 3 exceeds the node limit by itself and runs alone.
        ({"max_nodes": 6}, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ],
)
def test_execution_spans_respect_every_limit(
    limits: dict[str, int], expected: list[tuple[int, int]]
) -> None:
    arguments = {"rows": 5, "max_nodes": 100, "max_edges": 1000} | limits
    spans = _execution_spans(
        5,
        nodes=np.array([4, 4, 4, 7, 1]),
        edges=np.array([30, 30, 30, 50, 10]),
        **arguments,
    )
    assert spans == expected


@pytest.mark.parametrize("count", [0, 1, 7, 8])
def test_rows_without_graphs_keep_fixed_row_chunks(count: int) -> None:
    assert _execution_spans(count, rows=4, max_nodes=1, max_edges=1) == [
        (start, min(start + 4, count)) for start in range(0, count, 4)
    ]


@pytest.mark.parametrize("limit", ["execution_nodes", "execution_edges"])
def test_learner_rejects_empty_graph_limits(limit: str) -> None:
    with pytest.raises(ValueError, match="graph limits"):
        Learner(ScenePolicy(16, 2, depth=1), "cpu", minibatch_rows=1, **{limit: 0})


@pytest.mark.parametrize("limit", ["execution_nodes", "execution_edges"])
@pytest.mark.parametrize("filter_scope", ["actor", "actor_critic"])
def test_split_update_matches_unsplit_update(
    limit: str,
    filter_scope: Literal["actor", "actor_critic"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, batch = scene_batch(2, 16)
    graphs = batch.observation_selection
    assert isinstance(graphs, SceneRows)
    count = batch.actions.size
    batch = replace(
        batch,
        sample_weight=np.linspace(0.5, 2, count, dtype=np.float32).reshape(
            batch.actions.shape
        ),
    )
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        filter_scope=filter_scope,
        advantage_quantile=0,
        min_advantage=0,
        epochs=3,
        max_grad_norm=0.01,
    )
    full = Learner(deepcopy(agent), "cpu", minibatch_rows=count)
    sizes = graphs.node_counts if limit == "execution_nodes" else graphs.edge_counts
    budget = int(sizes.sum()) // 4
    split = Learner(deepcopy(agent), "cpu", minibatch_rows=count, **{limit: budget})
    targets = compute_batch_targets(full, AdmittedRollout(full.agent, batch), learning)
    if filter_scope == "actor":
        # The actor trains only on early rows, so later chunks are critic-only.
        targets = replace(targets, retained=np.arange(4))

    expected = update_damped_iteration(full, batch, learning, 1, targets=targets)
    chunks: list[int] = []
    accumulate = split.accumulate

    def counted(loss: torch.Tensor, *, first: bool) -> None:
        chunks.append(int(first))
        accumulate(loss, first=first)

    monkeypatch.setattr(split, "accumulate", counted)
    actual = update_damped_iteration(split, batch, learning, 1, targets=targets)

    assert sum(chunks) == 3 and len(chunks) >= 12
    for name, parameter in full.agent.named_parameters():
        torch.testing.assert_close(
            split.agent.get_parameter(name), parameter, atol=2e-6, rtol=1e-4
        )
    for state in split.optimizer.state.values():
        assert state["step"].item() == 3
    for key in (
        "loss",
        "policy_loss",
        "value_loss",
        "gradient_norm",
        "entropy",
        "collection_kl",
        "reference_kl",
        "reference_forward_kl",
        "logit_z_loss",
    ):
        assert actual[key] == pytest.approx(expected[key], abs=2e-6, rel=1e-4), key
    for key in ("optimizer_exposures", "actor_exposures", "critic_exposures"):
        assert actual[key] == expected[key]


@contextmanager
def saved_activations(learner: Learner[ScenePolicy]) -> Iterator[list[int]]:
    """Bytes autograd saves for each backward pass, excluding parameters."""
    parameters = {p.untyped_storage().data_ptr() for p in learner.agent.parameters()}
    passes: list[int] = []
    saved: dict[int, int] = {}

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        # Jagged program attention saves nested tensors, which wrap flat values.
        storage = (tensor.values() if tensor.is_nested else tensor).untyped_storage()
        if storage.data_ptr() not in parameters:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    backward = torch.Tensor.backward

    def measured(tensor: torch.Tensor, *args, **kwargs) -> None:
        passes.append(sum(saved.values()))
        saved.clear()
        backward(tensor, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "backward", measured)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            yield passes


def test_default_budget_splits_only_large_minibatches() -> None:
    agent, batch = scene_batch(8, 256)
    graphs = batch.observation_selection
    assert isinstance(graphs, SceneRows)
    assert graphs.node_counts.sum() > 32_768
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        filter_scope="actor_critic",
        advantage_quantile=0,
        min_advantage=0,
    )

    def peaks(rows: int, **limits: int) -> list[int]:
        learner = Learner(deepcopy(agent), "cpu", minibatch_rows=rows, **limits)
        with saved_activations(learner) as passes:
            result = update_damped_iteration(
                learner,
                batch,
                learning.model_copy(update={"minibatch_rows": rows}),
                1,
            )
        assert result["numerical"]["nonfinite_count"] == 0
        return passes

    # A normal minibatch is one forward and one backward.
    steps = peaks(256)
    assert len(steps) == -(-batch.actions.size // 256)

    whole = peaks(batch.actions.size, execution_nodes=10**9, execution_edges=10**9)
    capped = peaks(batch.actions.size)
    assert len(whole) == 1 and len(capped) > 1
    assert max(capped) < 0.9 * whole[0]
    tight = peaks(batch.actions.size, execution_nodes=8_192)
    assert max(tight) < 0.4 * whole[0]


def test_index_add_matches_native_without_retaining_source() -> None:
    torch.manual_seed(1)
    target, source = torch.randn(5, 3), torch.randn(11, 3)
    index = torch.randint(5, (11,))
    weight = torch.randn(5, 3)
    results = []
    for add in (lambda t, i, s: t.index_add(0, i, s), _index_add):
        t, s = target.clone().requires_grad_(), source.clone().requires_grad_()
        saved: list[tuple[int, ...]] = []
        with torch.autograd.graph.saved_tensors_hooks(
            lambda x: saved.append(tuple(x.shape)) or x, lambda x: x
        ):
            out = add(t, index, s * 1.0)
        (out * weight).sum().backward()
        results.append((out.detach(), t.grad, s.grad, saved))
    native, ours = results
    for left, right in zip(native[:3], ours[:3], strict=True):
        assert torch.equal(left, right)
    assert (11, 3) in native[3]
    assert (11, 3) not in ours[3]


def test_scene_block_retains_only_compact_edge_activations() -> None:
    torch.manual_seed(1)
    width, nodes, edges = 16, 7, 23
    block = SceneBlock(SceneConfig(width, 2, depth=1))
    inputs = Edges(
        torch.randint(nodes, (edges,)),
        torch.randint(nodes, (edges,)),
        torch.randn(edges, width, requires_grad=True),
        torch.rand(edges, 1),
        torch.rand(edges, 1),
    )
    saved: dict[int, torch.dtype] = {}

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape == (edges, width):
            saved[tensor.untyped_storage().data_ptr()] = tensor.dtype
        return tensor

    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            block(
                torch.randn(nodes, width, requires_grad=True),
                inputs,
                torch.tensor([0, nodes]),
                nodes,
                (),
                torch.zeros(nodes),
            )
    # The cast binding input, the GELU input and the message; no fp32 messages.
    assert list(saved.values()) == [torch.bfloat16] * 3
