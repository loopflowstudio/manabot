"""MLX collection evaluates one draw and preserves strict failure evidence."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from manabot.env.match import Match
from manabot.env.memory_store import MemoryStore, PrefixIdentity, RetainedMemory
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.infra.profiler import Profiler
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.training.rollout.numerics import prepared_chunks
import managym
from tests.training.memory_chunks import capacities, chunk_input

mx = pytest.importorskip("mlx.core")

# ruff: noqa: E402 (optional MLX imports follow importorskip)

from manabot.backends.mlx import policy, rl
import manabot.backends.mlx.collection as collection
from manabot.backends.mlx.runtime import Runtime

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


def selection(*, empty_tail: bool = False) -> ObservationSelection:
    space = ObservationSpace()
    env = managym.Env(seed=111)
    env.reset(Match().to_rust())
    batch = managym.encode_observation_batch([env], space.layout)
    env.step(0)
    middle = managym.encode_observation_batch([env], space.layout)
    tail = batch
    if empty_tail:
        restore, (layout, count, tables, first_legal) = batch.__reduce__()
        for key in ("actions", "action_focus", "name_candidates"):
            tables[key] = False, bytes(8), b""
        tail = restore(layout, count, tables, first_legal)
    return ObservationSelection(space, ((batch, 0), (middle, 0), (tail, 0)))


@pytest.mark.parametrize("wdl", [False, True])
@pytest.mark.parametrize("execution_rows", [None, 1, 2])
def test_mlx_collection_samples_once_after_evaluating_all_outputs(
    wdl: bool, execution_rows: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = selection()
    config = ModelConfig(
        hidden_dim=8,
        attention_on=False,
        value_kind="categorical_wdl" if wdl else "scalar",
    )
    agent = Runtime(precision="float32").create_policy(rows.space, config).to("mps")
    sampled = collection.CollectionSession(device="mps", seed=17)
    profiler = Profiler(enabled=False)
    with sampled.scope(agent) as scope:
        forward = Mock(wraps=policy.forward_inference)
        monkeypatch.setattr(policy, "forward_inference", forward)
        logs, values, outcomes = [], [], []
        for obs in prepared_chunks(
            rows, execution_rows, scope.inference.prepare, profiler
        ):
            logits, value = agent.forward_distribution(obs)
            logs.append(rl.policy_logs(logits, mx.array(obs.legal)))
            if wdl:
                outcome = rl.outcome_probabilities(value)
                outcomes.append(np.array(outcome))
                value = rl.expected_outcome(outcome)
            rl.require(mx.isfinite(value), "nonfinite_collection_values", values=value)
            values.append(value.reshape(-1))
        all_logs = mx.concatenate(logs)
        next_key, draw = mx.random.split(mx.array(sampled.snapshot_rng()))
        actions = mx.random.categorical(all_logs, key=draw)
        selected = rl.action_logs(all_logs, actions)
        expected = [
            np.array(item)
            for item in (actions, selected, mx.concatenate(values), all_logs)
        ]

    pending: collection.ForwardRows | None = None
    groups: list[tuple[object, ...]] = []
    launched = 0
    evaluate, launch, to_numpy = mx.eval, mx.async_eval, collection.to_numpy

    def launch_chunk(part: collection.ForwardRows) -> None:
        nonlocal pending, launched
        assert pending is None
        pending = part
        launched += 1
        launch(part)

    def evaluate_outputs(*outputs: object) -> None:
        nonlocal pending
        if pending is None:
            groups.append(outputs)
        else:
            assert len(outputs) == 1 and outputs[0] is pending
            pending = None
        evaluate(*outputs)

    def read_evaluated(array: mx.array) -> np.ndarray:
        assert len(groups) == 1 and any(array is item for item in groups[0])
        return to_numpy(array)

    def unexpected_require(
        condition: mx.array, invariant: str, **tensors: mx.array
    ) -> None:
        pytest.fail(f"healthy collection evaluated {invariant} separately")

    with sampled.scope(agent) as scope:
        monkeypatch.setattr(mx, "async_eval", launch_chunk)
        monkeypatch.setattr(mx, "eval", evaluate_outputs)
        monkeypatch.setattr(collection, "to_numpy", read_evaluated)
        monkeypatch.setattr(collection, "require", unexpected_require)
        monkeypatch.setattr(rl, "require", unexpected_require)
        actual = scope.sample(rows, profiler, execution_rows=execution_rows)
    assert pending is None
    assert forward.call_count == len(logs)
    assert launched == len(logs) - 1
    for observed, target in zip(
        (actual.actions, actual.logprobs, actual.values, actual.log_probabilities),
        expected,
        strict=True,
    ):
        np.testing.assert_array_equal(observed, target)
    assert actual.actions.dtype == np.int64
    if wdl:
        np.testing.assert_array_equal(actual.outcomes, np.concatenate(outcomes))
    else:
        assert actual.outcomes is None
    np.testing.assert_array_equal(sampled.snapshot_rng(), np.array(next_key))


@pytest.mark.parametrize(
    "failure",
    [
        "empty_legal_support",
        "nonfinite_legal_logits",
        "nonfinite_legal_logs",
        "nonfinite_collection_values",
        "policy_shape",
    ],
)
def test_mlx_rejected_chunk_matches_strict_evidence_and_restores_key(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = selection(empty_tail=failure == "empty_legal_support")
    config = ModelConfig(hidden_dim=8, attention_on=False, value_kind="categorical_wdl")
    agent = Runtime(precision="float32").create_policy(rows.space, config).to("mps")
    session = collection.CollectionSession(device="mps", seed=17)
    initial_key = session.snapshot_rng()
    widths: list[int] = []
    forward = agent.forward_distribution

    def corrupt_tail(obs: Prepared[np.ndarray]) -> tuple[mx.array, mx.array]:
        logits, values = forward(obs)
        widths.append(len(logits))
        if len(logits) == 1:
            if failure == "nonfinite_legal_logits":
                logits = logits.at[:, 0].add(mx.nan)
            elif failure == "nonfinite_legal_logs":
                limit = float(np.finfo(np.float32).max)
                logits = mx.concatenate(
                    [mx.array([[limit, -limit]]), logits[:, 2:]], axis=1
                )
            elif failure == "nonfinite_collection_values":
                values = mx.full_like(values, mx.nan)
            elif failure == "policy_shape":
                logits = logits[:, :-1]
        return logits, values

    monkeypatch.setattr(agent, "forward_distribution", corrupt_tail)
    with session.scope(agent) as scope:
        obs = scope.inference.prepare(rows.select(slice(2, 3)))
        logits, raw = corrupt_tail(obs)
        with pytest.raises(rl.NumericalError, match=failure) as strict:
            rl.policy_logs(logits, mx.array(obs.legal))
            values = rl.expected_outcome(rl.outcome_probabilities(raw))
            rl.require(
                mx.isfinite(values),
                "nonfinite_collection_values",
                values=values,
                valid=mx.array(obs.legal),
            )
        widths.clear()
        with pytest.raises(rl.NumericalError, match=failure) as caught:
            scope.sample(rows, Profiler(), execution_rows=2)
        assert widths == ([2, 1] if failure == "policy_shape" else [2, 1, 1])
        np.testing.assert_array_equal(session.snapshot_rng(), initial_key)
        assert caught.value.invariant == strict.value.invariant
        evidence = dict(strict.value.tensors)
        if failure != "nonfinite_collection_values":
            evidence.update(
                (f"observation/{name}", mx.array(array))
                for name, array in collection.observation_arrays(obs).items()
            )
        assert caught.value.tensors.keys() == evidence.keys()
        for name, tensor in evidence.items():
            np.testing.assert_array_equal(
                np.array(caught.value.tensors[name]), np.array(tensor), err_msg=name
            )


def test_mlx_rejected_gru_chunk_diagnoses_without_retaining_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    space, native = chunk_input(3)
    caps = capacities(space)
    store = MemoryStore(caps)
    prefix = store.capture(native, 0, PrefixIdentity("game", 0, "root"))
    rows = replace(native, memory=RetainedMemory((prefix,), caps))
    config = ModelConfig(
        world=managym.WORLD_SETUP,
        hidden_dim=16,
        decision_memory="gru",
        decision_memory_summaries=1,
        policy_film=True,
    )
    agent = Runtime(precision="float32").create_policy(space, config).to("mps")
    session = collection.CollectionSession(device="mps", seed=17)
    forward = agent.forward_distribution
    retention: list[bool] = []

    def reject_values(obs: Prepared[np.ndarray]) -> tuple[mx.array, mx.array]:
        assert obs.memory is not None and obs.memory.fold is not None
        assert obs.memory.fold.root_states is None
        retention.append(obs.memory.fold.retain is not None)
        logits, values = forward(obs)
        return logits, mx.full_like(values, mx.nan)

    monkeypatch.setattr(agent, "forward_distribution", reject_values)
    with session.scope(agent) as scope:
        with pytest.raises(rl.NumericalError, match="nonfinite_collection_values"):
            scope.sample(rows, Profiler())
        assert not scope.inference.memory.nodes
    assert retention == [True, False]
