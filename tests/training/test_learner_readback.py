"""Reject the first unhealthy execution chunk before the logical Adam step."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from unittest.mock import patch
import warnings

import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.torch.arrays import array_fields, on_device
from manabot.backends.torch.checkpoint import BACKEND, TorchBackend
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rollout import AdmittedRollout as TorchRollout
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.training.learning import DampedPolicyLearning, Kickstart, Learning
from manabot.training.rollout.admission import AdmittedRows
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.state.optimizer import AdamState
from manabot.training.updates import damped_policy, health
from manabot.training.updates.backend import Array, Arrays, Observations, UpdateBackend
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.health import CheckSet, MinibatchReadback, NumericalHealth
from manabot.training.updates.ppo import update_iteration
from manabot.training.updates.selection import UpdateDiagnostics
from manabot.training.updates.targets import BatchTargets, compute_batch_targets
from tests.fixtures.self_play import legacy_capture


@pytest.fixture(scope="module")
def captured() -> tuple[PolicyCheckpoint, RolloutBatch]:
    return legacy_capture(seed=7, num_envs=2, decisions=6)


@pytest.fixture(params=["damped", "ppo"])
def learning(request: pytest.FixtureRequest) -> DampedPolicyLearning | Learning:
    if request.param == "damped":
        return DampedPolicyLearning(
            gradient="damped_policy",
            advantage_quantile=0,
            filter_scope="actor",
            min_advantage=0,
            logit_z_loss=0.002,
        )
    return Learning(epochs=1, minibatches=1, filter_scope="actor")


@pytest.fixture
def cpu_backend() -> Iterator[TorchBackend]:
    with BACKEND.runtime.scoped(1, "float32", "cpu"):
        yield BACKEND


def update(
    backend: UpdateBackend,
    learner: Learner,
    batch: RolloutBatch,
    learning: DampedPolicyLearning | Learning,
    *,
    targets: BatchTargets | None = None,
) -> UpdateDiagnostics:
    if isinstance(learning, DampedPolicyLearning):
        return update_damped_iteration(
            backend, learner, batch, learning, 2, targets=targets
        )
    return update_iteration(
        backend,
        learner,
        batch,
        learning,
        0.0,
        np.random.default_rng(72),
        iteration=2,
        targets=targets,
    )


def assert_parameters_equal(
    actual: dict[str, np.ndarray], expected: dict[str, np.ndarray]
) -> None:
    assert actual.keys() == expected.keys()
    for name in actual:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def assert_adam_equal(actual: AdamState, expected: AdamState) -> None:
    assert actual.step == expected.step
    assert actual.param_steps == expected.param_steps
    assert_parameters_equal(actual.exp_avg, expected.exp_avg)
    assert_parameters_equal(actual.exp_avg_sq, expected.exp_avg_sq)


def test_one_readback_keeps_exact_eager_update(
    cpu_backend: TorchBackend,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    learning: DampedPolicyLearning | Learning,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = cpu_backend
    weights, batch = captured
    _, eager = backend.load(
        weights, device="cpu", minibatch_rows=batch.actions.size, execution_rows=2
    )
    _, folded = backend.load(
        weights, device="cpu", minibatch_rows=batch.actions.size, execution_rows=2
    )
    chunk_health = health.chunk_health

    def eager_check(arrays: Arrays, checks: Sequence[CheckSet]) -> Array:
        for run in checks:
            run(check=backend.rl.require)
        return chunk_health(arrays, checks)

    with monkeypatch.context() as patch:
        patch.setattr(health, "chunk_health", eager_check)
        expected = update(backend, eager, batch, learning)

    reads: list[int] = []
    read_diagnostics = backend.arrays.read_diagnostics

    def record(values: list[Array]) -> np.ndarray:
        assert sum(value.ndim == 2 for value in values) > 1
        reads.append(len(values))
        return read_diagnostics(values)

    monkeypatch.setattr(backend.arrays, "read_diagnostics", record)
    actual = update(backend, folded, batch, learning)
    assert actual == expected
    if isinstance(learning, DampedPolicyLearning):
        assert actual["logit_z_loss"] > 0
    steps = actual["numerical"]["optimizer_steps"]
    assert steps == len(reads) == 1
    assert reads[0] > 16  # Several execution chunks, including their diagnostics.
    assert_parameters_equal(folded.parameters(), eager.parameters())
    assert_adam_equal(
        backend.state.adam_state(folded, step=steps),
        backend.state.adam_state(eager, step=steps),
    )


@pytest.mark.parametrize("invariant", ["nonfinite_legal_logits", "nonfinite_objective"])
def test_rejected_middle_chunk_preserves_parameters_and_adam(
    invariant: str,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    learning: DampedPolicyLearning | Learning,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = BACKEND
    weights, batch = captured
    policy, learner = backend.load(
        weights, minibatch_rows=batch.actions.size, execution_rows=2
    )
    steps = update(backend, learner, batch, learning)["numerical"]["optimizer_steps"]
    assert steps == 1
    learner.set_learning_rate(0.01)
    before = learner.parameters()
    adam = backend.state.adam_state(learner, step=steps)
    adam = AdamState(
        adam.step,
        adam.param_steps,
        {key: value.copy() for key, value in adam.exp_avg.items()},
        {key: value.copy() for key, value in adam.exp_avg_sq.items()},
    )
    targets = compute_batch_targets(
        backend, learner, backend.rollout.AdmittedRollout(policy, batch), learning
    )
    forward = policy.forward_distribution
    calls = 0

    def corrupt(obs: Observations) -> tuple[Array, Array]:
        nonlocal calls
        logits, values = forward(obs)
        calls += 1
        if calls == 2:
            if invariant == "nonfinite_legal_logits":
                return logits * float("nan"), values
            return logits, values * float("nan")
        return logits, values

    with (
        monkeypatch.context() as patch,
        pytest.raises(backend.rl.NumericalError, match=invariant) as caught,
    ):
        patch.setattr(
            type(policy), "forward_distribution", lambda self, obs: corrupt(obs)
        )
        update(backend, learner, batch, learning, targets=targets)
    assert calls == (batch.actions.size + 1) // 2
    assert caught.value.health["rejected_steps"] == 1
    assert caught.value.health["optimizer_steps"] == 0
    tensors = caught.value.tensors
    order = (
        np.random.default_rng(72).permutation(batch.actions.size)
        if isinstance(learning, Learning)
        else np.arange(batch.actions.size)
    )
    to_numpy = backend.arrays.to_numpy
    np.testing.assert_array_equal(to_numpy(tensors["minibatch_indexes"]), order[2:4])
    assert any(name.startswith("minibatch_observation/") for name in tensors)
    if invariant == "nonfinite_legal_logits":
        np.testing.assert_array_equal(
            to_numpy(tensors["failed"]), to_numpy(tensors["valid"])
        )
    else:
        assert to_numpy(tensors["failed"]).item()
        assert np.isnan(to_numpy(tensors["value_logits"])).all()
    assert_parameters_equal(learner.parameters(), before)
    assert_adam_equal(backend.state.adam_state(learner, step=steps), adam)
    assert learner.optimizer.param_groups[0]["lr"] == 0.01
    # Scratch gradients from the rejected step cannot contaminate a retry.
    _, retry = backend.load(
        weights, minibatch_rows=batch.actions.size, execution_rows=2
    )
    update(backend, retry, batch, learning)
    update(backend, retry, batch, learning, targets=targets)
    update(backend, learner, batch, learning, targets=targets)
    retried = learner.parameters()
    for key, value in retry.parameters().items():
        np.testing.assert_allclose(retried[key], value, rtol=0, atol=1e-7, err_msg=key)


@pytest.mark.parametrize("value_weight", [0.0, 0.4])
def test_teacher_forwards_only_rows_that_use_its_targets(
    cpu_backend: TorchBackend,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    value_weight: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = cpu_backend
    weights, batch = captured
    size = batch.actions.size
    _, student = backend.load(weights, minibatch_rows=size, execution_rows=2)
    _, control = backend.load(weights, minibatch_rows=size, execution_rows=2)
    teacher, _ = backend.load(weights)
    teacher.eval()
    forward = teacher.forward_distribution
    forwarded: list[int] = []

    def teacher_distribution(obs: Observations) -> tuple[Array, Array]:
        logits, values = forward(obs)
        return -logits, values + 0.5

    def record_forward(obs: Observations) -> tuple[Array, Array]:
        forwarded.append(obs.batch)
        logits, values = teacher_distribution(obs)
        if not value_weight and obs.batch == 1:
            logits = logits[:, :-1]
        return logits, values

    legal = backend.rollout.AdmittedRollout.legal

    def narrow_teacher_legal(rollout: AdmittedRows, obs: Observations) -> Array:
        valid = legal(rollout, obs)
        if rollout.agent is teacher and obs.batch == 1:
            # The teacher subset can omit a trailing padding column.
            assert not bool(valid[:, -1].any())
            return valid[:, :-1]
        return valid

    learning = DampedPolicyLearning(
        gradient="damped_policy",
        filter_scope="actor",
        kickstart=Kickstart(
            policy_weight=0.2, value_weight=value_weight, fade_updates=10
        ),
    )
    admitted = backend.rollout.AdmittedRollout(student.agent, batch)
    targets = compute_batch_targets(backend, student, admitted, learning, None)
    # Exercise all-actor, mixed, and critic-only execution chunks.
    assert size >= 6
    mask = np.zeros(batch.actions.shape, dtype=bool)
    mask.flat[[0, 1, 3]] = True
    targets = replace(targets, selected=backend.arrays.from_numpy(mask, student.device))
    monkeypatch.setattr(teacher, "forward_distribution", record_forward)
    if not value_weight:
        monkeypatch.setattr(
            backend.rollout.AdmittedRollout, "legal", narrow_teacher_legal
        )
    actual = update_damped_iteration(
        backend, student, batch, learning, 1, teacher=teacher, targets=targets
    )
    assert sum(forwarded) == (size if value_weight else 3)
    if not value_weight:
        assert forwarded == [2, 1]
    assert actual["actor_exposures"] == 3
    assert actual["critic_exposures"] == size

    # The scalar fixture supplies an independent dense reference for each chunk.
    assert teacher.config.value_kind == "scalar"
    dense = backend.rollout.AdmittedRollout(teacher, batch)
    indexes = np.arange(size)
    dense.admit_rows(indexes, 2)
    dense_targets = []
    with backend.learner.no_grad():
        for start in range(0, size, 2):
            obs, _ = dense.rows(indexes[start : start + 2], control.device)
            logits, values = teacher_distribution(obs)
            logs = backend.rl.policy_logs(
                logits, backend.rl.legal_mask(legal(dense, obs))
            )
            dense_targets.append((logs, values.squeeze(-1) if value_weight else None))

    with patch.object(damped_policy, "_teacher_targets", side_effect=dense_targets):
        expected = update_damped_iteration(
            backend, control, batch, learning, 1, teacher=teacher, targets=targets
        )
    for key in ("loss", "policy_loss", "value_loss", "teacher_policy_kl"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
    learned = student.parameters()
    for name, value in control.parameters().items():
        np.testing.assert_allclose(
            learned[name], value, rtol=1e-5, atol=2e-6, err_msg=name
        )


def test_rejected_teacher_keeps_its_logits_in_the_incident(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = resolve("torch")
    weights, batch = captured
    _, learner = backend.load(
        weights, minibatch_rows=batch.actions.size, execution_rows=2
    )
    teacher, _ = backend.load(weights)
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        filter_scope="actor",
        # Keep the first chunk eligible regardless of the rollout advantages.
        advantage_quantile=0,
        min_advantage=0,
        epochs=2,
        kickstart=Kickstart(policy_weight=0.2, fade_updates=10),
    )
    forward = teacher.forward_distribution

    def corrupt(obs: Observations) -> tuple[Array, Array]:
        logits, values = forward(obs)
        return logits * float("nan"), values

    monkeypatch.setattr(teacher, "forward_distribution", corrupt)
    with pytest.raises(
        backend.rl.NumericalError, match="nonfinite_legal_logits"
    ) as caught:
        update_damped_iteration(backend, learner, batch, learning, 2, teacher=teacher)

    tensors = caught.value.tensors
    assert tensors["logits"][tensors["valid"]].isnan().all()
    torch.testing.assert_close(tensors["failed"], tensors["valid"])
    torch.testing.assert_close(tensors["minibatch_indexes"], torch.arange(2))
    assert any(name.startswith("minibatch_observation/") for name in tensors)
    assert caught.value.health["optimizer_steps"] == 0


@pytest.mark.parametrize("value_weight", [0.0, 0.1])
def test_teacher_targets_are_reused_across_epochs(
    cpu_backend: TorchBackend,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    value_weight: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = cpu_backend
    weights, batch = captured
    size = batch.actions.size
    width = size // 2 + 1
    _, cached = backend.load(weights, minibatch_rows=width, execution_rows=2)
    _, reference = backend.load(weights, minibatch_rows=width, execution_rows=2)
    teacher, _ = backend.load(weights)
    teacher.eval()
    forward = teacher.forward_distribution
    forwarded: list[int] = []

    def count_forward(obs: Observations) -> tuple[Array, Array]:
        forwarded.append(obs.batch)
        return forward(obs)

    monkeypatch.setattr(teacher, "forward_distribution", count_forward)
    one_epoch = DampedPolicyLearning(
        gradient="damped_policy",
        filter_scope="actor",
        kickstart=Kickstart(
            policy_weight=0.2, value_weight=value_weight, fade_updates=10
        ),
    )
    two_epochs = one_epoch.model_copy(update={"epochs": 2})
    admitted = backend.rollout.AdmittedRollout(reference.agent, batch)
    targets = compute_batch_targets(backend, reference, admitted, one_epoch)
    # Exercise all-actor, mixed and critic-only chunks across two minibatches.
    mask = np.zeros(batch.actions.shape, dtype=bool)
    mask.flat[[0, 1, 3, size - 1]] = True
    targets = replace(targets, selected=backend.arrays.from_numpy(mask, cached.device))

    with patch.object(
        damped_policy, "minibatch_objective", wraps=damped_policy.minibatch_objective
    ) as objective:
        update_damped_iteration(
            backend, reference, batch, one_epoch, 2, teacher=teacher, targets=targets
        )
        expected_epoch = objective.call_args_list
        chunks = forwarded.copy()
        assert sum(chunks) == (size if value_weight else int(mask.sum()))
        objective.reset_mock()
        forwarded.clear()

        actual = update_damped_iteration(
            backend,
            cached,
            batch,
            two_epochs,
            2,
            teacher=teacher,
            targets=replace(targets, learning=two_epochs),
        )
    assert forwarded == chunks
    assert actual["numerical"]["optimizer_steps"] == 4
    to_numpy = backend.arrays.to_numpy
    for used, recomputed in zip(
        objective.call_args_list, expected_epoch * 2, strict=True
    ):
        np.testing.assert_array_equal(
            to_numpy(used.kwargs["teacher_logs"])[to_numpy(used.args[3])],
            to_numpy(recomputed.kwargs["teacher_logs"])[to_numpy(recomputed.args[3])],
        )
        actual_values = used.kwargs["teacher_value_targets"]
        expected_values = recomputed.kwargs["teacher_value_targets"]
        if value_weight:
            np.testing.assert_array_equal(
                to_numpy(actual_values), to_numpy(expected_values)
            )
        else:
            assert actual_values is expected_values is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_optimizer_boundary_reads_policy_checks_and_metrics_together(
    monkeypatch: pytest.MonkeyPatch,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    learning: DampedPolicyLearning | Learning,
) -> None:
    backend = resolve("torch")
    weights, batch = captured
    _, learner = backend.load(
        weights, device="cuda", minibatch_rows=batch.actions.size, execution_rows=2
    )
    counts: list[int] = []
    previous = torch.cuda.get_sync_debug_mode()
    init = MinibatchReadback.__init__
    finish = MinibatchReadback.finish

    def guard_chunks(self: MinibatchReadback, backend: UpdateBackend) -> None:
        init(self, backend)
        torch.cuda.set_sync_debug_mode("error")

    def count_syncs(self: MinibatchReadback, *, health: NumericalHealth) -> None:
        assert torch.cuda.get_sync_debug_mode() == 2
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            finish(self, health=health)
        # Gradient and parameter finite checks follow the chunk readback.
        torch.cuda.set_sync_debug_mode(previous)
        counts.append(sum("called a synchronizing" in str(w.message) for w in recorded))

    monkeypatch.setattr(MinibatchReadback, "__init__", guard_chunks)
    monkeypatch.setattr(MinibatchReadback, "finish", count_syncs)
    try:
        update(backend, learner, batch, learning)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert counts == [1]


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_prefetched_minibatches_preserve_order_and_policy_input(
    captured: tuple[PolicyCheckpoint, RolloutBatch], grad_enabled: bool
) -> None:
    module = resolve("torch")
    agent = module.load(captured[0])[0]
    admitted = TorchRollout(agent, captured[1])
    order = np.array([1, 0, 1], dtype=np.int64)
    admitted.admit_rows(order, 2)
    device = torch.device("cpu")
    with torch.set_grad_enabled(grad_enabled):
        bootstrap = admitted.next_observation(device)
        expected_bootstrap = on_device(
            agent.prepare(captured[1].next_obs, inference=True), device
        )
        for name, value in array_fields(bootstrap, torch.Tensor).items():
            torch.testing.assert_close(
                value,
                array_fields(expected_bootstrap, torch.Tensor)[name],
                rtol=0,
                atol=0,
            )
        with admitted.minibatches(order, 2, device) as batches:
            for start, (indexes, prepared, rows) in zip((0, 2), batches, strict=True):
                expected_indexes = order[start : start + 2]
                np.testing.assert_array_equal(indexes, expected_indexes)
                expected, expected_rows = admitted.rows(expected_indexes, device)
                learner = on_device(
                    agent.prepare(expected_rows.observation, inference=False), device
                )
                learner_fields = array_fields(learner, torch.Tensor)
                actual_fields = array_fields(prepared, torch.Tensor)
                expected_fields = array_fields(expected, torch.Tensor)
                assert (
                    actual_fields.keys()
                    == expected_fields.keys()
                    == learner_fields.keys()
                )
                for name, value in actual_fields.items():
                    torch.testing.assert_close(
                        value, expected_fields[name], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        value, learner_fields[name], rtol=0, atol=0
                    )
                np.testing.assert_array_equal(
                    rows.log_probabilities, expected_rows.log_probabilities
                )
                assert rows.observation.coordinates == (
                    expected_rows.observation.coordinates
                )
                for actual, wanted in zip(
                    agent(prepared), agent(expected), strict=True
                ):
                    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_prefetch_propagates_admission_failure_and_can_stop_early(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    agent = resolve("torch").load(captured[0])[0]
    admitted = TorchRollout(agent, captured[1])
    admitted.admit_rows(np.array([0], dtype=np.int64), 1)
    device = torch.device("cpu")
    order = np.array([0, 1], dtype=np.int64)
    with admitted.minibatches(order, 1, device) as batches:
        indexes, _, _ = next(batches)
        np.testing.assert_array_equal(indexes, [0])
        with pytest.raises(ValueError, match="not admitted"):
            next(batches)
    admitted.admit_rows(order, 1)
    # Leaving before consuming the queued batch also joins the worker.
    with admitted.minibatches(order, 1, device) as batches:
        next(batches)
    with admitted.minibatches(order[:0], 1, device) as batches:
        assert list(batches) == []
    with pytest.raises(ValueError, match="must be positive"):
        with admitted.minibatches(order, 0, device):
            pass
