"""Reject the first unhealthy execution chunk before the logical Adam step."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.parity import ParityLearner
from manabot.policy.admission import Spec, shared_preparation_binding
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.training.learning import DampedPolicyLearning, Kickstart, Learning
from manabot.training.rollout.collection import RolloutBatch
from manabot.training.state.optimizer import AdamState
from manabot.training.updates import damped_policy, health
from manabot.training.updates.backend import (
    AdmittedRollout,
    Array,
    Arrays,
    Learner,
    Observations,
    Policy,
    UpdateBackend,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.health import CheckSet, MinibatchReadback, NumericalHealth
from manabot.training.updates.ppo import update_iteration
from manabot.training.updates.selection import UpdateDiagnostics
from manabot.training.updates.targets import BatchTargets, compute_batch_targets
from tests.training.backend_fixtures import installed_backend, legacy_capture

if TYPE_CHECKING:
    from manabot.backends.mlx.checkpoint import MLXBackend
    from manabot.backends.torch.checkpoint import TorchBackend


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


@pytest.fixture(params=["torch", "mlx"])
def cpu_backend(request: pytest.FixtureRequest) -> Iterator[TorchBackend | MLXBackend]:
    backend = installed_backend(request.param)
    # Metal's gradient scatter can vary by a few float32 bits across runs.
    with backend.runtime.scoped(1, "float32", "cpu"):
        yield backend


def update(
    backend: UpdateBackend,
    learner: ParityLearner,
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
    cpu_backend: TorchBackend | MLXBackend,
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


@pytest.mark.parametrize("name", ["torch", "mlx"])
@pytest.mark.parametrize("invariant", ["nonfinite_legal_logits", "nonfinite_objective"])
def test_rejected_middle_chunk_preserves_parameters_and_adam(
    name: str,
    invariant: str,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    learning: DampedPolicyLearning | Learning,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = installed_backend(name)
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
    if name == "torch":
        assert learner.optimizer.param_groups[0]["lr"] == 0.01
    else:
        assert float(learner.optimizer.learning_rate) == pytest.approx(0.01)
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
def test_frozen_teacher_matches_dense_targets_over_epochs(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    cpu_backend: TorchBackend | MLXBackend,
    value_weight: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = cpu_backend
    weights, batch = captured
    size = batch.actions.size
    _, student = backend.load(weights, minibatch_rows=size, execution_rows=2)
    _, control = backend.load(weights, minibatch_rows=size, execution_rows=2)
    teacher, _ = backend.load(weights)
    # Use a different frozen distribution, even before the first student step.
    forward = teacher.forward_distribution
    teacher_inputs: list[Observations] = []

    def biased(obs: Observations) -> tuple[Array, Array]:
        teacher_inputs.append(obs)
        logits, values = forward(obs)
        return -logits, values + 0.5

    monkeypatch.setattr(teacher, "forward_distribution", biased)
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        epochs=2,
        filter_scope="actor",
        kickstart=Kickstart(
            policy_weight=0.2, value_weight=value_weight, fade_updates=10
        ),
    )
    admitted = backend.rollout.AdmittedRollout(student.agent, batch)
    targets = compute_batch_targets(backend, student, admitted, learning, None)
    # One all-actor chunk, one mixed chunk, and at least one critic-only chunk.
    assert size >= 6
    mask = np.arange(size).reshape(batch.actions.shape) < 3
    targets = replace(targets, selected=backend.arrays.from_numpy(mask, student.device))

    # A matching contract uses the student's admission even for a mixed
    # chunk whose actor subset needs its own compact observation.
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("compatible teacher repeated student admission or preparation")

    with monkeypatch.context() as patch:
        patch.setattr(teacher, "prepare_admitted", unexpected)
        patch.setattr(teacher, "check_observation", unexpected)
        actual = update_damped_iteration(
            backend, student, batch, learning, 1, teacher=teacher, targets=targets
        )
    assert sum(obs.batch for obs in teacher_inputs) == (size if value_weight else 3)
    assert actual["actor_exposures"] == 6
    assert actual["critic_exposures"] == 2 * size

    # Independently re-admit, prepare, and forward all rows on each control
    # pass. Compare the resulting loss and both Adam steps on real rollout rows.
    teacher_admitted = backend.rollout.AdmittedRollout(teacher, batch)
    teacher_admitted.admit_rows(np.arange(size), 2)

    def dense(
        backend: UpdateBackend,
        learner: Learner,
        teacher: Policy,
        admitted: AdmittedRollout,
        rows_host: np.ndarray,
        obs: Observations,
        valid: Array,
        behavior_logs: Array,
        actor_positions: np.ndarray | None,
        shared_binding: str | None,
        checks: list[CheckSet],
        *,
        categorical: bool,
        policy_weight: float,
        value_weight: float,
    ) -> tuple[Array, Array | None]:
        prepared, _ = teacher_admitted.rows(rows_host, learner.device)
        logits, values = teacher.forward_distribution(prepared)
        return backend.rl.constant(backend.rl.policy_logs(logits, valid)), (
            backend.rl.constant(values.squeeze(-1)) if value_weight else None
        )

    monkeypatch.setattr(damped_policy, "_teacher_targets", dense)
    single = learning.model_copy(update={"epochs": 1})
    for _ in range(learning.epochs):
        expected = update_damped_iteration(
            backend,
            control,
            batch,
            single,
            1,
            teacher=teacher,
            targets=replace(targets, learning=single),
        )
    for key in ("loss", "policy_loss", "value_loss", "teacher_policy_kl"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
    learned = student.parameters()
    for name, value in control.parameters().items():
        np.testing.assert_allclose(
            learned[name], value, rtol=1e-5, atol=2e-6, err_msg=name
        )


def test_shared_teacher_input_checks_checkpoint_lookup_contents(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    cpu_backend: TorchBackend | MLXBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, _ = captured
    student, _ = cpu_backend.load(weights)
    teacher, _ = cpu_backend.load(weights)
    spec = teacher._admission_spec()
    assert shared_preparation_binding(student, teacher) == spec.binding
    # Same model config and saved readings, different transport-id mapping.
    lookup = spec.tables.definition_rows.copy()
    lookup.flat[1] += 1
    changed = replace(spec, tables=replace(spec.tables, definition_rows=lookup))

    def other_vocabulary() -> Spec:
        return changed

    monkeypatch.setattr(teacher, "_admission_spec", other_vocabulary)
    assert shared_preparation_binding(student, teacher) is None


def test_teacher_padding_can_differ_only_beyond_legal_support(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
    cpu_backend: TorchBackend | MLXBackend,
) -> None:
    backend = cpu_backend
    weights, batch = captured
    teacher, learner = backend.load(weights)
    admitted = backend.rollout.AdmittedRollout(teacher, batch)
    indexes = np.arange(2)
    admitted.admit_rows(indexes, 2)
    obs, _ = admitted.rows(indexes, learner.device)
    valid = backend.arrays.to_numpy(admitted.legal(obs))
    assert not valid[:, -1].any()
    logits, _ = teacher.forward_distribution(obs)
    expected = backend.arrays.to_numpy(
        backend.rl.policy_logs(logits, admitted.legal(obs))
    )
    for delta in (-1, 1):
        width = valid.shape[1] + delta
        mask = np.zeros((len(indexes), width), bool)
        common = min(valid.shape[1], width)
        mask[:, :common] = valid[:, :common]
        behavior = np.full(mask.shape, -np.inf, np.float32)
        behavior[:, :common] = expected[:, :common]
        for corrupt in (False, True):
            if corrupt:
                mask[0, -1] = True
            checks: list[CheckSet] = []
            logs, _ = damped_policy._teacher_targets(
                backend,
                learner,
                teacher,
                admitted,
                indexes,
                obs,
                backend.arrays.from_numpy(mask, learner.device),
                backend.arrays.from_numpy(behavior, learner.device),
                None,
                None,
                checks,
                categorical=False,
                policy_weight=1,
                value_weight=0,
            )
            if corrupt:
                with pytest.raises(
                    backend.rl.NumericalError, match="teacher_legal_mask_mismatch"
                ):
                    checks[0](check=backend.rl.require)
            else:
                for check in checks:
                    check(check=backend.rl.require)
                assert logs is not None
                np.testing.assert_array_equal(backend.arrays.to_numpy(logs), behavior)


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
