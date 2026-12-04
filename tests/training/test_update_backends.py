"""The damped update, written once, agrees across every installed backend.

One rollout batch is collected with the torch policy; each backend
(`manabot.backends.parity.BACKENDS`) then loads the same weights through the
shared container and runs `update_damped_iteration` on that batch. The torch
backend is the reference. With the whole batch in one minibatch every backend
measures its loss and gradient at the same weights, and the bars are the
parity check's: loss and gradient norm within 0.1%, policy terms within 1e-4,
and every post-Adam weight within 1e-6, with clipping active.
With several minibatches the later ones start from weights that already
differ by rounding, so
that run checks the row and step counts exactly and the loss within 1%. A
backend whose framework is absent is skipped.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from manabot.backends import resolve
from manabot.backends.parity import (
    BACKENDS,
    LOGIT_TOLERANCE,
    LOSS_TOLERANCE,
    STEP_PARAMETER_TOLERANCE,
    TOLERANCES,
    ParityBackend,
    Report,
    gradient_error,
)
from manabot.infra.profiler import Profiler
from manabot.policy.checkpoint import (
    PolicyCheckpoint,
    canonical_parameters,
)
from manabot.policy.protocol import Precision
from manabot.training.learning import DampedPolicyLearning
from manabot.training.rollout.collection import (
    RolloutBatch,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.objective import damped_policy_loss
from manabot.training.updates.selection import UpdateDiagnostics
from tests.training.backend_fixtures import installed_backend, legacy_capture

LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    advantage_quantile=0.5,
    reference_forward_kl=0.002,
    min_advantage=0,
    max_grad_norm=0.01,
)
# Every count the update reports; equal in every backend.
_COUNTS = (
    "rows",
    "retained",
    "optimizer_exposures",
    "actor_exposures",
    "critic_exposures",
)
_POLICY_TERMS = (
    "entropy",
    "collection_kl",
    "reference_kl",
    "reference_forward_kl",
    "logit_z_loss",
    "advantage_abs_mean",
)


@pytest.fixture(scope="module")
def captured() -> tuple[PolicyCheckpoint, RolloutBatch]:
    """Initial weights in the shared container and one batch collected with them."""
    return legacy_capture(seed=7, num_envs=2, decisions=6)


def _update(
    module: ParityBackend,
    weights: PolicyCheckpoint,
    batch: RolloutBatch,
    minibatch_rows: int,
    *,
    execution_rows: int | None = None,
) -> tuple[UpdateDiagnostics, Mapping[str, np.ndarray], Mapping[str, np.ndarray]]:
    """Diagnostics of one update from `weights`, with parameters before and after."""
    _, learner = module.load(
        weights, minibatch_rows=minibatch_rows, execution_rows=execution_rows
    )
    before = learner.parameters()
    diagnostics = update_damped_iteration(module, learner, batch, LEARNING, 1)
    return diagnostics, before, learner.parameters()


def _assert_close(actual: object, expected: object) -> None:
    """Floats within the parity bar, everything else (counts, labels, absent
    values, structure) equal."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_close(actual[key], value)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for item, value in zip(actual, expected, strict=True):
            _assert_close(item, value)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=LOGIT_TOLERANCE)
    else:
        assert actual == expected


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_nonfinite_advantage_keeps_the_failed_rows_and_legal_support(name: str) -> None:
    backend = installed_backend(name)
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


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_damped_update_agrees_with_the_torch_backend(
    name: str, captured: tuple[PolicyCheckpoint, RolloutBatch]
) -> None:
    weights, batch = captured
    reference, module = resolve("torch"), installed_backend(name)
    rows = batch.actions.size
    expected, _, reference_after = _update(reference, weights, batch, rows)
    actual, before, after = _update(module, weights, batch, rows)

    assert expected["optimizer_exposures"] > 0
    assert expected["numerical"]["optimizer_steps"] == 1
    assert expected["gradient_norm"] > LEARNING.max_grad_norm
    for key in _COUNTS:
        assert actual[key] == expected[key], key
    assert actual["numerical"]["sampled_steps"] == 1
    for field in (
        "gradient_norm_before",
        "gradient_norm_after",
        "gradient_norm_critic_readout",
        "parameter_delta_l2",
        "parameter_relative_delta",
        "module_parameter_relative_delta_max",
    ):
        assert actual["numerical"][field] == pytest.approx(
            expected["numerical"][field], rel=LOSS_TOLERANCE
        ), field
    assert actual["numerical"]["optimizer_steps"] == 1
    assert actual["loss"] == pytest.approx(expected["loss"], rel=LOSS_TOLERANCE)
    assert actual["gradient_norm"] == pytest.approx(
        expected["gradient_norm"], rel=LOSS_TOLERANCE
    )
    for key in ("policy_loss", "value_loss", *_POLICY_TERMS):
        assert actual[key] == pytest.approx(expected[key], abs=LOGIT_TOLERANCE), key
    _assert_close(actual["selection_groups"], expected["selection_groups"])
    _assert_close(actual["value_scale"], expected["value_scale"])

    # Every weight after one clipped Adam step agrees, including both GRU
    # biases and tensors whose gradients are only rounding noise.
    layout = module.parameter_layout(canonical_parameters(reference_after))
    assert after.keys() == layout.keys()
    assert any(not np.array_equal(after[key], before[key]) for key in after)
    for key, value in after.items():
        assert np.abs(value - layout[key]).max() <= STEP_PARAMETER_TOLERANCE, key

    expected, _, _ = _update(reference, weights, batch, 2)
    actual, _, _ = _update(module, weights, batch, 2)
    assert expected["numerical"]["optimizer_steps"] > 1
    for key in _COUNTS:
        assert actual[key] == expected[key], key
    for key in (
        "optimizer_steps",
        "skipped_steps",
        "rejected_steps",
        "actor_rows",
        "critic_rows",
        "zero_advantage_rows",
    ):
        assert actual["numerical"][key] == expected["numerical"][key], key
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-2)


def test_mlx_chunking_preserves_the_collection_draw_and_logical_adam_step(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    weights, batch = captured
    backend = installed_backend("mlx")
    agent = backend.load(weights)[0].to("mps")
    rows = batch.observations(np.arange(5)).observation
    whole = backend.collection.CollectionSession(device="mps", seed=111)
    split = backend.collection.CollectionSession(device="mps", seed=111)
    with whole.scope(agent) as scope:
        expected = scope.sample(rows, Profiler())
    with split.scope(agent) as scope:
        actual = scope.sample(rows, Profiler(), execution_rows=2)
    np.testing.assert_array_equal(split.snapshot_rng(), whole.snapshot_rng())
    np.testing.assert_array_equal(actual.actions, expected.actions)
    np.testing.assert_allclose(
        actual.log_probabilities, expected.log_probabilities, atol=1e-6
    )
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-6)

    size = batch.actions.size
    reference, _, unchunked = _update(backend, weights, batch, size)
    chunked, _, after = _update(backend, weights, batch, size, execution_rows=2)
    assert (
        reference["numerical"]["optimizer_steps"]
        == chunked["numerical"]["optimizer_steps"]
        == 1
    )
    for key in _COUNTS:
        assert reference[key] == chunked[key]
    assert chunked["loss"] == pytest.approx(reference["loss"], rel=LOSS_TOLERANCE)
    for name, value in unchunked.items():
        np.testing.assert_allclose(
            after[name], value, atol=STEP_PARAMETER_TOLERANCE, rtol=0, err_msg=name
        )


def measured_report(precision: Precision = "float32") -> Report:
    return Report(
        requested_device="cpu" if precision == "float32" else "mps",
        actual_device="cpu" if precision == "float32" else "mps",
        bucketed_shapes=False,
        precision=precision,
        observed_forward_dtype=precision,
        minibatches=[{"index": 0}],
        collection_indices=[0],
    )


def test_parity_requires_a_matching_optimizer_step() -> None:
    report = measured_report()
    assert "clipped Adam weights" in report.failures()
    report.step_checked = True
    assert report.failures() == []
    report.step_parameter_max_abs = 2 * STEP_PARAMETER_TOLERANCE
    assert "clipped Adam weights" in report.failures()


def test_float32_parity_requires_every_tensor_gradient_to_agree() -> None:
    report = replace(
        measured_report(),
        step_checked=True,
        gradient_cosine=1.0,
        gradient_min_cosine=0.98,
        gradient_worst="policy_head.0.bias",
    )
    assert report.failures() == ["gradient policy_head.0.bias"]
    report.gradient_min_cosine = 1.0
    assert report.failures() == []


def test_half_gradient_error_is_relative_to_signal_or_the_median_step() -> None:
    def row(index: int, reference: float, error: float) -> dict[str, float]:
        return {
            "index": index,
            "gradient_reference_norm": reference,
            "gradient_error_norm": error,
        }

    # A near-zero reference gradient is judged against the median step, a
    # large one against itself.
    worst, index, median = gradient_error(
        [row(0, 1.0, 0.05), row(1, 0.02, 0.04), row(2, 4.0, 0.4), row(3, 1.0, 0.0)]
    )
    assert median == 1.0
    assert (worst, index) == (0.1, 2)
    # An error the size of a typical step fails wherever it lands.
    assert gradient_error([row(0, 1.0, 0.0), row(1, 0.02, 1.0), row(2, 1.0, 0.0)])[
        :2
    ] == (1.0, 1)


def test_half_damped_update_after_cached_inference(
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    precision: Precision = "bfloat16"
    module = installed_backend("mlx", precision=precision)
    weights, batch = captured
    agents, learners = zip(
        *(module.load(weights, minibatch_rows=2) for _ in range(2)), strict=True
    )
    before = learners[0].parameters()
    # A fixed-weight collection cache must not sever catalog gradients in training.
    agents[0].eval()
    agents[0].cache_programs()
    result = update_damped_iteration(module, learners[0], batch, LEARNING, 1)
    assert result["numerical"]["optimizer_steps"] > 1
    assert result["numerical"]["rejected_steps"] == 0
    assert np.isfinite(result["loss"])
    after = learners[0].parameters()
    assert all(value.dtype == np.float32 for value in after.values())
    assert any(
        np.any(after[key] != value)
        for key, value in before.items()
        if key.startswith("semantic_cards.")
    )
    # A precision change must invalidate the old inference catalog.
    agents[0].cache_programs()
    agents[0].set_precision("float32")
    agents[1].update(agents[0].parameters())
    agents[1].set_precision("float32")
    obs = batch.observations(np.array([0, 1])).observation
    for actual, expected in zip(
        agents[0].evaluate(agents[0].prepare(obs)),
        agents[1].evaluate(agents[1].prepare(obs)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_half_parity_uses_measured_dtype_tolerances() -> None:
    precision: Precision = "bfloat16"
    tolerance = TOLERANCES[precision]
    report = replace(
        measured_report(precision),
        step_checked=True,
        step_parameter_max_abs=0.00017,
        # A low-signal minibatch's cosines are diagnostic.
        gradient_min_cosine=-1,
        gradient_cosine=0.2,
        gradient_error=0.05,
        forward_logits=tolerance.logits / 2,
        forward_values=tolerance.values / 2,
        loss_arithmetic=tolerance.arithmetic / 2,
        # Bfloat16 forward rounding moves the end-to-end loss; it is reported only.
        loss_relative=1.0,
    )
    assert tolerance.loss is None
    assert report.failures() == []
    report.forward_logits = tolerance.logits * 2
    report.loss_arithmetic = tolerance.arithmetic * 2
    assert tolerance.gradient_error is not None
    report.gradient_error = tolerance.gradient_error * 2
    assert set(report.failures()) == {
        "forward logits",
        "learner loss arithmetic",
        "full gradient",
    }
    report.step_parameter_max_abs = float("nan")
    assert "finite clipped Adam step" in report.failures()


@pytest.mark.parametrize("name", sorted(BACKENDS))
# Amplify the nearly zero forward KL so it is measurable in the float32 loss.
@pytest.mark.parametrize(
    ("term", "penalty_weight"), [("reference_forward_kl", 100.0), ("logit_z_loss", 1.0)]
)
def test_actor_filtered_penalty_matches_its_reported_value(
    name: str,
    term: Literal["reference_forward_kl", "logit_z_loss"],
    penalty_weight: float,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    weights, batch = captured
    backend = installed_backend(name)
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


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_damped_update_multi_epoch_scales_steps_and_agrees_across_backends(
    name: str,
    captured: tuple[PolicyCheckpoint, RolloutBatch],
) -> None:
    weights, batch = captured
    reference, backend = resolve("torch"), installed_backend(name)
    single_rule = LEARNING
    assert single_rule.model_dump()["epochs"] == 1
    multi_rule = LEARNING.model_copy(update={"epochs": 2})
    assert multi_rule.model_dump()["epochs"] == 2
    with pytest.raises(ValueError):
        DampedPolicyLearning(gradient="damped_policy", epochs=0)

    size = batch.actions.size
    _, ref_one_learner = reference.load(weights, minibatch_rows=size)
    one = update_damped_iteration(reference, ref_one_learner, batch, single_rule, 1)

    _, ref_two_learner = reference.load(weights, minibatch_rows=size)
    expected = update_damped_iteration(reference, ref_two_learner, batch, multi_rule, 1)

    _, actual_learner = backend.load(weights, minibatch_rows=size)
    actual = update_damped_iteration(backend, actual_learner, batch, multi_rule, 1)

    assert expected["retained"] == one["retained"] > 0
    assert (
        expected["numerical"]["optimizer_steps"]
        == 2 * one["numerical"]["optimizer_steps"]
    )
    assert expected["optimizer_exposures"] == 2 * one["optimizer_exposures"]
    assert expected["actor_exposures"] == 2 * one["actor_exposures"]
    assert expected["critic_exposures"] == 2 * one["critic_exposures"]
    for key in _COUNTS:
        assert actual[key] == expected[key], key
    assert (
        actual["numerical"]["optimizer_steps"]
        == expected["numerical"]["optimizer_steps"]
    )
    assert actual["loss"] == pytest.approx(expected["loss"], rel=1e-2)

    empty_rule = multi_rule.model_copy(update={"min_advantage": 1e6})
    _, empty_learner = backend.load(weights, minibatch_rows=2)
    empty = update_damped_iteration(backend, empty_learner, batch, empty_rule, 1)
    assert empty["skipped"] == "empty advantage filter"
    assert empty["optimizer_exposures"] == 0
    assert empty["numerical"]["skipped_steps"] == 2 * ((size + 1) // 2)
