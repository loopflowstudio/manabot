"""Exercise the compiled optimizer on both MLX devices and across restore."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

# ruff: noqa: E402 (optional MLX imports follow importorskip)

import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from manabot.backends.mlx import optimizer, state
from manabot.backends.mlx.learner import Learner
from manabot.backends.mlx.optimizer import Adam
from manabot.backends.mlx.rl import NumericalError
from manabot.backends.mlx.runtime import Runtime, preserve_rng
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.training.state.optimizer import AdamState


def small_learner() -> Learner:
    agent = Runtime("float32").create_policy(
        ObservationSpace(), ModelConfig(hidden_dim=16, num_attention_heads=2)
    )
    return Learner(agent, minibatch_rows=1)


def assert_arrays_equal(
    actual: Mapping[str, mx.array | np.ndarray],
    expected: Mapping[str, mx.array | np.ndarray],
) -> None:
    assert actual.keys() == expected.keys()
    for name in actual:
        np.testing.assert_array_equal(
            np.asarray(actual[name]),
            np.asarray(expected[name]),
            strict=True,
            err_msg=name,
        )


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
def test_compiled_matches_eager_over_rate_changes(device: mx.DeviceType) -> None:
    with mx.stream(device), preserve_rng():
        mx.random.seed(19)
        model = nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 4))
        model.layers[1].weight = mx.random.normal(model.layers[1].weight.shape)
        reference = deepcopy(model)
        actual, expected = Adam(), Adam(compiled=False)
        for rate in (0.003, 0, 0.001, 0.002, 0.003, 0.001, 0.001, 0):
            gradients = tree_map(
                lambda p: mx.random.normal(p.shape), model.parameters()
            )
            actual.learning_rate = expected.learning_rate = rate
            assert actual.learning_rate.dtype == mx.float32
            actual.update(model, gradients)
            expected.update(reference, gradients)
            mx.eval(
                model.parameters(), reference.parameters(), actual.state, expected.state
            )
            assert_arrays_equal(actual.state, expected.state)
            actual_weights = dict(tree_flatten(model.parameters()))
            expected_weights = dict(tree_flatten(reference.parameters()))
            if device == mx.cpu:
                assert_arrays_equal(actual_weights, expected_weights)
            else:
                assert actual_weights.keys() == expected_weights.keys()
                for name, value in actual_weights.items():
                    np.testing.assert_allclose(
                        value,
                        expected_weights[name],
                        rtol=1e-6,
                        atol=1e-7,
                        err_msg=name,
                    )


def assert_adam_equal(actual: AdamState, expected: AdamState) -> None:
    assert actual.step == expected.step
    assert actual.param_steps == expected.param_steps
    assert_arrays_equal(actual.exp_avg, expected.exp_avg)
    assert_arrays_equal(actual.exp_avg_sq, expected.exp_avg_sq)


def test_restore_replaces_traced_state_and_keeps_leaf_clocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traces = 0

    def counted_step(
        step: mx.array,
        rate: mx.array,
        gradients: dict[str, mx.array],
        parameters: dict[str, mx.array],
        moments: dict[str, mx.array],
        lags: dict[str, mx.array],
        eps: float,
        weight_decay: float,
    ) -> tuple[mx.array, dict[str, mx.array], dict[str, mx.array]]:
        nonlocal traces
        traces += 1
        return optimizer.adam_step(
            step, rate, gradients, parameters, moments, lags, eps, weight_decay
        )

    monkeypatch.setattr(optimizer, "_compiled_adam_step", mx.compile(counted_step))
    with mx.stream(mx.gpu), preserve_rng():
        mx.random.seed(23)
        warmed = small_learner()
        parameters = warmed.agent.trainable_parameters()
        gradients = tree_map(lambda p: mx.full(p.shape, 0.125), parameters)
        for rate in (0.002, 0, 0.001):
            warmed.set_learning_rate(rate)
            warmed.optimizer.update(warmed.agent, gradients)
        assert traces == 1
        saved_weights = state.policy_arrays(warmed.agent)
        saved = state.adam_state(warmed, step=3)
        young, untouched = list(saved.param_steps)[:2]
        saved = replace(
            saved,
            param_steps={**saved.param_steps, young: 1, untouched: 0},
            exp_avg={k: v for k, v in saved.exp_avg.items() if k != untouched},
            exp_avg_sq={k: v for k, v in saved.exp_avg_sq.items() if k != untouched},
        )

        # Leave unrelated live state in the instance whose graph already traced.
        warmed.optimizer.update(warmed.agent, tree_map(mx.negative, gradients))
        fresh = Learner(deepcopy(warmed.agent), minibatch_rows=1)
        reference = Learner(deepcopy(warmed.agent), minibatch_rows=1)
        reference.optimizer = Adam(compiled=False)
        for candidate in (warmed, fresh, reference):
            state.load_policy_arrays(candidate.agent, saved_weights)
            assert state.load_adam(candidate, saved) == 2
            assert_adam_equal(state.adam_state(candidate, step=3), saved)

        for step, rate in ((4, 0), (5, 0.003), (6, 0.002)):
            for candidate in (warmed, fresh, reference):
                candidate.set_learning_rate(rate)
                candidate.optimizer.update(candidate.agent, gradients)
            assert traces == 2
            expected = state.adam_state(reference, step=step)
            assert expected.param_steps == {
                name: age + step - saved.step for name, age in saved.param_steps.items()
            }
            expected_weights = state.policy_arrays(reference.agent)
            for candidate in (warmed, fresh):
                assert_adam_equal(state.adam_state(candidate, step=step), expected)
                for name, value in state.policy_arrays(candidate.agent).items():
                    np.testing.assert_allclose(
                        value,
                        expected_weights[name],
                        rtol=1e-6,
                        atol=1e-7,
                        err_msg=name,
                    )


def test_partial_gradients_preserve_moments_and_initialize_new_leaves() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    adam = Adam()
    weight = model.layers[0].weight
    adam.update(model, {"layers": [{"weight": mx.ones_like(weight)}]})
    before = dict(adam.state)
    first_weight = model.layers[0].weight
    second_bias = model.layers[1].bias

    adam.update(model, {"layers": [{}, {"bias": mx.ones_like(second_bias)}]})

    assert int(adam.step) == 2
    after = adam.state
    for field in ("m", "v"):
        key = f"layers.0.weight.{field}"
        np.testing.assert_array_equal(after[key], before[key])
    np.testing.assert_array_equal(model.layers[0].weight, first_weight)
    np.testing.assert_allclose(after["layers.1.bias.m"], [0.1])
    np.testing.assert_allclose(after["layers.1.bias.v"], [0.001])
    assert not np.array_equal(model.layers[1].bias, second_bias)


def test_nonfinite_gradients_preserve_live_state_and_allow_next_step() -> None:
    with mx.stream(mx.gpu), preserve_rng():
        mx.random.seed(41)
        target = small_learner()

        def parameter() -> mx.array:
            _, leaf = next(iter(tree_flatten(target.agent.trainable_parameters())))
            return leaf

        def finite_loss() -> tuple[mx.array]:
            return (parameter().sum(),)

        def bad_loss() -> tuple[mx.array]:
            leaf = parameter()
            zero = leaf - mx.stop_gradient(leaf)
            return (zero.sqrt().sum(),)

        target.step(target.loss(finite_loss)[0], 1.0)
        before = {
            name: np.asarray(value).tobytes()
            for name, value in state.training_arrays(target, None).items()
        }
        with pytest.raises(NumericalError, match="nonfinite_gradients"):
            target.step(target.loss(bad_loss)[0], 1.0)
        assert before == {
            name: np.asarray(value).tobytes()
            for name, value in state.training_arrays(target, None).items()
        }
        target.step(target.loss(finite_loss)[0], 1.0)
        assert int(target.optimizer.step) == 2
