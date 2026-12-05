"""A restored learner takes the same next Adam update, including on younger leaves."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import assemble
from manabot.backends.torch.learner import Learner, update_ema
from manabot.backends.torch.runtime import scoped
import manabot.backends.torch.state as state
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.training.learning import DampedPolicyLearning
from manabot.training.state.optimizer import AdamState, admit_adam
from manabot.training.updates.damped_policy import update_damped_iteration
from tests.fixtures.self_play import legacy_capture, same_arrays


def dense_step(learner: Learner) -> None:
    """Give every parameter the same gradient, including unused ones."""
    for parameter in learner.agent.parameters():
        parameter.grad = torch.full_like(parameter, -0.125)
    learner.optimizer.step()


def test_restore_preserves_next_update() -> None:
    with scoped(1, "float32", "cpu"):
        weights, batch = legacy_capture(seed=7, num_envs=2, decisions=6)
        original = Learner(assemble(weights), "cpu", minibatch_rows=batch.actions.size)
        raw = original.agent
        ema = deepcopy(raw)
        resumed = Learner(assemble(weights), "cpu", minibatch_rows=batch.actions.size)
        restored = resumed.agent
        restored_ema = deepcopy(restored)
        empty = state.adam_state(original, step=0)
        state.load_adam(resumed, empty)
        assert state.adam_state(resumed, step=0).param_steps == {}
        learning = DampedPolicyLearning(gradient="damped_policy", min_advantage=0)
        for iteration in (1, 2):
            row = update_damped_iteration(original, batch, learning, iteration)
            assert row["numerical"]["optimizer_steps"] == 1
            update_ema(ema, raw, 0.75)
        step = 2
        # Exercise the first update of one previously unused encoder while the
        # other unused encoders still have no Adam entry.
        original.optimizer.zero_grad(set_to_none=True)
        unused = next(p for p in raw.parameters() if p not in original.optimizer.state)
        unused.grad = torch.ones_like(unused)
        original.optimizer.step()
        step += 1

        saved = state.adam_state(original, step=step)
        assert {0, 1, 2} <= set(saved.param_steps.values())
        state.load_policy_arrays(restored, state.policy_arrays(raw))
        state.load_policy_arrays(restored_ema, state.policy_arrays(ema))
        state.load_adam(resumed, saved)
        same_arrays(state.policy_arrays(raw), state.policy_arrays(restored))
        same_arrays(state.policy_arrays(ema), state.policy_arrays(restored_ema))
        same_arrays(state.policy_buffers(raw), state.policy_buffers(restored))
        actual = state.adam_state(resumed, step=step)
        assert actual.param_steps == saved.param_steps
        same_arrays(actual.exp_avg, saved.exp_avg)
        same_arrays(actual.exp_avg_sq, saved.exp_avg_sq)

        original.set_learning_rate(0.001)
        resumed.set_learning_rate(0.001)
        dense_step(original)
        dense_step(resumed)
        same_arrays(state.policy_arrays(raw), state.policy_arrays(restored))
        assert (
            state.adam_state(resumed, step=step + 1).param_steps
            == state.adam_state(original, step=step + 1).param_steps
        )


def test_adam_rejects_mismatched_clock_and_invalid_moments() -> None:
    moments = {"weight": np.ones(2, dtype=np.float32)}
    adam = AdamState(2, {"weight": 1}, moments, dict(moments))
    with pytest.raises(ValueError, match="adam/step"):
        admit_adam(adam, {"weight": (2,)}, step=1)
    adam.exp_avg_sq["weight"] = np.full(2, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="adam/exp_avg_sq/weight"):
        admit_adam(adam, {"weight": (2,)}, step=2)


def test_unsigned_sampling_words_round_trip(tmp_path: Path) -> None:
    words = {
        dtype.__name__: np.array([0, np.iinfo(dtype).max], dtype=dtype)
        for dtype in (np.uint16, np.uint32, np.uint64)
    }
    path = tmp_path / "sampling.safetensors"
    write_safetensors(path, words, {})
    restored, _ = read_safetensors(path)
    same_arrays(words, restored)
