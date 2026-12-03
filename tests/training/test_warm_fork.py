"""Damped-policy warm starts preserve the update clock and Adam state."""

import json
from pathlib import Path

from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest

from manabot.infra.identity import canonical_sha256
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.recipes.builders import gray_ogre_self_play
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    LearnerDecisionSchedule,
)
from manabot.training.loops.self_play import CLOCKS, self_play
from manabot.training.updates.damped_policy import update_damped_iteration
from tests.fixtures.self_play import same_arrays
from tests.fixtures.training_records import recording
from tests.training.backend_fixtures import installed_backend, legacy_capture


@pytest.mark.parametrize("clock", ["update", "mapped", "decisions"])
def test_warmup_scales_the_clamped_rate_on_absolute_updates(clock: str) -> None:
    cold = DampedPolicyLearning(
        gradient="damped_policy",
        iteration_schedule=IterationSchedule(steps=4) if clock == "mapped" else None,
        decision_schedule=(
            LearnerDecisionSchedule(transitions=400) if clock == "decisions" else None
        ),
    )
    warm = cold.model_copy(update={"warmup_updates": 3})
    assert cold.model_dump(mode="json")["warmup_updates"] == 0
    for update, scale in enumerate((0.0, 1 / 3, 2 / 3, 1.0, 1.0), start=1):
        completed = (update - 1) * 100
        if cold.iteration_schedule is not None:
            position = cold.iteration_schedule.at(update)
        elif cold.decision_schedule is not None:
            position = cold.decision_schedule.at(completed)
        else:
            position = update
        rate = cold.learning_rate_scale / position**cold.learning_rate_power
        rate = min(cold.learning_rate_max, max(cold.learning_rate_min, rate))
        tau = cold.tau_scale / position**cold.tau_power
        assert cold.rates(update, learner_transitions=completed) == (rate, tau)
        assert warm.rates(update, learner_transitions=completed) == (rate * scale, tau)


@pytest.mark.parametrize("invalid", [-1, 1.5, "3", True])
def test_warmup_requires_a_nonnegative_integer(invalid: object) -> None:
    with pytest.raises(ValidationError, match="warmup_updates"):
        DampedPolicyLearning.model_validate(
            {"gradient": "damped_policy", "warmup_updates": invalid}
        )


@pytest.mark.parametrize("name", ["torch", "mlx"])
def test_zero_rate_update_fills_adam_without_moving_weights(name: str) -> None:
    backend = installed_backend(name, precision="float32")
    with backend.runtime.scoped(1, "float32", "cpu"):
        weights, batch = legacy_capture(seed=7, num_envs=2, decisions=6)
        agent, learner = backend.load(weights, minibatch_rows=batch.actions.size)
        state = backend.state
        initial = {
            key: value.copy() for key, value in state.policy_arrays(agent).items()
        }
        learning = DampedPolicyLearning(
            gradient="damped_policy", warmup_updates=1, min_advantage=0
        )

        first = update_damped_iteration(backend, learner, batch, learning, 1)
        assert first["learning_rate"] == 0
        assert first["numerical"]["optimizer_steps"] == 1
        same_arrays(state.policy_arrays(agent), initial)
        adam = state.adam_state(learner, step=1)
        assert max(adam.param_steps.values()) == 1
        assert any(np.any(moment) for moment in adam.exp_avg.values())
        assert any(np.any(moment) for moment in adam.exp_avg_sq.values())

        second = update_damped_iteration(backend, learner, batch, learning, 2)
        assert second["learning_rate"] == learning.learning_rate_max
        assert second["numerical"]["optimizer_steps"] == 1
        assert any(
            not np.array_equal(value, initial[key])
            for key, value in state.policy_arrays(agent).items()
        )


def test_resume_legacy_run_without_warmup_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    learning = DampedPolicyLearning(gradient="damped_policy")
    settings = gray_ogre_self_play(horizon=2).model_copy(
        update={"learning": learning, "transitions": 4}
    )
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))

    def train(config: DampedPolicyLearning, *, resume: bool = False) -> Path:
        with recording(
            experiment="test",
            run="warmup",
            clocks=CLOCKS,
            directory=tmp_path / "track",
            resume=resume,
        ) as run:
            return self_play(
                settings.model_copy(update={"learning": config}),
                run,
                updates=2 if resume else 1,
            )

    train(learning)
    records = out / "runs/test/warmup/_training"
    attempt = records / "attempts/0.json"
    first = json.loads(attempt.read_bytes())
    assert first["settings"]["learning"].pop("warmup_updates") == 0
    attempt.write_text(json.dumps(first))
    selected = read_state(out / "state")
    assert selected is not None
    state = selected.path / "state.json"
    saved = json.loads(state.read_bytes())
    assert saved["extra"]["learning"].pop("warmup_updates") == 0
    state.write_text(json.dumps(saved))
    # Keep the learner paired with the counts a pre-warmup writer would record.
    learner_file = state.parent / "learner.safetensors"
    arrays, header = read_safetensors(learner_file)
    header["counts_sha256"] = canonical_sha256(saved["extra"])
    write_safetensors(learner_file, arrays, header)

    with pytest.raises(ValueError, match="resumed learning settings differ"):
        train(learning.model_copy(update={"warmup_updates": 3}), resume=True)

    assert train(learning, resume=True).name == "00000002-ema.safetensors"
    selected = read_state(out / "state")
    assert selected is not None and selected.record.at["updates"] == 2
    counts = selected.record.extra
    assert counts is not None and counts["learning"]["warmup_updates"] == 0
