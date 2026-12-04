"""Warm forks inherit Adam while the learning schedule starts at update one."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import Mock

from etude.storage import DirectoryStorage, run_prefix
from etude.train.read import read
from etude.train.state import read_state
import numpy as np
from pydantic import ValidationError
import pytest

from manabot.backends.torch import policy as torch_policy, runtime as torch_runtime
from manabot.env.match import Match
from manabot.env.observation import FACT_KINDS, ObservationSpace, encode_policy_batch
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.model.catalog import discover_checkpoints
from manabot.model.world import input_columns
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.policy.protocol import BackendPolicy
from manabot.policy.readings import ColumnReading, Reading, Sized, fresh_readings
from manabot.recipes.builders import gray_ogre_self_play
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    Kickstart,
    LearnerDecisionSchedule,
)
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.updates.damped_policy import update_damped_iteration
import managym
from tests.fixtures.self_play import same_arrays
from tests.fixtures.training_records import recording
from tests.training.backend_fixtures import installed_backend, legacy_capture


def fork_settings(*, ema: float | None = 0.999) -> SelfPlay:
    return gray_ogre_self_play(horizon=4).model_copy(
        update={
            "learning": DampedPolicyLearning(
                gradient="damped_policy", min_advantage=0, ema=ema
            ),
            "batch_closure": "exact-quota",
            "transitions": 4,
            "checkpoint_every": 2,
            "checkpoint_learner": True,
        }
    )


@contextmanager
def earlier_inputs(monkeypatch: pytest.MonkeyPatch, *, backend: str) -> Iterator[None]:
    """Write a parent from before a column, play route and fact kind were added."""

    def readings(space: ObservationSpace) -> dict[str, tuple[ColumnReading, ...]]:
        values = fresh_readings(space)
        actions = list(values["actions"])
        route = input_columns(space)["actions"].index("play_route")
        actions[route] = Sized(Reading.ONE_HOT, 10)
        values["actions"] = tuple(actions[:-1])
        return values

    with monkeypatch.context() as patch:
        if backend == "torch":
            patch.setattr(torch_policy, "fresh_readings", readings)
            patch.setattr(torch_runtime, "FACT_KINDS", FACT_KINDS - 1)
        else:
            runtime = pytest.importorskip("manabot.backends.mlx.runtime")
            patch.setattr(runtime, "fresh_readings", readings)
        yield


def same_decisions(
    first: BackendPolicy, second: BackendPolicy, settings: SelfPlay
) -> None:
    assert settings.match is not None
    env = managym.Env(seed=7, skip_trivial=True)
    observation, _ = env.reset(Match(settings.match).to_rust())
    batch = encode_policy_batch(first.observation_space, [observation])
    for expected, actual in zip(
        first.evaluate(first.prepare(batch)),
        second.evaluate(second.prepare(batch)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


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


@pytest.mark.parametrize(
    ("writer", "reader"), [("torch", "torch"), ("mlx", "torch"), ("torch", "mlx")]
)
def test_fork_from_shipped_learner_after_parent_advances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
    reader: str,
) -> None:
    parent_backend = installed_backend(writer)
    arm_backend = installed_backend(reader)
    parent = fork_settings()
    track_dir = tmp_path / "track"
    storage = DirectoryStorage(tmp_path / "storage")
    monkeypatch.delenv("ETUDE_OUT", raising=False)
    monkeypatch.setenv("ETUDE_EXPERIMENT", "test")
    monkeypatch.setenv("ETUDE_RUN", "parent")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(track_dir))
    with (
        earlier_inputs(monkeypatch, backend=writer),
        recording(
            experiment="test",
            run="parent",
            seed=19,
            clocks=CLOCKS,
            directory=track_dir,
            storages=(storage,),
        ) as run,
    ):
        self_play(parent, run, updates=4, backend=parent_backend)
        parent_out = run.out
    selected = read_state(parent_out / "state")
    assert selected is not None and selected.record.at["updates"] == 4
    assert not (parent_out / "state/save-00000002").exists()

    shipped = read(storage, "test", "parent")
    assert [checkpoint.at["updates"] for checkpoint in shipped.checkpoints] == [0, 2, 4]
    assert all(
        checkpoint.name.endswith("-ema.safetensors")
        for checkpoint in shipped.checkpoints
    )
    learners = {
        member.path: member
        for member in shipped.out
        if member.path.endswith("-learner.safetensors")
    }
    assert learners.keys() == {
        f"policies/{update:08d}-learner.safetensors" for update in (0, 2, 4)
    }
    source = learners["policies/00000002-learner.safetensors"].input("start")
    inputs = tmp_path / "staged"
    inputs.mkdir()
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(inputs))
    stage = inputs / "start"
    stage.write_bytes(storage.get(run_prefix(shipped.address) + source.key))
    assert file_sha256(stage) == source.sha256
    expected, header = read_safetensors(stage)
    inherited_step = int(expected["adam/step"])
    assert inherited_step > 0
    assert any(
        np.any(value)
        for key, value in expected.items()
        if key.startswith("adam/exp_avg/")
    )

    monkeypatch.setenv("ETUDE_RUN", "arm")
    arm_learning = parent.learning.model_copy(
        update={"filter_scope": "actor", "logit_z_loss": 0.0}
    )
    arm = parent.model_copy(update={"pretrained": stage, "learning": arm_learning})
    arm_out = tmp_path / "arm-out"
    monkeypatch.setenv("ETUDE_OUT", str(arm_out))

    def train(settings: SelfPlay, *, resume: bool = False, updates: int = 1) -> Path:
        with recording(
            experiment="test",
            run="arm",
            seed=91,
            clocks=CLOCKS,
            directory=track_dir,
            resume=resume,
        ) as run:
            if not resume:
                assert run.input("start") == settings.pretrained
            return self_play(settings, run, updates=updates, backend=arm_backend)

    with monkeypatch.context() as patch:
        patch.setattr(
            loop, "step", Mock(side_effect=RuntimeError("interrupted before save"))
        )
        with pytest.raises(RuntimeError, match="interrupted before save"):
            train(arm)
    assert read_state(arm_out / "state") is None
    records = arm_out / "runs/test/arm/_training"
    config = json.loads((records / "config.json").read_bytes())
    attempt_path = records / "attempts/0.json"
    attempt = json.loads(attempt_path.read_bytes())
    fork = {
        "parent_learning": parent.learning.model_dump(mode="json"),
        "changed": ["filter_scope", "logit_z_loss"],
    }
    assert config["learning_fork"] == attempt["learning_fork"] == fork
    assert config["settings"]["learning"] == arm_learning.model_dump(mode="json")
    reference = config["inputs"]["pretrained"]
    assert reference["update"] == 2 and reference["sha256"] == source.sha256
    assert reference["artifact"]["key"] == source.key
    assert file_sha256(arm_out / reference["path"]) == source.sha256

    initial = arm_out / "policies/00000000-learner.safetensors"
    initial_arrays, initial_header = read_safetensors(initial)
    same_arrays(initial_arrays, expected)
    assert initial_header["param_steps"] == header["param_steps"]
    raw, _ = arm_backend.load_policy(parent_out / "policies/00000002-raw.safetensors")
    started, _ = arm_backend.load_policy(arm_out / "policies/00000000-raw.safetensors")
    assert (
        len(started.readings["actions"])
        == len(fresh_readings(started.observation_space)["actions"]) - 1
    )
    same_decisions(raw, started, arm)
    stage.unlink()
    initial.unlink()  # Observe the learner exported again after retry admission.
    assert train(arm, resume=True).name == "00000001-ema.safetensors"
    same_arrays(read_safetensors(initial)[0], expected)
    assert json.loads(attempt_path.read_bytes())["prior_attempts"][0] == attempt
    selected = read_state(arm_out / "state")
    assert selected is not None and selected.record.at["updates"] == 1
    counts = selected.record.extra
    assert counts is not None and counts["optimizer_updates"] > inherited_step
    assert counts["learning"] == arm_learning.model_dump(mode="json")

    with pytest.raises(ValueError, match="resumed learning settings differ"):
        train(
            arm.model_copy(update={"learning": parent.learning}), resume=True, updates=2
        )
    assert train(arm, resume=True, updates=2).name == "00000002-ema.safetensors"
    resumed = json.loads((records / "attempts/1.json").read_bytes())
    assert "learning_fork" not in resumed


def test_learner_milestone_checks_input_contract_and_stays_out_of_policy_discovery(
    tmp_path: Path,
) -> None:
    backend = installed_backend("torch")
    parent = fork_settings(ema=None)
    result = loop.fresh_iteration(
        parent, backend=backend, seed=42, out=tmp_path / "parent"
    )
    milestone = result.checkpoint.with_name("00000001-learner.safetensors")
    expected, header = read_safetensors(milestone)
    assert header["has_ema"] == "false"
    with pytest.raises(ValueError, match="is a learner file"):
        backend.load_policy(milestone)
    summaries, _ = discover_checkpoints([milestone.parent], backend=backend)
    assert [summary.path for summary in summaries] == [result.checkpoint]

    arm = fork_settings().model_copy(update={"pretrained": milestone})
    teacher = arm.model_copy(
        update={
            "teacher": milestone,
            "learning": arm.learning.model_copy(
                update={"kickstart": Kickstart(policy_weight=0.1, fade_updates=1)}
            ),
        }
    )
    with pytest.raises(ValueError, match="SelfPlay.teacher requires a published"):
        loop.fresh_iteration(
            teacher, backend=backend, seed=92, out=tmp_path / "teacher"
        )

    mismatches = {
        "model": arm.model_copy(
            update={"model": arm.model.model_copy(update={"hidden_dim": 32})}
        ),
        "observation": arm.model_copy(
            update={
                "observation": arm.observation.model_copy(
                    update={"max_actions": arm.observation.max_actions + 1}
                )
            }
        ),
    }
    for field, settings in mismatches.items():
        with pytest.raises(ValueError, match=f"pretrained learner.*{field}.*differ"):
            loop.fresh_iteration(
                settings, backend=backend, seed=92, out=tmp_path / field
            )
    with pytest.raises(
        ValueError, match=r"differ from the requested fork \(hidden_dim\)"
    ):
        loop.fresh_iteration(
            mismatches["model"], backend=backend, seed=92, out=tmp_path / "width"
        )

    # A rolling save's learner carries tensors without the milestone header.
    save = tmp_path / "save" / "learner.safetensors"
    save.parent.mkdir()
    rolling = {
        key: header[key] for key in ("schema", "has_ema", "observation", "param_steps")
    }
    write_safetensors(save, dict(expected), rolling)
    with pytest.raises(ValueError, match="checkpoint_learner=True") as refused:
        loop.fresh_iteration(
            arm.model_copy(update={"pretrained": save}),
            backend=backend,
            seed=92,
            out=tmp_path / "rolling",
        )
    assert str(refused.value).startswith(f"SelfPlay.pretrained: {save} ")

    policy_input = json.loads(header["inputs"])
    for field, message in (
        ("readings", "input readings differ"),
        ("buffers", "incompatible buffer"),
    ):
        bad = {
            **policy_input,
            "policy_input": {**policy_input["policy_input"], field: {}},
        }
        damaged = tmp_path / f"{field}.safetensors"
        write_safetensors(damaged, expected, {**header, "inputs": json.dumps(bad)})
        with pytest.raises(ValueError, match=message):
            loop.fresh_iteration(
                arm.model_copy(update={"pretrained": damaged}),
                backend=backend,
                seed=92,
                out=tmp_path / field,
            )

    policy_record = json.loads(header["policy"])
    columns = json.loads(policy_record["input_columns"])
    columns["actions"][:2] = reversed(columns["actions"][:2])
    policy_record["input_columns"] = json.dumps(columns)
    reordered = tmp_path / "reordered.safetensors"
    write_safetensors(
        reordered, expected, {**header, "policy": json.dumps(policy_record)}
    )
    with pytest.raises(ValueError, match="incompatible actions columns"):
        loop.fresh_iteration(
            arm.model_copy(update={"pretrained": reordered}),
            backend=backend,
            seed=92,
            out=tmp_path / "reordered",
        )


def test_fresh_iteration_forks_without_an_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = installed_backend("torch")
    parent = fork_settings(ema=None)
    with earlier_inputs(monkeypatch, backend="torch"):
        result = loop.fresh_iteration(
            parent, backend=backend, seed=42, out=tmp_path / "parent"
        )
    source = result.checkpoint.with_name("00000001-learner.safetensors")
    expected, header = read_safetensors(source)
    raw = {
        key.removeprefix("raw/"): value
        for key, value in expected.items()
        if key.startswith("raw/")
    }
    arm = parent.model_copy(
        update={
            "pretrained": source,
            "learning": parent.learning.model_copy(
                update={"ema": 0.5, "warmup_updates": 1}
            ),
        }
    )
    fork = loop.fresh_iteration(arm, backend=backend, seed=92, out=tmp_path / "arm")
    assert fork.counts.optimizer_updates > int(expected["adam/step"])
    same_arrays(backend.state.policy_arrays(fork.raw), raw)
    assert fork.ema is not None
    same_arrays(backend.state.policy_arrays(fork.ema), raw)
    published, _ = backend.load_policy(result.checkpoint)
    cold, _ = loop.create(
        arm.model_copy(update={"pretrained": result.checkpoint}),
        seed=92,
        backend=backend,
    )
    assert raw["facts.kind.weight"].shape[0] == FACT_KINDS
    same_decisions(published, fork.raw, arm)
    same_decisions(published, cold.agent, arm)

    legacy = tmp_path / "legacy-learner.safetensors"
    header.pop("policy")
    write_safetensors(
        legacy,
        {
            key: value
            for key, value in expected.items()
            if not key.startswith("buffer/")
        },
        header,
    )
    with pytest.raises(ValueError, match="input readings differ"):
        loop.fresh_iteration(
            arm.model_copy(update={"pretrained": legacy}),
            backend=backend,
            seed=92,
            out=tmp_path / "legacy",
        )
