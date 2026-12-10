"""Warm forks inherit Adam while the learning schedule starts at update one."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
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
from manabot.backends.torch.checkpoint import BACKEND, assemble, load_policy
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.state import adam_state, policy_arrays
from manabot.env.match import Match
from manabot.env.observation import FACT_KINDS, ObservationSpace, encode_policy_batch
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.model.catalog import discover_checkpoints
from manabot.model.world import input_columns
from manabot.model.writer_catalog import WriterCatalog
from manabot.policy.binding import packed
from manabot.policy.checkpoint import (
    checkpoint_buffer_arrays,
    policy_from_arrays,
    read_safetensors,
    take_checkpoint_buffers,
    write_safetensors,
)
from manabot.policy.protocol import BackendPolicy
from manabot.policy.readings import ColumnReading, Reading, Sized, fresh_readings
from manabot.recipes.builders import gray_ogre_self_play
from manabot.semantic.learning import TOKEN_KINDS
from manabot.training.decks import UniformDecks
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    Kickstart,
    LearnerDecisionSchedule,
)
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import CLOCKS, Counts, SelfPlay, self_play
from manabot.training.state.training_setup import buffer_digests
from manabot.training.updates.damped_policy import update_damped_iteration
import managym
from tests.fixtures.self_play import captured_rollout, same_arrays
from tests.fixtures.training_records import recording


def fork_settings(*, ema: float | None = 0.999) -> SelfPlay:
    return gray_ogre_self_play(horizon=4).model_copy(
        update={
            "learning": DampedPolicyLearning(
                gradient="damped_policy", min_advantage=0, ema=ema
            ),
            "batch_closure": "exact-quota",
            "transitions": 4,
            "checkpoint_every": 2,
        }
    )


@contextmanager
def earlier_inputs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Write a parent from before a column, play route and fact kind were added."""

    def readings(space: ObservationSpace) -> dict[str, tuple[ColumnReading, ...]]:
        values = fresh_readings(space)
        actions = list(values["actions"])
        route = input_columns(space)["actions"].index("play_route")
        actions[route] = Sized(Reading.ONE_HOT, 10)
        values["actions"] = tuple(actions[:-1])
        return values

    with monkeypatch.context() as patch:
        patch.setattr(torch_policy, "fresh_readings", readings)
        patch.setattr(torch_runtime, "FACT_KINDS", FACT_KINDS - 1)
        yield


def same_decisions(
    first: BackendPolicy, second: BackendPolicy, settings: SelfPlay
) -> None:
    env = managym.Env(seed=7, skip_trivial=True)
    observation, _ = env.reset(Match(loop.root_match(settings)).to_rust())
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


def test_zero_rate_update_fills_adam_without_moving_weights() -> None:
    with torch_runtime.scoped(1, "float32", "cpu"):
        weights, batch = captured_rollout()
        learner = Learner(assemble(weights), "cpu", minibatch_rows=batch.actions.size)
        agent = learner.agent
        initial = {key: value.copy() for key, value in policy_arrays(agent).items()}
        learning = DampedPolicyLearning(
            gradient="damped_policy", warmup_updates=1, min_advantage=0
        )

        first = update_damped_iteration(learner, batch, learning, 1)
        assert first["learning_rate"] == 0
        assert first["numerical"]["optimizer_steps"] == 1
        same_arrays(policy_arrays(agent), initial)
        adam = adam_state(learner, step=1)
        assert max(adam.param_steps.values()) == 1
        assert any(np.any(moment) for moment in adam.exp_avg.values())
        assert any(np.any(moment) for moment in adam.exp_avg_sq.values())

        second = update_damped_iteration(learner, batch, learning, 2)
        assert second["learning_rate"] == learning.learning_rate_max
        assert second["numerical"]["optimizer_steps"] == 1
        assert any(
            not np.array_equal(value, initial[key])
            for key, value in policy_arrays(agent).items()
        )


def test_resume_legacy_run_without_new_learning_defaults(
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
    # The learner milestone setting was introduced alongside warmup.
    del first["settings"]["checkpoint_learner"]
    assert first["settings"]["learning"].pop("warmup_updates") == 0
    assert first["settings"]["learning"].pop("snapshot_value_lambda") is None
    assert first["settings"]["learning"].pop("snapshot_critic_scope") == "filtered"
    assert first["settings"]["learning"].pop("separate_critic_clip") is False
    attempt.write_text(json.dumps(first))
    selected = read_state(out / "state")
    assert selected is not None
    state = selected.path / "state.json"
    saved = json.loads(state.read_bytes())
    assert saved["extra"]["learning"].pop("warmup_updates") == 0
    assert saved["extra"]["learning"].pop("snapshot_value_lambda") is None
    assert saved["extra"]["learning"].pop("snapshot_critic_scope") == "filtered"
    assert saved["extra"]["learning"].pop("separate_critic_clip") is False
    state.write_text(json.dumps(saved))
    # Keep the learner paired with the historical counts.
    learner_file = state.parent / "learner.safetensors"
    arrays, header = read_safetensors(learner_file)
    header["counts_sha256"] = canonical_sha256(saved["extra"])
    write_safetensors(learner_file, arrays, header)

    with pytest.raises(ValueError, match="resumed learning settings differ"):
        train(learning.model_copy(update={"warmup_updates": 3}), resume=True)

    assert train(learning, resume=True).name == "00000002-ema.safetensors"
    assert (out / "policies/00000002-learner.safetensors").is_file()
    selected = read_state(out / "state")
    assert selected is not None and selected.record.at["updates"] == 2
    counts = selected.record.extra
    assert counts is not None and counts["learning"]["warmup_updates"] == 0
    assert counts["learning"]["snapshot_value_lambda"] is None
    assert counts["learning"]["snapshot_critic_scope"] == "filtered"
    assert counts["learning"]["separate_critic_clip"] is False


def test_resume_with_default_learner_milestones_after_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = fork_settings()
    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    record = partial(
        recording,
        experiment="test",
        run="milestones",
        clocks=CLOCKS,
        directory=tmp_path / "track",
    )
    with record() as run:
        disabled = settings.model_copy(update={"checkpoint_learner": False})
        policy = self_play(disabled, run, updates=2)
    assert policy.is_file()
    policies = out / "policies"
    assert not list(policies.glob("*-learner.safetensors"))
    selected = read_state(out / "state")
    assert selected is not None and selected.record.at["updates"] == 2
    saved, _ = read_safetensors(selected.path / "learner.safetensors")

    records = out / "runs/test/milestones/_training"
    config_path = records / "config.json"
    original_config = config_path.read_bytes()
    first = json.loads(original_config)
    assert first["settings"]["checkpoint_learner"] is False
    with record(resume=True) as run:
        self_play(settings, run, updates=3)

    backfilled = policies / "00000002-learner.safetensors"
    assert sorted(policies.glob("*-learner.safetensors")) == [
        backfilled,
        policies / "00000003-learner.safetensors",
    ]
    resumed = json.loads((records / "attempts/2.json").read_bytes())
    assert resumed["settings"]["checkpoint_learner"] is True
    assert resumed["learner_digest"] == first["learner_digest"]
    assert config_path.read_bytes() == original_config

    expected, header = read_safetensors(backfilled)
    _, raw_header = read_safetensors(policies / "00000002-raw.safetensors")
    assert json.loads(header["policy"]) == raw_header
    same_arrays({key: expected[key] for key in saved}, saved)
    assert int(expected["adam/step"]) > 0

    arm_out = tmp_path / "arm"
    monkeypatch.setenv("ETUDE_OUT", str(arm_out))
    with record(run="arm") as run:
        arm = settings.model_copy(update={"pretrained": backfilled})
        self_play(arm, run, updates=1)
    initial, initial_header = read_safetensors(
        arm_out / "policies/00000000-learner.safetensors"
    )
    same_arrays(initial, expected)
    assert initial_header["param_steps"] == header["param_steps"]


def test_fork_from_shipped_learner_after_parent_advances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = fork_settings()
    track_dir = tmp_path / "track"
    storage = DirectoryStorage(tmp_path / "storage")
    monkeypatch.delenv("ETUDE_OUT", raising=False)
    monkeypatch.setenv("ETUDE_EXPERIMENT", "test")
    monkeypatch.setenv("ETUDE_RUN", "parent")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(track_dir))
    with (
        earlier_inputs(monkeypatch),
        recording(
            experiment="test",
            run="parent",
            seed=19,
            clocks=CLOCKS,
            directory=track_dir,
            storages=(storage,),
        ) as run,
    ):
        self_play(parent, run, updates=4)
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
            return self_play(settings, run, updates=updates)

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
    raw, _ = load_policy(parent_out / "policies/00000002-raw.safetensors")
    started, _ = load_policy(arm_out / "policies/00000000-raw.safetensors")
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


def sampled_fork_settings() -> SelfPlay:
    settings = fork_settings()
    return settings.model_copy(
        update={
            "match": None,
            "deck_source": UniformDecks(
                decks=(
                    managym.Deck({"Forest": 20, "Gray Ogre": 20}),
                    managym.Deck({"Mountain": 20, "Gray Ogre": 20}),
                )
            ),
            "model": settings.model.model_copy(update={"world": managym.WORLD_SETUP}),
        }
    )


def test_fork_rebinds_ema_and_adam_after_catalog_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = sampled_fork_settings()
    with earlier_inputs(monkeypatch):
        result = loop.fresh_iteration(parent, seed=42, out=tmp_path / "parent")
    milestone = result.checkpoint.with_name("00000001-learner.safetensors")
    tensors, header = read_safetensors(milestone)
    buffers = take_checkpoint_buffers(tensors)
    record = json.loads(header["policy"])
    writer: WriterCatalog = json.loads(record["writer_catalog"])
    binding = json.loads(record["world_binding"])
    inputs = json.loads(header["inputs"])
    token_table = "semantic_cards.token_embedding.weight"
    name_table = "name_candidates.embedding.weight"
    token_keys = "semantic_cards.record_token_keys"
    token_rows = "semantic_cards.record_token_rows"
    programs = "semantic_cards.tokens"
    new_card = writer["definition_keys"].index("vow.aim_for_the_head")
    new_program = buffers[programs][new_card].copy()
    new_name = "Aim for the Head"
    names = writer["naming_catalog"]
    name_indices = [0] + [
        index
        for index in range(len(names), 0, -1)
        if names[index - 1]["name"] != new_name
    ]
    writer["definition_keys"].pop(new_card)
    writer["naming_catalog"] = [names[index - 1] for index in name_indices[1:]]
    for candidate in writer["naming_catalog"]:
        definition = candidate["definition"]
        if definition is not None and definition > new_card:
            candidate["definition"] = definition - 1
    writer["world_digest"] = binding["world_digest"] = "0" * 64
    binding["naming_vocabulary"] = canonical_sha256(writer["naming_catalog"])

    def key(kind: int, spelling: str) -> int:
        return packed(kind, managym.catalog_token_value(spelling))

    text = TOKEN_KINDS["text"]
    variant = TOKEN_KINDS["variant"]
    new_key = key(text, new_name)
    seeded_key = key(text, "Ally Token")
    renamed_key = key(variant, "Effect::Counter")
    retired_key = key(variant, "Effect::CounterAbility")
    rows = dict(
        zip(buffers[token_keys].tolist(), buffers[token_rows].tolist(), strict=True)
    )
    renamed_row = rows[renamed_key]
    retired_row = rows[new_key]
    seed_row = rows[key(text, "Ally")]
    rows[key(variant, "Effect::CounterSpell")] = rows.pop(renamed_key)
    rows[retired_key] = rows.pop(new_key)
    del rows[seeded_key]
    reference = TOKEN_KINDS["definition_ref"] << 32
    assert reference + new_card not in rows
    rows = {
        k - (reference + new_card < k < reference + (1 << 32)): row
        for k, row in rows.items()
    }
    buffers[token_keys] = np.asarray(sorted(rows))
    buffers[token_rows] = np.asarray([rows[k] for k in buffers[token_keys]])
    buffers[programs] = np.delete(buffers[programs], new_card, axis=0)
    buffers[programs][0, 0] = retired_row
    lengths = "semantic_cards.lengths"
    buffers[lengths] = np.delete(buffers[lengths], new_card)
    definitions = "semantic_cards.definition_rows"
    lookup = np.delete(buffers[definitions], new_card + 1)
    buffers[definitions] = lookup - (lookup > new_card + 1)
    name_defs = "name_candidates.definitions"
    lookup = buffers[name_defs][name_indices]
    buffers[name_defs] = lookup - (lookup > new_card + 1)
    buffers["name_candidates.program_rows"] = buffers[definitions][buffers[name_defs]]

    # Distinguish Adam rows even for parameters unused by the fixture's games.
    steps = json.loads(header["param_steps"])
    for name in (token_table, name_table):
        steps[name] = int(tensors["adam/step"])
        raw = tensors[f"raw/{name}"]
        indices = np.arange(1, len(raw) + 1, dtype=np.float32)[:, None]
        tensors[f"adam/exp_avg/{name}"] = np.broadcast_to(indices / 4096, raw.shape)
        tensors[f"adam/exp_avg_sq/{name}"] = np.broadcast_to(indices / 8192, raw.shape)
    for field in ("raw", "ema", "adam/exp_avg", "adam/exp_avg_sq"):
        tensors[f"{field}/{name_table}"] = tensors[f"{field}/{name_table}"][
            name_indices
        ]
    raw = {
        k.removeprefix("raw/"): value
        for k, value in tensors.items()
        if k.startswith("raw/")
    }
    record.update(world_binding=json.dumps(binding), writer_catalog=json.dumps(writer))
    receipt = policy_from_arrays(raw, buffers, record).receipt()
    record["architecture"] = receipt.model_dump_json()
    inputs["policy_input"]["buffers"] = buffer_digests(buffers)
    header.update(
        policy=json.dumps(record),
        inputs=json.dumps(inputs),
        param_steps=json.dumps(steps),
    )
    source = tmp_path / "earlier-learner.safetensors"
    sibling = tmp_path / "earlier-raw.safetensors"
    write_safetensors(source, {**tensors, **checkpoint_buffer_arrays(buffers)}, header)
    write_safetensors(sibling, {**raw, **checkpoint_buffer_arrays(buffers)}, record)

    arm = parent.model_copy(
        update={
            "pretrained": source,
            "learning": parent.learning.model_copy(update={"warmup_updates": 1}),
        }
    )
    published, _ = load_policy(sibling)
    fresh = loop.fresh_iteration(arm, seed=92, out=tmp_path / "fresh")
    assert fresh.counts.optimizer_updates > int(tensors["adam/step"])
    same_arrays(policy_arrays(fresh.raw), policy_arrays(published))

    out = tmp_path / "out"
    monkeypatch.setenv("ETUDE_OUT", str(out))

    def train(*, resume: bool = False) -> None:
        with recording(
            experiment="test",
            run="catalog-fork",
            clocks=CLOCKS,
            directory=tmp_path / "track",
            resume=resume,
        ) as run:
            self_play(arm, run, updates=1)

    with monkeypatch.context() as patch:
        patch.setattr(
            loop, "step", Mock(side_effect=RuntimeError("interrupted before save"))
        )
        with pytest.raises(RuntimeError, match="interrupted before save"):
            train()
    initial = out / "policies/00000000-learner.safetensors"
    restored, restored_header = read_safetensors(initial)
    np.testing.assert_array_equal(restored["adam/step"], tensors["adam/step"])
    assert json.loads(restored_header["param_steps"]) == steps
    bound_rows = dict(
        zip(
            restored[f"buffer/{token_keys}"].tolist(),
            restored[f"buffer/{token_rows}"].tolist(),
            strict=True,
        )
    )
    assert new_key in bound_rows
    assert retired_key not in bound_rows
    np.testing.assert_array_equal(restored[f"buffer/{programs}"][new_card], new_program)
    bound_retired = restored[f"buffer/{programs}"][0, 0]
    bound_names = {
        candidate.name: i for i, candidate in enumerate(managym.naming_catalog(), 1)
    }
    writer_names = {
        candidate["name"]: i for i, candidate in enumerate(writer["naming_catalog"], 1)
    }
    retained_name = writer["naming_catalog"][0]["name"]
    assert bound_names[retained_name] != writer_names[retained_name]
    for field in ("raw", "ema", "adam/exp_avg", "adam/exp_avg_sq"):
        old = tensors[f"{field}/{token_table}"]
        bound = restored[f"{field}/{token_table}"]
        np.testing.assert_array_equal(bound[bound_rows[renamed_key]], old[renamed_row])
        np.testing.assert_array_equal(bound[bound_retired], old[retired_row])
        weights = field in ("raw", "ema")
        np.testing.assert_array_equal(
            bound[bound_rows[new_key]], old[1:].mean(0) if weights else 0
        )
        np.testing.assert_array_equal(
            bound[bound_rows[seeded_key]], old[seed_row] if weights else 0
        )
        old = tensors[f"{field}/{name_table}"]
        bound = restored[f"{field}/{name_table}"]
        np.testing.assert_array_equal(
            bound[bound_names[retained_name]], old[writer_names[retained_name]]
        )
        np.testing.assert_array_equal(
            bound[bound_names[new_name]], old[1:].mean(0) if weights else 0
        )
    same_arrays(
        {
            k.removeprefix("raw/"): value
            for k, value in restored.items()
            if k.startswith("raw/")
        },
        policy_arrays(published),
    )
    started, _ = load_policy(initial.with_name("00000000-raw.safetensors"))
    same_decisions(published, started, arm)
    initial.unlink()
    source.unlink()
    train(resume=True)
    same_arrays(read_safetensors(initial)[0], restored)

    buffers[token_keys][0] = packed(variant, 12345)
    inputs["policy_input"]["buffers"] = buffer_digests(buffers)
    header["inputs"] = json.dumps(inputs)
    write_safetensors(source, {**tensors, **checkpoint_buffer_arrays(buffers)}, header)
    with pytest.raises(
        ValueError, match="unexplained record_token key.*token_renames.rs"
    ):
        loop.fresh_iteration(arm, seed=92, out=tmp_path / "unknown-key")


def test_learner_milestone_checks_input_contract_and_stays_out_of_policy_discovery(
    tmp_path: Path,
) -> None:
    parent = fork_settings(ema=None)
    result = loop.fresh_iteration(parent, seed=42, out=tmp_path / "parent")
    milestone = result.checkpoint.with_name("00000001-learner.safetensors")
    expected, header = read_safetensors(milestone)
    assert header["has_ema"] == "false"
    with pytest.raises(ValueError, match="is a learner file"):
        load_policy(milestone)
    summaries, _ = discover_checkpoints([milestone.parent], backend=BACKEND)
    assert [summary.path for summary in summaries] == [result.checkpoint]

    arm = fork_settings().model_copy(update={"pretrained": milestone})
    belief = arm.model_copy(
        update={"model": arm.model.model_copy(update={"belief_count_buckets": 1})}
    )
    with pytest.raises(ValueError, match="self-play does not produce belief inputs"):
        loop.fresh_iteration(belief, seed=92, out=tmp_path / "belief")
    teacher = arm.model_copy(
        update={
            "teacher": milestone,
            "learning": arm.learning.model_copy(
                update={"kickstart": Kickstart(policy_weight=0.1, fade_updates=1)}
            ),
        }
    )
    with pytest.raises(ValueError, match="SelfPlay.teacher requires a published"):
        loop.fresh_iteration(teacher, seed=92, out=tmp_path / "teacher")

    model = arm.model.model_copy(update={"hidden_dim": 32})
    with pytest.raises(
        ValueError, match=r"pretrained learner.*model settings differ.*\(hidden_dim\)"
    ):
        loop.fresh_iteration(
            arm.model_copy(update={"model": model}),
            seed=92,
            out=tmp_path / "model",
        )
    observation = arm.observation.model_copy(
        update={"max_actions": arm.observation.max_actions + 1}
    )
    with pytest.raises(
        ValueError, match="pretrained learner.*observation config differs"
    ):
        loop.fresh_iteration(
            arm.model_copy(update={"observation": observation}),
            seed=92,
            out=tmp_path / "observation",
        )

    # A rolling save's learner carries tensors without the milestone header.
    save = tmp_path / "save" / "learner.safetensors"
    save.parent.mkdir()
    rolling = {
        key: header[key] for key in ("schema", "has_ema", "observation", "param_steps")
    }
    write_safetensors(save, expected, rolling)
    with pytest.raises(
        ValueError, match=r"out/policies/NNNNNNNN-learner\.safetensors"
    ) as refused:
        loop.fresh_iteration(
            arm.model_copy(update={"pretrained": save}),
            seed=92,
            out=tmp_path / "rolling",
        )
    assert str(refused.value).startswith(f"SelfPlay.pretrained: {save} ")

    def reject(
        name: str,
        reason: str,
        *,
        tensors: dict[str, np.ndarray] = expected,
        metadata: dict[str, str] = header,
    ) -> None:
        path = tmp_path / f"{name}.safetensors"
        write_safetensors(path, tensors, metadata)
        with pytest.raises(ValueError, match=reason):
            loop.fresh_iteration(
                arm.model_copy(update={"pretrained": path}),
                seed=92,
                out=tmp_path / name,
            )

    inputs = json.loads(header["inputs"])
    inputs["policy_input"]["readings"] = {}
    reject(
        "readings",
        "input readings differ",
        metadata={**header, "inputs": json.dumps(inputs)},
    )

    buffer_key = "buffer/name_candidates.definitions"
    definitions = expected[buffer_key].copy()
    definitions[0] ^= 1
    reject(
        "buffers",
        r"milestone lookup buffers differ from the recorded digests.*name_candidates\.definitions",
        tensors={**expected, buffer_key: definitions},
    )

    policy = json.loads(header["policy"])
    columns = json.loads(policy["input_columns"])
    columns["actions"][:2] = reversed(columns["actions"][:2])
    reordered = {**policy, "input_columns": json.dumps(columns)}
    reject(
        "reordered",
        "incompatible actions columns",
        metadata={**header, "policy": json.dumps(reordered)},
    )

    binding = json.loads(policy["world_binding"])
    assert binding["setups"]
    binding["naming_vocabulary"] = "0" * 64
    different = {**policy, "world_binding": json.dumps(binding)}
    reject(
        "different-names",
        "world/setup/input binding differs.*naming_vocabulary",
        metadata={**header, "policy": json.dumps(different)},
    )

    reject(
        "legacy-learner",
        r"predates policy records.*sibling \d{8}-raw\.safetensors with warmup_updates",
        tensors={
            key: value
            for key, value in expected.items()
            if not key.startswith("buffer/")
        },
        metadata={key: value for key, value in header.items() if key != "policy"},
    )

    second_moment = next(key for key in expected if key.startswith("adam/exp_avg_sq/"))
    for value, reason in ((-1, "negative second moment"), (np.nan, "nonfinite moment")):
        corrupt = expected[second_moment].copy()
        corrupt.flat[0] = value
        reject(reason, reason, tensors={**expected, second_moment: corrupt})


def test_learner_fork_refuses_catalog_drift_with_hashed_records(tmp_path: Path) -> None:
    settings = sampled_fork_settings()
    parent = settings.model_copy(
        update={
            "model": settings.model.model_copy(update={"record_vocabulary": "hashed"})
        }
    )
    result = loop.fresh_iteration(parent, seed=42, out=tmp_path / "parent")
    source = result.checkpoint.with_name("00000001-learner.safetensors")
    tensors, header = read_safetensors(source)
    record = json.loads(header["policy"])
    for key in ("world_binding", "writer_catalog"):
        saved = json.loads(record[key])
        saved["world_digest"] = "0" * 64
        record[key] = json.dumps(saved)
    write_safetensors(source, tensors, {**header, "policy": json.dumps(record)})
    with pytest.raises(
        ValueError,
        match="rebinding card programs requires the catalog record vocabulary",
    ):
        loop.fresh_iteration(
            parent.model_copy(update={"pretrained": source}),
            seed=92,
            out=tmp_path / "arm",
        )


def test_fresh_iteration_forks_without_an_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = fork_settings(ema=None)
    with earlier_inputs(monkeypatch):
        result = loop.fresh_iteration(parent, seed=42, out=tmp_path / "parent")
    source = result.checkpoint.with_name("00000001-learner.safetensors")
    expected, _ = read_safetensors(source)
    raw = {
        key.removeprefix("raw/"): value
        for key, value in expected.items()
        if key.startswith("raw/")
    }
    arm = parent.model_copy(
        update={
            "pretrained": source,
            "checkpoint_learner": False,
            "learning": parent.learning.model_copy(
                update={"ema": 0.5, "warmup_updates": 1}
            ),
        }
    )
    fork = loop.fresh_iteration(arm, seed=92, out=tmp_path / "arm")
    assert fork.checkpoint.is_file()
    assert not list(fork.checkpoint.parent.glob("*-learner.safetensors"))
    assert fork.counts.ema_update_offset is None
    assert fork.counts.optimizer_updates > int(expected["adam/step"])
    same_arrays(policy_arrays(fork.raw), raw)
    assert fork.ema is not None
    same_arrays(policy_arrays(fork.ema), raw)
    published, _ = load_policy(result.checkpoint)
    cold, _ = loop.create(
        arm.model_copy(update={"pretrained": result.checkpoint}),
        seed=92,
    )
    assert raw["facts.kind.weight"].shape[0] == FACT_KINDS
    same_decisions(published, fork.raw, arm)
    same_decisions(published, cold.agent, arm)


def set_header(path: Path, **changes: str | None) -> None:
    """Rewrite safetensors metadata in place; None removes a key."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + size])
    for key, value in changes.items():
        if value is None:
            header["__metadata__"].pop(key, None)
        else:
            header["__metadata__"][key] = value
    encoded = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + raw[8 + size :])


def test_warm_fork_carries_the_ema_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = fork_settings(ema=0.99)
    decays: list[float] = []
    update_ema = loop.update_ema

    def recording(ema, agent, decay: float) -> None:
        decays.append(decay)
        update_ema(ema, agent, decay)

    monkeypatch.setattr(loop, "update_ema", recording)
    with earlier_inputs(monkeypatch):
        result = loop.fresh_iteration(parent, seed=42, out=tmp_path / "parent")
    assert decays == [pytest.approx(0.1)]
    source = result.checkpoint.with_name("00000001-learner.safetensors")
    _, header = read_safetensors(source)
    assert header["update"] == header["ema_updates"] == "1"

    def fork(name: str, **changes: str | None):
        staged = tmp_path / f"{name}-start.safetensors"
        staged.write_bytes(source.read_bytes())
        set_header(staged, **changes)
        arm = parent.model_copy(update={"pretrained": staged})
        decays.clear()
        return loop.fresh_iteration(arm, seed=92, out=tmp_path / name)

    with earlier_inputs(monkeypatch):
        # (a) A mature parent blends at the capped rate on the fork's first update.
        mature = fork("mature", ema_updates="1000")
        assert mature.counts.ema_update_offset == 1000
        assert mature.counts.updates == 1 and mature.counts.ema_updates() == 1001
        assert decays == [0.99]
        resumed = Counts.model_validate_json(mature.counts.model_dump_json())
        assert resumed.ema_update_offset == 1000
        # (b) An early parent continues the warmup instead of restarting it.
        early = fork("early", ema_updates="2")
        assert early.counts.ema_update_offset == 2
        assert decays == [pytest.approx(3 / 12)]
        # (c) A chained fork writes the cumulative clock.
        _, chained = read_safetensors(
            tmp_path / "mature/policies/00000001-learner.safetensors"
        )
        assert chained["ema_updates"] == "1001"
        # Milestones from before the key fall back to `update`.
        legacy = fork("legacy", ema_updates=None)
        assert legacy.counts.ema_update_offset == 1
        assert decays == [pytest.approx(2 / 11)]
        with pytest.raises(ValueError):
            fork("negative", ema_updates="-1")
