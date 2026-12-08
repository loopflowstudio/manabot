"""Exercise Scene learner forks through training, admission and recovery."""

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from unittest.mock import Mock, patch

from etude.storage import DirectoryStorage, run_prefix
from etude.train.read import read
from etude.train.state import read_state
import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import BACKEND, load_policy
from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
from manabot.infra.identity import file_sha256
from manabot.model.catalog import discover_checkpoints
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneRows
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule, Kickstart
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from tests.fixtures.self_play import latest, same_arrays, train
from tests.fixtures.training_records import recording


def settings(
    scene: SceneConfig = SceneConfig(16, 2, depth=1, encoder="gru"),
    *,
    ema: float | None = 0.999,
) -> SelfPlay:
    return SelfPlay.model_validate(
        gray_ogre_self_play(horizon=4).model_dump(exclude={"model"})
        | {
            "scene": scene,
            "learning": DampedPolicyLearning(
                gradient="damped_policy", min_advantage=0, ema=ema
            ),
            "transitions": 4,
            "checkpoint_every": 1,
        }
    )


def decks(land: str) -> UniformDecks:
    return UniformDecks(
        decks=(
            managym.Deck({"Mountain": 20, "Gray Ogre": 20}),
            managym.Deck({land: 20, "Gray Ogre": 20}),
        )
    )


@pytest.fixture(scope="module")
def milestone(tmp_path_factory: pytest.TempPathFactory) -> Path:
    parent = loop.fresh_iteration(
        settings(), seed=42, out=tmp_path_factory.mktemp("scene-parent") / "out"
    )
    return parent.checkpoint.with_name("00000001-learner.safetensors")


@pytest.mark.parametrize(
    ("scene", "ema"),
    [
        pytest.param(SceneConfig(16, 2, 1, "gru"), 0.999, id="gru-ema"),
        pytest.param(
            SceneConfig(16, 2, 1, "transformer", card_frames=True),
            None,
            id="transformer-frames-no-ema",
        ),
    ],
)
def test_shipped_scene_fork_restarts_schedule_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scene: SceneConfig,
    ema: float | None,
) -> None:
    parent = settings(scene, ema=ema).model_copy(
        update={"match": None, "deck_source": decks("Forest")}
    )
    storage = DirectoryStorage(tmp_path / "storage")
    track_dir = tmp_path / "track"
    monkeypatch.delenv("ETUDE_OUT", raising=False)
    monkeypatch.setenv("ETUDE_EXPERIMENT", "test")
    monkeypatch.setenv("ETUDE_RUN", "parent")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(track_dir))
    record = partial(recording, experiment="test", clocks=CLOCKS, directory=track_dir)
    with record(run="parent", seed=19, storages=(storage,)) as run:
        self_play(parent, run, updates=2)
        parent_out = run.out
    saved = read_state(parent_out / "state")
    assert saved is not None and saved.record.at["updates"] == 2

    shipped = read(storage, "test", "parent")
    member = next(
        file
        for file in shipped.out
        if file.path == "policies/00000001-learner.safetensors"
    )
    source = member.input("start")
    staging = tmp_path / "staged"
    staging.mkdir()
    staged = staging / "start"
    staged.write_bytes(storage.get(run_prefix(shipped.address) + source.key))
    expected, parent_header = read_safetensors(staged)
    inherited = int(expected["adam/step"])
    assert inherited > 0
    assert json.loads(parent_header["has_ema"]) is (ema is not None)
    assert any(
        np.any(value)
        for name, value in expected.items()
        if name.startswith("adam/exp_avg/")
    )
    if ema is not None:
        assert any(
            not np.array_equal(value, expected["raw/" + name.removeprefix("ema/")])
            for name, value in expected.items()
            if name.startswith("ema/")
        )

    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(staging))
    monkeypatch.setenv("ETUDE_RUN", "arm")
    out = tmp_path / "arm-out"
    monkeypatch.setenv("ETUDE_OUT", str(out))
    learning = parent.learning.model_copy(
        update={
            "iteration_schedule": IterationSchedule(steps=4),
            "tau_scale": 0.02,
            "warmup_updates": 1,
        }
    )
    arm_decks = decks("Island")
    arm = parent.model_copy(
        update={"pretrained": staged, "deck_source": arm_decks, "learning": learning}
    )

    def attempt(*, resume: bool = False, updates: int = 1) -> Path:
        with record(run="arm", seed=91, resume=resume) as run:
            if not resume:
                assert run.input("start") == staged
            return self_play(arm, run, updates=updates)

    with (
        patch.object(loop, "step", side_effect=RuntimeError("interrupted before save")),
        pytest.raises(RuntimeError, match="interrupted before save"),
    ):
        attempt()
    assert read_state(out / "state") is None
    records = out / "runs/test/arm/_training"
    config = json.loads((records / "config.json").read_bytes())
    attempt_path = records / "attempts/0.json"
    first_attempt = json.loads(attempt_path.read_bytes())
    assert (
        config["learning_fork"]
        == first_attempt["learning_fork"]
        == {
            "parent_learning": parent.learning.model_dump(mode="json"),
            "changed": ["iteration_schedule", "tau_scale", "warmup_updates"],
        }
    )
    deck_reference = config["inputs"]["decks"]
    assert deck_reference["digest"] == arm_decks.digest
    assert (
        UniformDecks.model_validate_json((out / deck_reference["path"]).read_bytes())
        == arm_decks
    )
    reference = config["inputs"]["pretrained"]
    assert reference["update"] == 1 and reference["artifact"]["key"] == source.key
    assert file_sha256(out / reference["path"]) == source.sha256

    initial = out / "policies/00000000-learner.safetensors"
    actual, header = read_safetensors(initial)
    same_arrays(actual, expected)
    assert header["param_steps"] == parent_header["param_steps"]
    original, space = load_policy(parent_out / "policies/00000001-raw.safetensors")
    started, _ = load_policy(initial.with_name("00000000-raw.safetensors"))
    assert isinstance(original, ScenePolicy) and isinstance(started, ScenePolicy)
    rows = SceneRows.from_scene(
        _scene(
            priority_root(("Gray Ogre",), ("Mountain",)), card_frames=scene.card_frames
        ),
        space.settings.max_actions,
    )
    with BACKEND.runtime.scoped(1, "float32", "cpu"):
        torch.testing.assert_close(
            SceneInference(original).evaluate_rows(rows),
            SceneInference(started).evaluate_rows(rows),
            atol=0,
            rtol=0,
        )

    staged.unlink()
    initial.unlink()  # The retry must export the freshly restored state.
    first = attempt(resume=True)
    same_arrays(read_safetensors(initial)[0], expected)
    assert json.loads(attempt_path.read_bytes())["prior_attempts"][0] == first_attempt
    first_arrays, _ = read_safetensors(first.with_name("00000001-learner.safetensors"))
    assert int(first_arrays["adam/step"]) > inherited
    raw = {name: value for name, value in expected.items() if name.startswith("raw/")}
    same_arrays({name: first_arrays[name] for name in raw}, raw)

    second = attempt(resume=True, updates=2)
    second_arrays, _ = read_safetensors(
        second.with_name("00000002-learner.safetensors")
    )
    assert int(second_arrays["adam/step"]) > int(first_arrays["adam/step"])
    assert any(not np.array_equal(second_arrays[name], raw[name]) for name in raw)
    resumed = json.loads((records / "attempts/1.json").read_bytes())
    assert "learning_fork" not in resumed


def test_scene_fork_rebinds_all_word_rows(milestone: Path, tmp_path: Path) -> None:
    arrays, header = read_safetensors(milestone)
    policy = json.loads(header["policy"])
    catalog = json.loads(policy["writer_catalog"])
    words = catalog["words"]
    # An earlier catalog lacked one word and stored the remaining keys in another order.
    saved_rows = list(range(len(words) - 1, 0, -1))
    catalog["words"] = [words[i] for i in saved_rows]
    policy["writer_catalog"] = json.dumps(catalog)
    header["policy"] = json.dumps(policy)
    inputs = json.loads(header["inputs"])
    installed_input = inputs["policy_input"]["scene"]
    inputs["policy_input"]["scene"] = "0" * 64
    header["inputs"] = json.dumps(inputs)
    expected = dict(arrays)
    for prefix in ("raw", "ema", "adam/exp_avg", "adam/exp_avg_sq"):
        key = f"{prefix}/words.weight"
        rows = arrays[key].copy()
        # Distinguish rows in both Adam moments even when a word was never sampled.
        rows[:, 0] = (np.arange(len(rows), dtype=np.float32) + 1) / 4096
        arrays[key] = rows[saved_rows]
        rows[0] = 0
        expected[key] = rows
    source = tmp_path / "earlier-learner.safetensors"
    write_safetensors(source, arrays, header)

    arm = settings().model_copy(update={"pretrained": source})
    train(tmp_path, arm, updates=1)
    actual, rebound = read_safetensors(
        tmp_path / "out/policies/00000000-learner.safetensors"
    )
    same_arrays(actual, expected)
    assert rebound["param_steps"] == header["param_steps"]
    assert json.loads(rebound["inputs"])["policy_input"]["scene"] == installed_input


def test_scene_backfills_learner_and_starts_fresh_adam_from_published_weights(
    tmp_path: Path,
) -> None:
    base = settings()
    disabled = base.model_copy(update={"checkpoint_learner": False})
    published = train(tmp_path, disabled, updates=1)
    policies = published.parent
    assert not list(policies.glob("*-learner.safetensors"))
    saved, _ = read_safetensors(latest(tmp_path).path / "learner.safetensors")

    train(tmp_path, base, updates=2, resume=True)
    backfilled = policies / "00000001-learner.safetensors"
    assert sorted(path.name for path in policies.glob("*-learner.safetensors")) == [
        backfilled.name,
        "00000002-learner.safetensors",
    ]
    same_arrays(read_safetensors(backfilled)[0], saved)

    for weights in ("raw", "ema"):
        source = policies / f"00000001-{weights}.safetensors"
        expected, _ = read_safetensors(source)
        arm = tmp_path / weights
        train(arm, base.model_copy(update={"pretrained": source}), updates=1)
        initial, header = read_safetensors(
            arm / "out/policies/00000000-learner.safetensors"
        )
        same_arrays(
            initial,
            {"adam/step": np.array(0, dtype=np.int64)}
            | {
                f"{prefix}/{k}": v
                for prefix in ("raw", "ema")
                for k, v in expected.items()
            },
        )
        assert json.loads(header["param_steps"]) == {}


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        ("future-config", "future_scene_setting.*"),
        ("architecture", "Scene architecture receipt differs"),
        ("columns", "different node layout"),
        ("readings", "input readings differ"),
        ("buffer", "Scene learner milestones cannot contain lookup buffers"),
        ("raw", "incompatible shape or dtype"),
        ("adam-shape", "adam/exp_avg/.*incompatible shape or dtype"),
        ("adam-nonfinite", "adam/exp_avg/.*nonfinite moment"),
        ("adam-negative", "adam/exp_avg_sq/.*negative second moment"),
    ],
)
def test_scene_rejects_corrupt_state_before_constructing_adam(
    milestone: Path, tmp_path: Path, case: str, diagnostic: str
) -> None:
    arrays, header = read_safetensors(milestone)
    policy = json.loads(header["policy"])
    moment = "words.weight"
    if case == "future-config":
        hypers = json.loads(policy["hypers"])
        hypers["agent_hypers"]["future_scene_setting"] = True
        policy["hypers"] = json.dumps(hypers)
    elif case == "architecture":
        architecture = json.loads(policy["architecture"])
        architecture["node_attention"] = "different"
        policy["architecture"] = json.dumps(architecture)
    elif case == "columns":
        catalog = json.loads(policy["writer_catalog"])
        catalog["columns"][0][1].reverse()
        policy["writer_catalog"] = json.dumps(catalog)
    elif case == "readings":
        inputs = json.loads(header["inputs"])
        inputs["policy_input"]["readings"] = {"actions": ["scale:1"]}
        header["inputs"] = json.dumps(inputs)
    elif case == "buffer":
        arrays["buffer/unexpected"] = np.zeros(1, dtype=np.float32)
    elif case == "raw":
        for prefix in ("raw", "ema", "adam/exp_avg", "adam/exp_avg_sq"):
            name = f"{prefix}/{moment}"
            arrays[name] = arrays[name][:, :-1]
    elif case == "adam-shape":
        arrays[f"adam/exp_avg/{moment}"] = arrays[f"adam/exp_avg/{moment}"][:, :-1]
    elif case == "adam-nonfinite":
        arrays[f"adam/exp_avg/{moment}"] = np.full_like(
            arrays[f"adam/exp_avg/{moment}"], np.nan
        )
    elif case == "adam-negative":
        arrays[f"adam/exp_avg_sq/{moment}"] = np.full_like(
            arrays[f"adam/exp_avg_sq/{moment}"], -1
        )
    header["policy"] = json.dumps(policy)
    source = tmp_path / "invalid-learner.safetensors"
    write_safetensors(source, arrays, header)

    rejects(settings().model_copy(update={"pretrained": source}), tmp_path, diagnostic)


def rejects(arm: SelfPlay, tmp_path: Path, diagnostic: str) -> None:
    out = tmp_path / "rejected"
    with (
        patch.object(
            loop, "Learner", Mock(side_effect=AssertionError("constructed Adam"))
        ),
        pytest.raises(ValueError, match=diagnostic),
    ):
        loop.fresh_iteration(arm, seed=92, out=out)
    assert not (out / "policies").exists()


def test_scene_milestone_rejects_incompatible_run_settings(
    milestone: Path, tmp_path: Path
) -> None:
    base = settings()
    arm = base.model_copy(update={"pretrained": milestone})
    rejects(
        arm.model_copy(update={"scene": replace(base.scene, width=32)}),
        tmp_path / "model",
        r"pretrained learner.*Scene model settings differ.*\(width\)",
    )
    rejects(
        arm.model_copy(
            update={
                "observation": base.observation.model_copy(
                    update={"max_actions": base.observation.max_actions + 1}
                )
            }
        ),
        tmp_path / "observation",
        "pretrained learner.*observation config differs",
    )
    rejects(
        arm.model_copy(update={"match": None, "deck_source": decks("Island")}),
        tmp_path / "decks",
        "pretrained learner.*outside checkpoint's exact setup roster",
    )


def test_scene_and_v11_milestones_cannot_cross_families(
    milestone: Path, tmp_path: Path
) -> None:
    v11 = gray_ogre_self_play(horizon=4)
    parent = loop.fresh_iteration(v11, seed=42, out=tmp_path / "v11")
    source = parent.checkpoint.with_name("00000001-learner.safetensors")
    rejects(
        settings().model_copy(update={"pretrained": source}),
        tmp_path / "scene",
        "checkpoint uses v11; this run requires Scene",
    )
    rejects(
        v11.model_copy(update={"pretrained": milestone}),
        tmp_path / "v11-arm",
        "checkpoint uses Scene; this run requires v11",
    )


def test_scene_milestones_are_fork_inputs_only(milestone: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is a learner file"):
        load_policy(milestone)
    discovered, _ = discover_checkpoints([milestone.parent], backend=BACKEND)
    assert {summary.path.name for summary in discovered} == {
        "00000001-ema.safetensors",
        "00000001-raw.safetensors",
    }
    base = settings()
    teacher = base.model_copy(
        update={
            "teacher": milestone,
            "learning": base.learning.model_copy(
                update={"kickstart": Kickstart(policy_weight=0.1, fade_updates=1)}
            ),
        }
    )
    rejects(teacher, tmp_path / "teacher", "Scene.*teacher")
    train(tmp_path, base, updates=1)
    rolling = latest(tmp_path).path / "learner.safetensors"
    rejects(
        base.model_copy(update={"pretrained": rolling}),
        tmp_path / "rolling",
        "rolling save.*use out/policies",
    )
