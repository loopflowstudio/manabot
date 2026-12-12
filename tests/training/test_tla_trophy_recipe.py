"""The standing TLA recipe trains stabilized w384l8 with one epoch."""

import ast
from decimal import Decimal
import json
from pathlib import Path
from unittest.mock import patch
import warnings

from etude import Resources
from etude.carriage import publication
from etude.run import run_directories
import pytest

from experiments import (
    tla_aligned_bf16,
    tla_compile,
    tla_learning_utilization,
    tla_trial_template,
    tla_trophies,
    tla_trophies_colab,
)
from manabot.env.decision_settings import DecisionSettings
from manabot.env.observation import ObservationSpace
from manabot.infra.config import validate_training_model
from manabot.policy.catalog import fresh_policy_tables
from manabot.pools import Pool, PoolSplit
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import (
    LARGE,
    LARGE_40902,
    MEDIUM,
    MEDIUM_COLAB_G4,
    SMALL,
    Preset,
)
from manabot.training.learning import IterationSchedule
from manabot.training.loops import self_play as loop
import managym


def fixture_pools(split: PoolSplit) -> tuple[Pool, ...]:
    return (
        Pool(
            id="plains",
            cards={"Avatar Enthusiasts": 2},
            human_build={"Plains": 39, "Avatar Enthusiasts": 1},
            split=split,
        ),
        Pool(
            id="islands",
            cards={"Watery Grasp": 1},
            human_build={"Island": 39, "Watery Grasp": 1},
            split=split,
        ),
    )


def test_standing_settings_use_scene_w384l12(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)

    assert tla_trophy.RECIPE_VERSION == "tla-v4"
    default = tla_trophy.Config()
    assert default == tla_trophy.preset_config(MEDIUM)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        medium = tla_trophy.settings(default)
        cpu_smoke = tla_trophy.settings(tla_trophy.smoke_config())
        smaller = tla_trophy.settings(default, scene=tla_trophy.W256L12_P6)
        candidate = tla_trial_template.settings(tla_trial_template.Config())
    assert medium.scene == tla_trophy.W384L12_P6
    assert (medium.model, medium.observation) == (None, None)
    assert medium.decisions == DecisionSettings(
        max_actions=64, action_overflow="first-legal"
    )
    assert medium.checkpoint_weights == "ema"
    assert medium.batch_closure == "exact-quota"
    assert medium.run_settings.combat_probe_every == 5
    assert (medium.learning.ema, medium.learning.ema_warmup) == (0.99, True)
    assert medium.precision == "bf16"
    assert cpu_smoke.precision == "float32"
    assert medium.learning.minibatch_rows == 256
    assert medium.learning.epochs == 1
    assert medium.learning.iteration_schedule == IterationSchedule(
        steps=4000, reference_steps=10_000
    )
    assert medium.learning.logit_z_loss == 1e-4
    assert smaller.scene == tla_trophy.W256L12_P6
    assert tla_trophy.training_resources(medium.scene).vram_gb == 16
    assert tla_trophy.training_resources(smaller.scene).vram_gb == 10
    assert candidate.scene == medium.scene
    assert candidate.learning == medium.learning.model_copy(update={"epochs": 2})


def test_scene_none_keeps_the_recorded_v11_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)

    with pytest.warns(DeprecationWarning, match="scene=None"):
        recorded = tla_trophy.settings(tla_trophy.Config(), scene=None)
    assert (recorded.scene, recorded.decisions) == (None, None)
    validate_training_model(recorded.model)
    assert recorded.model.hidden_dim == 384
    assert recorded.model.attention_layers == 8
    assert recorded.model.num_attention_heads == 6
    assert recorded.model.attention_feedforward_dim == 1536
    assert recorded.model.attention_qk_norm
    assert recorded.model.attention_qk_norm_scale == 1.3
    assert recorded.checkpoint_weights == "raw"
    assert recorded.batch_closure == "complete-games"
    assert recorded.run_settings == tla_trophy.Config().run_settings
    assert recorded.observation.max_facts == 2048
    assert recorded.observation.max_stack_objects == 32
    assert recorded.observation.max_permanents_per_player == 96
    assert recorded.model.world == managym.WORLD_SETUP
    assert recorded.model.catalog_records()
    assert (
        fresh_policy_tables(
            ObservationSpace(recorded.observation), recorded.model
        ).catalog
        is not None
    )


def test_recorded_experiments_state_their_architecture() -> None:
    """Only the trial template may follow the standing architecture."""
    implicit = set()
    for path in (tla_trophy.ROOT / "experiments").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "tla_trophy.settings"
                and "scene" not in {keyword.arg for keyword in node.keywords}
            ):
                implicit.add(path.name)
    assert implicit == {"tla_trial_template.py"}


def test_retained_control_experiments_keep_their_training_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophies, "playable", fixture_pools)

    screen_ep2 = next(
        job.config
        for job in tla_aligned_bf16.training_jobs()
        if job.name == "screen-ep2"
    )
    screen_settings = tla_aligned_bf16.settings(screen_ep2)
    assert screen_settings.model.hidden_dim == 160
    assert screen_settings.model.attention_layers == 8
    assert screen_settings.model.num_attention_heads == 5
    assert screen_settings.model.attention_feedforward_dim == 1280
    assert screen_settings.precision == "bf16"
    assert screen_settings.learning.minibatch_rows == 256
    assert screen_settings.learning.epochs == 2

    # Frozen tla-v1 experiment modules keep their original float32 w160l8 settings.
    v1_medium_config = next(
        job.config
        for job in tla_learning_utilization.training_jobs()
        if job.name == "control"
    )
    v1_medium = tla_learning_utilization.settings(v1_medium_config)
    assert v1_medium.model.num_attention_heads == 8
    assert v1_medium.precision == "float32"
    v1_large_config = next(
        job.config for job in tla_trophies_colab.training_jobs() if job.name == "w160l8"
    )
    v1_large = tla_trophies_colab.settings(v1_large_config)
    assert v1_large.model.num_attention_heads == 8
    assert v1_large.precision == "float32"


def test_aligned_bf16_bench_cpu_smoke_profiles_its_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manabot.backends.torch import learner

    monkeypatch.setattr(tla_trophies, "playable", fixture_pools)
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETUDE_EXPERIMENT", "tla_aligned_bf16")
    monkeypatch.setenv("ETUDE_RUN", "bf16-5x32@40901")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path / "track"))
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    config = next(
        job.smoke for job in tla_aligned_bf16.training_jobs() if job.name == "bf16-5x32"
    )
    assert isinstance(config, tla_aligned_bf16.Config)
    original = loop.Learner
    with patch.object(learner, "Learner", wraps=original) as constructor:
        tla_aligned_bf16.train(config)
    constructor.assert_called_once()
    assert constructor.call_args.kwargs["fused_adam"] is False
    assert constructor.call_args.kwargs["compile_forward"] is False
    assert loop.Learner is original
    receipt = json.loads((tmp_path / "out" / "sdpa_receipt.json").read_text())
    assert receipt["device"] == "cpu"
    assert receipt["precision"] == "float32"
    assert receipt["attention_ops"]
    assert (tmp_path / "out" / "policies" / "00000001-raw.safetensors").is_file()


def test_compile_benchmark_uses_the_same_workload_at_both_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tla_trophy, "playable", fixture_pools)
    large = tla_compile.settings("v3")
    small = tla_compile.settings("v2")
    assert small.model == large.model.model_copy(
        update={
            "hidden_dim": 160,
            "num_attention_heads": 5,
            "attention_feedforward_dim": 1280,
            "attention_qk_norm": False,
        }
    )
    assert small.learning == large.learning.model_copy(
        update={"epochs": 2, "logit_z_loss": 0.0}
    )
    assert small.model_dump(exclude={"model", "learning"}) == large.model_dump(
        exclude={"model", "learning"}
    )
    assert large.device == "cuda"
    assert large.precision == "bf16"
    assert large.streams == 256
    assert large.learning.minibatch_rows == 256
    assert large.learning.iteration_schedule == IterationSchedule(
        steps=2000, reference_steps=10_000
    )
    assert large.run_settings.record_games == 0.002


def test_compile_benchmark_keeps_timed_files_out_of_the_courier(tmp_path: Path) -> None:
    run = tmp_path / "experiment" / "solo@0"
    out = run / "out"
    out.mkdir(parents=True)
    (run / "run.json").touch()

    with pytest.raises(RuntimeError, match="measurement failed"):
        with tla_compile.staged_cells(out) as staging:
            nested_run = staging / "cell" / "track" / "measurement@40901"
            nested_run.mkdir(parents=True)
            (nested_run / "run.json").touch()
            assert publication(run, tail_seconds=0).keys == ("run.json",)
            assert list(run_directories(tmp_path)) == [run]
            raise RuntimeError("measurement failed")

    assert (
        "out/cell/track/measurement@40901/run.json"
        in publication(run, tail_seconds=0).keys
    )
    assert not staging.exists()


def test_kickstart_and_teacher_input_bind_standing_teacher() -> None:
    schedule = tla_trophy.kickstart(fade_updates=200)
    assert schedule.policy_weight == 0.2
    assert schedule.value_weight == 0.0
    assert schedule.schedule == "linear"
    assert schedule.fade_updates == 200

    binding = tla_trophy.teacher_input()
    teacher = LARGE_40902.player(2000).checkpoint.artifact
    assert binding.name == "teacher"
    assert binding.uri == teacher.uri
    assert binding.sha256 == teacher.sha256
    assert binding.size_bytes == teacher.size_bytes

    job = tla_trophy.training_job(
        "kickstart-example",
        preset=MEDIUM,
        train=tla_trophy.train,
        config=tla_trophy.preset_config(MEDIUM),
        smoke=tla_trophy.smoke_config(),
        inputs=(binding,),
    )
    assert [inp.name for inp in job.inputs] == ["pools.json", "teacher"]


@pytest.mark.parametrize("preset", [SMALL, MEDIUM, LARGE], ids=lambda p: p.name)
def test_training_job_uses_its_preset_grid_and_caps(preset: Preset) -> None:
    job = tla_trophy.training_job(
        "example",
        preset=preset,
        train=tla_trophy.train,
        config=tla_trophy.preset_config(preset),
        smoke=tla_trophy.smoke_config(),
    )
    assert job.config.updates == preset.updates
    assert job.config.checkpoint_every == preset.checkpoint_every
    assert job.seeds == preset.seeds
    assert job.max_hours == preset.max_hours
    assert job.max_usd == preset.max_usd
    assert job.max_attempts == preset.max_attempts


def test_standing_trial_horizons_and_caps() -> None:
    assert MEDIUM == Preset("medium", 800, 100, (40901, 40902), 44, Decimal("6.00"), 8)
    assert LARGE == Preset("large", 4000, 200, (40902,), 140, Decimal("18.00"), 16)
    (job,) = tla_trial_template.training_jobs()
    assert (job.config.updates, job.config.checkpoint_every) == (800, 100)


def test_colab_g4_trial_uses_full_lease_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (standing,) = tla_trial_template.training_jobs()
    monkeypatch.setattr(tla_trial_template, "PRESET", MEDIUM_COLAB_G4)
    (colab,) = tla_trial_template.training_jobs()

    assert colab.plain() == standing.plain().model_copy(update={"max_hours": 11.9})


@pytest.mark.parametrize("resources", [Resources(vram_gb=16, ram_gb=12, vcpus=4), None])
def test_training_job_resources_do_not_change_run_config(
    resources: Resources | None,
) -> None:
    (standing,) = tla_trial_template.training_jobs()
    default = tla_trophy.training_resources(tla_trophy.W384L12_P6)
    plain = standing.plain()
    assert plain.resources == default == Resources(vram_gb=16, ram_gb=9, vcpus=2)
    assert default.vcpus == tla_trophy.Config().threads
    assert {item.name: item.value for item in standing.environment} == {
        "OMP_NUM_THREADS": str(default.vcpus),
        "MKL_NUM_THREADS": str(default.vcpus),
    }

    override = tla_trophy.training_job(
        standing.name,
        preset=MEDIUM,
        train=standing.train,
        config=standing.config,
        smoke=tla_trophy.smoke_config(tla_trial_template.Config),
        resources=resources,
    )
    assert override.plain() == plain.model_copy(update={"resources": resources})


@pytest.mark.parametrize("override", [{"updates": 400}, {"checkpoint_every": 50}])
def test_job_rejects_configs_off_the_preset(override: dict[str, int]) -> None:
    with pytest.raises(
        ValueError, match="medium requires updates=800, checkpoint_every=100"
    ):
        tla_trophy.training_job(
            "example",
            preset=MEDIUM,
            train=tla_trophy.train,
            config=tla_trophy.preset_config(MEDIUM, **override),
            smoke=tla_trophy.smoke_config(),
        )
