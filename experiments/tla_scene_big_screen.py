"""Final 4-arm Big Scene architecture screen on Colab G4 (synced with #980 EMA=0.99+warmup)."""

from dataclasses import dataclass
from decimal import Decimal

from etude import Resources
from etude.jobs import TrainingJob
from etude.train.tracking import track

from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import Preset
from manabot.scene.config import SceneConfig

SEED = 40903


@dataclass(frozen=True)
class BigArm:
    scene: SceneConfig
    resources: Resources
    updates: int = 1500
    checkpoint_every: int = 100


ARMS: dict[str, BigArm] = {
    "swiglu-w256l8-p8": BigArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=8,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        resources=Resources(vram_gb=12, ram_gb=14, vcpus=2),
    ),
    "swiglu-w256l12-p6": BigArm(
        scene=SceneConfig(
            256,
            4,
            12,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        resources=Resources(vram_gb=16, ram_gb=14, vcpus=2),
    ),
    "swiglu-w384l8-p8": BigArm(
        scene=SceneConfig(
            384,
            6,
            8,
            encoder="transformer",
            program_depth=8,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        resources=Resources(vram_gb=16, ram_gb=14, vcpus=2),
    ),
    "swiglu-w384l12-p6": BigArm(
        scene=SceneConfig(
            384,
            6,
            12,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        resources=Resources(vram_gb=22, ram_gb=14, vcpus=2),
    ),
}


class Config(tla_trophy.Config):
    scene: SceneConfig


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution
    from manabot.training.loops.self_play import CLOCKS, self_play

    resolved = tla_trophy.settings(config, scene=config.scene)
    admit_execution(resolved.device)
    with track(clocks=CLOCKS, config=config) as run:
        self_play(resolved, run, updates=config.updates)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    jobs: list[TrainingJob[Config]] = []
    for name, arm in ARMS.items():
        validate_training_head_width(arm.scene.width, arm.scene.heads)
        preset = Preset(
            "medium",
            updates=arm.updates,
            checkpoint_every=arm.checkpoint_every,
            seeds=(SEED,),
            max_hours=None,
            max_usd=Decimal("3.00"),
            max_attempts=3,
        )
        overrides = {"scene": arm.scene, "combat_probe_every": 0}
        jobs.append(
            tla_trophy.training_job(
                name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(preset, Config, **overrides),
                smoke=tla_trophy.smoke_config(Config, **overrides),
                revision=revision,
                resources=arm.resources,
            )
        )
    return jobs
