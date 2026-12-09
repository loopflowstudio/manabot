"""Next-wave compiled Scene champions on 24h Colab G4 (6-job safe RAM packing)."""

from dataclasses import dataclass
from decimal import Decimal

from etude.jobs import TrainingJob
from etude.spec import Input
from etude.train.tracking import track

from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import Preset
from manabot.scene.config import SceneConfig

SEED = 40903


@dataclass(frozen=True)
class WaveArm:
    scene: SceneConfig
    updates: int
    checkpoint_every: int = 100
    parent_run: str | None = None
    start_step: int | None = None
    sha256: str | None = None
    size_bytes: int | None = None

    def start_input(self) -> tuple[Input, ...]:
        if self.parent_run is None or self.start_step is None:
            return ()
        assert self.sha256 is not None and self.size_bytes is not None
        key = f"out/policies/{self.start_step:08d}-learner.safetensors"
        return (
            Input(
                name="start",
                key=key,
                sha256=self.sha256,
                size_bytes=self.size_bytes,
                run=self.parent_run,
                uri=f"r2://manabot/jobs/{self.parent_run}/{key}",
            ),
        )


ARMS: dict[str, WaveArm] = {
    "swiglu-w256l8-p6-u2400": WaveArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        updates=1000,
        parent_run="tla_scene_champion_u2000/swiglu-w256l8-p6@40903",
        start_step=900,
        sha256="5b71dde87c5affb36b529364b471a4236872470c709f32b8c287a3599927e1f1",
        size_bytes=232423776,
    ),
    "swiglu-w256l12-p4-u2400": WaveArm(
        scene=SceneConfig(
            256,
            4,
            12,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        updates=1000,
        parent_run="tla_scene_champion_u2000/swiglu-w256l12-p4@40903",
        start_step=900,
        sha256="436751509cb2cd7433735a82cd09c98d4801263f12d592b861825e3500b4f058",
        size_bytes=288625496,
    ),
    "swiglu-w384l8-p4-u2000": WaveArm(
        scene=SceneConfig(
            384,
            6,
            8,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        updates=1300,
        parent_run="tla_scene_champion_u2000_b/swiglu-w384l8-p4@40903",
        start_step=200,
        sha256="2e6345792b6dac2b3b213b06de0be92aca646ba1815bae117e28ff5458b97559",
        size_bytes=464054888,
    ),
    "swiglu-w384l8-p6": WaveArm(
        scene=SceneConfig(
            384,
            6,
            8,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        updates=1500,
    ),
    "swiglu-w256l8-p6-u1600-to-2400": WaveArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        updates=800,
        parent_run="tla_scene_next_wave/swiglu-w256l8-p6-u2400@40903",
        start_step=200,
        sha256="9741f36edf711dced58a2e97fb02b3ad4ae9f1381463c54c534d33036dc7af39",
        size_bytes=232423384,
    ),
}


class Config(tla_trophy.Config):
    scene: SceneConfig
    warm_fork: bool = False


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution
    from manabot.training.loops.self_play import CLOCKS, self_play

    resolved = tla_trophy.settings(config, scene=config.scene)
    admit_execution(resolved.device)
    with track(clocks=CLOCKS, config=config) as run:
        if config.warm_fork:
            resolved = resolved.model_copy(update={"pretrained": run.input("start")})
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
        warm = arm.parent_run is not None
        overrides = {"scene": arm.scene, "combat_probe_every": 0}
        jobs.append(
            tla_trophy.training_job(
                name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(
                    preset, Config, warm_fork=warm, **overrides
                ),
                smoke=tla_trophy.smoke_config(Config, warm_fork=False, **overrides),
                revision=revision,
                inputs=arm.start_input(),
            )
        )
    return jobs
