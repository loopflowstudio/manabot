"""Warm-continue compiled u500 Scene winners to u2000 via #937 learner milestones."""

from dataclasses import dataclass, replace
from decimal import Decimal

from etude.jobs import TrainingJob
from etude.spec import Input
from etude.train.tracking import track

from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import Preset
from manabot.scene.config import SceneConfig

SEED = 40903
UPDATES = 1500
CHECKPOINT_EVERY = 100
CHAMPION = Preset(
    "medium",
    updates=UPDATES,
    checkpoint_every=CHECKPOINT_EVERY,
    seeds=(SEED,),
    max_hours=None,
    max_usd=Decimal("3.00"),
    max_attempts=2,
)


@dataclass(frozen=True)
class ChampionArm:
    scene: SceneConfig
    parent_run: str
    sha256: str
    size_bytes: int
    start_step: int = 500
    updates: int = UPDATES
    checkpoint_every: int = CHECKPOINT_EVERY

    def start_input(self) -> Input:
        key = f"out/policies/{self.start_step:08d}-learner.safetensors"
        return Input(
            name="start",
            key=key,
            sha256=self.sha256,
            size_bytes=self.size_bytes,
            run=self.parent_run,
            uri=f"r2://manabot/jobs/{self.parent_run}/{key}",
        )


ARMS: dict[str, ChampionArm] = {
    "relu-w384l8-p4": ChampionArm(
        scene=SceneConfig(
            384,
            6,
            8,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="layernorm_relu",
        ),
        parent_run="tla_scene_compiled_relu/scene-w384l8-p4@40903",
        sha256="1336913fcf7c5e9e41de6672860559e98b46b0d600f35b2fc18467692f3522bb",
        size_bytes=465070296,
    ),
    "swiglu-w256l12-p4": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            12,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        parent_run="tla_scene_compiled_swiglu_v2/scene-w256l12-p4@40903",
        sha256="7a1dc56d3a9c2861a600a61e885d489a1a38db80b7fd8612bf4cd21e4ffde43d",
        size_bytes=288937376,
    ),
    "swiglu-w256l8-p6": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        parent_run="tla_scene_compiled_swiglu_v2/scene-w256l8-p6@40903",
        sha256="56626c9a56abb2192196cf31366f7bef9ba37442f75cc06fdce6f434df0a132f",
        size_bytes=232735664,
    ),
    "swiglu-w256l8-p2": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=2,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        parent_run="tla_scene_compiled_swiglu_v2/scene-w256l8-p2@40903",
        sha256="520c71409c633a3c8160bc9ec3b77b2abb63a7793cd397987ceb87c53e952e74",
        size_bytes=200114360,
    ),
    "swiglu-w384l8-p4": ChampionArm(
        scene=SceneConfig(
            384,
            6,
            8,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        parent_run="tla_scene_compiled_swiglu_v2/scene-w384l8-p4@40903",
        sha256="8d1c5b058fbfcb019ea6700fdebce3ccb35735d6c6ba1dd6153bc57f43176a1d",
        size_bytes=464522416,
    ),
    "relu-w256l8-p6": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=6,
            mlp_mult=4,
            backbone="layernorm_relu",
        ),
        parent_run="tla_scene_compiled_relu/scene-w256l8-p6@40903",
        sha256="535a933ccfc6430bbc1c6ac2702e1e95c920690e6eecb5fa0fc153d13c30b6ce",
        size_bytes=232626688,
    ),
    "relu-w256l8-p4": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="layernorm_relu",
        ),
        parent_run="tla_scene_compiled_relu_v2/scene-w256l8-p4@40903",
        sha256="7f08ff76d5dba2dd40d60e402cab77a968321f8debee44a43bc32ea977ecece5",
        size_bytes=216044248,
    ),
    "relu-w256l12-p4": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            12,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="layernorm_relu",
        ),
        parent_run="tla_scene_compiled_relu/scene-w256l12-p4@40903",
        sha256="da840a7ba8c5c092aa34155495d01d7677761f9b169e47ea13ebe0d2615e0960",
        size_bytes=287349904,
    ),
    "swiglu-w256l8-p4": ChampionArm(
        scene=SceneConfig(
            256,
            4,
            8,
            encoder="transformer",
            program_depth=4,
            mlp_mult=4,
            backbone="rmsnorm_swiglu",
        ),
        parent_run="tla_scene_compiled_swiglu_v2/scene-w256l8-p4@40903",
        sha256="e3c6407e2eb52f93ee3fa6e53b2a598c25351a876900fff9c52baf74472b05bd",
        size_bytes=216424984,
        start_step=425,
        updates=1575,
        checkpoint_every=75,
    ),
}


class Config(tla_trophy.Config):
    scene: SceneConfig
    warm_fork: bool = True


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
        preset = replace(
            CHAMPION,
            updates=arm.updates,
            checkpoint_every=arm.checkpoint_every,
        )
        overrides = {"scene": arm.scene, "combat_probe_every": 0}
        jobs.append(
            tla_trophy.training_job(
                name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(
                    preset, Config, warm_fork=True, **overrides
                ),
                smoke=tla_trophy.smoke_config(Config, warm_fork=False, **overrides),
                revision=revision,
                inputs=(arm.start_input(),),
            )
        )
    return jobs
