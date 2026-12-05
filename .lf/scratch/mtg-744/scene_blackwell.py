"""Matched-weight Scene ablations and paired phase timings for MTG-744."""

from decimal import Decimal
from pathlib import Path
from runpy import run_path
from typing import Literal

from etude.jobs import TrainingJob
from etude.spec import Variable
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup

ROOT = Path(__file__).resolve().parents[3]
SETUP = machine_setup(" --extra dev --extra play --no-install-package managym") + (
    "uv run --no-sync maturin develop --profile dev --features python "
    "--manifest-path managym/Cargo.toml\n"
)


class Config(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


def train(config: Config) -> None:
    from etude.train.tracking import track

    probe = run_path(str(Path(__file__).with_name("scene_probe.py")))
    with track(config=config) as run:
        probe["run_probe"](config.device, run.out)
        run.log({"probe/complete": 1}, updates=1)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        TrainingJob(
            name="paired",
            train=train,
            config=Config(),
            smoke=Config(device="cpu"),
            repo=str(ROOT),
            revision=revision,
            seeds=(609,),
            max_hours=0.31,
            max_usd=Decimal("1.00"),
            max_attempts=1,
            setup=SETUP,
            extras=("dev", "play"),
            environment=(Variable(name="CARGO_BUILD_JOBS", value="8"),),
        )
    ]
