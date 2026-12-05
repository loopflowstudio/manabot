"""Attribute and gate the remaining Scene regression on one Blackwell."""

from decimal import Decimal
from pathlib import Path
from runpy import run_path
from typing import Literal

from etude.jobs import TrainingJob
from etude.spec import Input, Variable
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup

ROOT = Path(__file__).resolve().parents[3]
CAPTURE = "frontier-frames-1-ABC.pt"
SETUP = machine_setup(" --extra dev --extra play --no-install-package managym") + (
    "uv run --no-sync maturin develop --profile dev --features python "
    "--manifest-path managym/Cargo.toml\n"
)


class Config(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


def train(config: Config) -> None:
    from etude.train.tracking import track

    probe = run_path(str(Path(__file__).with_name("scene_attribution.py")))
    with track(config=config) as run:
        probe["run_attribution"](config.device, run.input(CAPTURE), run.out)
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
            max_hours=0.14,
            max_usd=Decimal("0.50"),
            max_attempts=1,
            setup=SETUP,
            extras=("dev", "play"),
            inputs=(
                Input(
                    name=CAPTURE,
                    key=f"out/{CAPTURE}",
                    run="scene_blackwell/paired@609",
                    sha256="43b33ec3aab977542a9aa2de6ebbd594c2c175f95055d4c01dcb24396c67ad0c",
                    size_bytes=25365307,
                ),
            ),
            environment=(Variable(name="CARGO_BUILD_JOBS", value="8"),),
        )
    ]
