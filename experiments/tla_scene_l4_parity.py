"""Attribute the eager Scene critic difference on the fixed 16-row fixture."""

from decimal import Decimal
from pathlib import Path
import subprocess

from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup


class ParityConfig(BaseModel):
    cuda: bool = True


def train(config: ParityConfig) -> None:
    import torch

    hardware = "CPU float32"
    device = "cpu"
    if config.cuda:
        gpu = torch.cuda.get_device_properties(0)
        if gpu.name != "NVIDIA L4":
            raise ValueError(f"parity requires an NVIDIA L4, found {gpu.name}")
        hardware = f"{gpu.name}, GPU UUID {gpu.uuid}, CUDA {torch.version.cuda}"
        device = "cuda"
    with track(clocks=["checks"], config=config) as run:
        result = subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "pytest",
                "-qs",
                "tests/training/test_scene_self_play.py",
                "-k",
                f"{device} and (critic_attribution or train_mode_collection_and_learner_agree)",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        receipt = (
            f"{hardware}, Torch {torch.__version__}\n{result.stdout}{result.stderr}"
        )
        print(receipt, flush=True)
        (run.out / "bf16-parity.txt").write_text(receipt)
        result.check_returncode()
        run.log({"widths_passed": 2}, checks=1)


def training_jobs(revision: str = "HEAD") -> list[TrainingJob[ParityConfig]]:
    return [
        TrainingJob(
            name="bf16-ieee-printings",
            train=train,
            config=ParityConfig(),
            smoke=ParityConfig(cuda=False),
            seeds=(60909,),
            repo=str(Path(__file__).resolve().parents[1]),
            revision=revision,
            setup=machine_setup(" --extra dev --extra artifacts"),
            max_hours=0.25,
            max_usd=Decimal("1.50"),
            max_attempts=1,
        )
    ]
