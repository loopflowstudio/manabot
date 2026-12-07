"""Measure the champion's search lift against Forge and in native controls."""

from decimal import Decimal
import os
from shutil import copyfile
import subprocess
import sys
from typing import Literal

from etude.jobs import TrainingJob
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import BaseModel, PositiveInt

from manabot.data import ROOT, load_manifest
from manabot.eval.probe_decks import FDN_POOLS
from manabot.experiment.setup import machine_setup

SEED = 60401
CHECKPOINT_KEY = (
    "jobs/g4_champion_credit/champion-u4000@65501/out/policies/00000200-raw.safetensors"
)
CHECKPOINT = Input(
    name="champion-u1868.safetensors",
    key=CHECKPOINT_KEY,
    uri=f"r2://manabot/{CHECKPOINT_KEY}",
    sha256="c827da827a485f2965bbdbeddf2f554bd9b64f154842acef62daee502eaf05ef",
    size_bytes=121280170,
)
FDN_SHA = "e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2"
FDN_INPUT = "fdn-trophy-pools.json"


class FdnScore(BaseModel):
    control: bool
    arms: tuple[Literal["raw-open", "search"], ...]
    pairs: PositiveInt = 50


def play_fdn(config: FdnScore) -> None:
    with track(config=config) as run:
        corpus = ROOT / FDN_POOLS
        if not corpus.exists():
            corpus.parent.mkdir(parents=True, exist_ok=True)
            copyfile(run.input(FDN_INPUT), corpus)
        common = [
            sys.executable,
            "-m",
            "manabot.eval.forge.run",
            "--seat",
            "checkpoint",
            "--checkpoint",
            str(run.input(CHECKPOINT.name)),
            "--deck-suite",
            "fdn-trophies",
            "--pairs",
            str(config.pairs),
            "--seed",
            str(SEED),
            "--decklists",
            "open",
            "--precision",
            "bf16",
            "--game-seconds",
            "600",
        ]
        matchup = "control" if config.control else "forge"
        if config.control:
            common.append("--control")
        for arm in config.arms:
            search = (
                ["--search", "none"]
                if arm == "raw-open"
                else [
                    "--search",
                    "flat_mirror",
                    "--search-budget",
                    "96",
                    "--search-depth",
                    "12",
                    "--search-beta",
                    "0.02",
                    "--search-threads",
                    "1",
                ]
            )
            name = f"fdn-{arm}-{matchup}"
            print(f"Playing {name}: {config.pairs} pairs", flush=True)
            subprocess.run(
                [*common, *search, "--out", str(run.out / f"{name}.json")],
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.DEVNULL,
                check=True,
            )


def training_jobs() -> list[TrainingJob[FdnScore]]:
    manifest = load_manifest()
    corpus = manifest.files[FDN_POOLS]
    if corpus.sha256 != FDN_SHA:
        raise ValueError("FDN corpus differs from the frozen pilot input")
    inputs = (
        CHECKPOINT,
        Input(
            name=FDN_INPUT,
            key=f"sha256/{FDN_SHA}",
            uri=manifest.stored(corpus).uri,
            sha256=FDN_SHA,
            size_bytes=corpus.bytes,
        ),
    )
    # The two jobs share the package manager and Forge cache on one L4.
    setup = machine_setup("") + (
        "{\n"
        "flock 9\n"
        "if ! command -v javac > /dev/null; then\n"
        "  apt-get update -qq\n"
        "  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jdk-headless\n"
        "fi\n"
        "uv run --no-sync python -m manabot.eval.forge.setup\n"
        '} 9>"$HOME/.manabot-forge-setup.lock"\n'
    )
    return [
        TrainingJob(
            name=name,
            train=play_fdn,
            config=config,
            seeds=(SEED,),
            inputs=inputs,
            setup=setup,
            environment=(
                Variable(name="MANABOT_EVAL_DEVICE", value="cuda"),
                Variable(name="OMP_NUM_THREADS", value="2"),
                Variable(name="MKL_NUM_THREADS", value="2"),
            ),
            max_hours=hours,
            max_usd=Decimal(usd),
            max_attempts=1,
        )
        for name, config, hours, usd in (
            (
                "fdn-search-forge",
                FdnScore(control=False, arms=("raw-open", "search")),
                2.0,
                "2.00",
            ),
            (
                "fdn-search-control",
                FdnScore(control=True, arms=("raw-open", "search")),
                3.5,
                "3.00",
            ),
            (
                "fdn-search-forge-recovery",
                FdnScore(control=False, arms=("search",)),
                2.0,
                "2.00",
            ),
        )
    ]
