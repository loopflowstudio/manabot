"""Run the swapped-seat Forge pilot and its native controls on rented hardware."""

from collections.abc import Callable
from decimal import Decimal
import os
from shutil import copyfile
import subprocess
import sys

from etude.jobs import TrainingJob
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import BaseModel

from manabot.data import ROOT, load_manifest
from manabot.eval.probe_decks import FDN_POOLS
from manabot.experiment.setup import machine_setup

SEED = 60401
CHECKPOINT = "champion-u1868.safetensors"
CHECKPOINT_SHA = "c827da827a485f2965bbdbeddf2f554bd9b64f154842acef62daee502eaf05ef"
CHECKPOINT_KEY = (
    "jobs/g4_champion_credit/champion-u4000@65501/out/policies/00000200-raw.safetensors"
)
CORPUS = "fdn-trophy-pools.json"
CORPUS_SHA = "e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2"


class Pilot(BaseModel):
    pairs: int = 50


def play(config: Pilot) -> None:
    _play(config, control=False)


def play_native_controls(config: Pilot) -> None:
    _play(config, control=True)


def play_checkpoint_control(config: Pilot) -> None:
    _play(config, control=True, seats=("checkpoint",))


def _play(
    config: Pilot,
    *,
    control: bool,
    seats: tuple[str, ...] = ("heuristic", "checkpoint"),
) -> None:
    with track(config=config) as run:
        corpus = ROOT / FDN_POOLS
        if not corpus.exists():
            corpus.parent.mkdir(parents=True, exist_ok=True)
            copyfile(run.input(CORPUS), corpus)
        checkpoint = run.input(CHECKPOINT)
        for seat in seats:
            mode = "control" if control else "forge"
            output = run.out / f"{seat}-{mode}.json"
            print(f"Playing {seat} {mode}: {config.pairs} pairs", flush=True)
            command = [
                sys.executable,
                "-m",
                "manabot.eval.forge.run",
                "--seat",
                seat,
                "--deck-suite",
                "fdn-trophies",
                "--pairs",
                str(config.pairs),
                "--seed",
                str(SEED),
                "--out",
                str(output),
            ]
            if control:
                command.append("--control")
            if seat == "checkpoint":
                command.extend(("--checkpoint", str(checkpoint)))
            subprocess.run(
                command,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.DEVNULL,
                check=True,
            )


def training_jobs() -> list[TrainingJob[Pilot]]:
    # Etude delivers both inputs before starting the first game. The CLI also
    # records the digests it actually used in each receipt.
    manifest = load_manifest()
    corpus = manifest.files[FDN_POOLS]
    if corpus.sha256 != CORPUS_SHA:
        raise ValueError("FDN pilot corpus differs from the frozen input")

    def job(
        name: str,
        entrypoint: Callable[[Pilot], None],
        *,
        hours: float,
        usd: str,
        attempts: int,
    ) -> TrainingJob[Pilot]:
        return TrainingJob(
            name=name,
            train=entrypoint,
            config=Pilot(),
            seeds=(SEED,),
            setup=machine_setup("") + "if ! command -v javac > /dev/null; then\n"
            "  apt-get update -qq\n"
            "  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jdk-headless\n"
            "fi\n"
            "uv run --no-sync python -m manabot.eval.forge.setup\n",
            inputs=(
                Input(
                    name=CHECKPOINT,
                    key=CHECKPOINT_KEY,
                    uri=f"r2://manabot/{CHECKPOINT_KEY}",
                    sha256=CHECKPOINT_SHA,
                    size_bytes=121280170,
                ),
                Input(
                    name=CORPUS,
                    key=f"sha256/{CORPUS_SHA}",
                    uri=manifest.stored(corpus).uri,
                    sha256=CORPUS_SHA,
                    size_bytes=corpus.bytes,
                ),
            ),
            environment=(
                Variable(name="MANABOT_EVAL_DEVICE", value="cuda"),
                Variable(name="OMP_NUM_THREADS", value="2"),
                Variable(name="MKL_NUM_THREADS", value="2"),
            ),
            max_hours=hours,
            max_usd=Decimal(usd),
            max_attempts=attempts,
        )

    return [
        job("pilot", play, hours=2.0, usd="3.00", attempts=2),
        # Recovery of the missing arms fits within the original launch's remaining
        # budget and the warm rental window. No successful Forge games are rerun.
        job("native-controls", play_native_controls, hours=1.0, usd="1.25", attempts=1),
        job(
            "checkpoint-control",
            play_checkpoint_control,
            hours=0.65,
            usd="0.75",
            attempts=1,
        ),
    ]
