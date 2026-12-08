"""Measure the champion's search lift against Forge and in native controls."""

from decimal import Decimal
import os
from shutil import copyfile
import subprocess
import sys
from typing import Literal

from etude.jobs import TrainingJob
from etude.report import Report, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import BaseModel, PositiveInt

from manabot.data import ROOT, load_manifest
from manabot.eval.probe_decks import FDN_POOLS, TLA_POOLS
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
CORPORA = {
    "fdn": (
        FDN_POOLS,
        "e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2",
    ),
    "tla": (
        TLA_POOLS,
        "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb",
    ),
}
SUITE_SETS = {
    "fdn-trophies": ("fdn",),
    "tla-trophies": ("tla",),
    "random-pools": ("fdn", "tla"),
}
BASELINES = ("heuristic", "raw-closed", "raw-open")


class ForgeScore(BaseModel):
    control: bool
    arms: tuple[Literal["heuristic", "raw-closed", "raw-open", "search"], ...]
    pairs: PositiveInt = 50
    deck_suite: Literal["fdn-trophies", "tla-trophies", "random-pools"] = "fdn-trophies"


def play(config: ForgeScore) -> None:
    with track(config=config) as run:
        for set_name in SUITE_SETS[config.deck_suite]:
            corpus = ROOT / CORPORA[set_name][0]
            if not corpus.exists():
                corpus.parent.mkdir(parents=True, exist_ok=True)
                copyfile(run.input(f"{set_name}-trophy-pools.json"), corpus)
        common = [
            sys.executable,
            "-m",
            "manabot.eval.forge.run",
            "--deck-suite",
            config.deck_suite,
            "--pairs",
            str(config.pairs),
            "--seed",
            str(SEED),
            "--game-seconds",
            "600",
        ]
        matchup = "control" if config.control else "forge"
        if config.control:
            common.append("--control")
        for arm in config.arms:
            seat = (
                ["--seat", "heuristic"]
                if arm == "heuristic"
                else [
                    "--seat",
                    "checkpoint",
                    "--checkpoint",
                    str(run.input(CHECKPOINT.name)),
                    "--precision",
                    "bf16",
                ]
            )
            seat += [
                "--decklists",
                "open" if arm in ("raw-open", "search") else "closed",
            ]
            if arm == "search":
                seat += ["--search", "flat_mirror"]
            name = f"{config.deck_suite.split('-')[0]}-{arm}-{matchup}"
            print(f"Playing {name}: {config.pairs} pairs", flush=True)
            subprocess.run(
                [*common, *seat, "--out", str(run.out / f"{name}.json")],
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.DEVNULL,
                check=True,
            )


def training_jobs() -> list[TrainingJob[ForgeScore]]:
    manifest = load_manifest()
    inputs = {}
    for set_name, (path, digest) in CORPORA.items():
        corpus = manifest.files[path]
        if corpus.sha256 != digest:
            raise ValueError(f"{set_name.upper()} corpus differs from the frozen input")
        inputs[set_name] = Input(
            name=f"{set_name}-trophy-pools.json",
            key=f"sha256/{digest}",
            uri=manifest.stored(corpus).uri,
            sha256=digest,
            size_bytes=corpus.bytes,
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
            train=play,
            config=ForgeScore(
                control=control, arms=arms, pairs=pairs, deck_suite=suite
            ),
            seeds=(SEED,),
            inputs=(
                CHECKPOINT,
                *(inputs[key] for key in SUITE_SETS[suite]),
            ),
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
        for name, suite, pairs, control, arms, hours, usd in (
            *(
                (
                    f"{set_name}-clean-{policy}-{opponent}",
                    f"{set_name}-trophies",
                    50,
                    opponent == "control",
                    arms,
                    hours,
                    usd,
                )
                for set_name in ("fdn", "tla")
                for policy, opponent, arms, hours, usd in (
                    ("raw", "forge", BASELINES, 2.0, "2.00"),
                    ("raw", "control", BASELINES, 2.0, "2.00"),
                    ("search", "forge", ("search",), 2.0, "2.00"),
                    ("search", "control", ("search",), 3.5, "3.00"),
                )
            ),
            (
                "random-clean-forge",
                "random-pools",
                30,
                False,
                (*BASELINES, "search"),
                2.5,
                "2.50",
            ),
            (
                "random-clean-control",
                "random-pools",
                30,
                True,
                ("raw-open", "search"),
                3.0,
                "2.75",
            ),
        )
    ]


def report() -> Report:
    return Report(
        title="Does search help the champion against Forge?",
        summary=(
            "End-of-turn search scored 65% on Foundations and 60% on Avatar "
            "trophy decks against Forge. The gains over raw-open u1868 were "
            "12 and 7 percentage points. On 30 random-pool decks, search scored "
            "63.3%, gaining 11.7 points over raw open. Avatar trophy search "
            "and random-pool search each include a reconstruction fix."
        ),
        tier="experiment",
        verdict="kept",
        tags=("search", "forge", "u1868"),
        revisit=("new checkpoint", "lower search cost", "Forge reconstruction coverage"),
        body=markdown_file(
            "reports/forge_champion_search_eval.md",
            section="Does search help the champion against Forge?",
            include_heading=False,
        ),
    )
