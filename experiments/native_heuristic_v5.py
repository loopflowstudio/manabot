"""Run the native heuristic's paired training screen on one Etude rental."""

from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from etude.jobs import TrainingJob
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import BaseModel, PositiveInt

from manabot.data import load_manifest
from manabot.experiment.setup import RUST_TOOLCHAIN, machine_setup
from manabot.infra.artifacts import split_bucket_uri

ROOT = Path(__file__).resolve().parents[1]
CORPORA = (
    "experiments/data/mtg409/pools-v2/corpus.json",
    "experiments/data/mtg540/pools-v1/corpus.json",
)
LEVERS = (
    "reply_losses",
    "attack_ties",
    "wide_search",
    "combat_triggers",
    "trick_timing",
    "removal_timing",
    "own_end_step",
    "sweeper_patience",
    "flash_ambush",
    "open_mana",
    "doomed_sacrifice",
)


class Screen(BaseModel):
    deals: PositiveInt = 471  # Per set, sized from the reply-losses training pilot.


def corpus_inputs() -> tuple[Input, ...]:
    manifest = load_manifest()
    inputs = []
    for path in CORPORA:
        entry = manifest.files[path]
        stored = manifest.stored(entry)
        _, _, key = split_bucket_uri(stored.uri)
        inputs.append(
            Input(
                name=path,
                uri=stored.uri,
                key=key,
                sha256=entry.sha256,
                size_bytes=entry.bytes,
            )
        )
    return tuple(inputs)


def bench_arm(binary: Path, out: Path, deals: int, lever: str, timeout: int) -> None:
    """Keep the exact engine JSONL and a separate per-process resource receipt."""
    start = perf_counter()
    with TemporaryDirectory(prefix="heuristic-timing-") as scratch:
        timing = Path(scratch) / "rss"
        stdout = subprocess.check_output(
            [
                "/usr/bin/time",
                "-f",
                "%M",
                "-o",
                str(timing),
                "timeout",
                "--kill-after=5",
                str(timeout),
                str(binary),
                "--split",
                "train",
                "--deals",
                str(deals),
                "--sets",
                "tla,fdn",
                "--levers",
                lever,
            ],
            cwd=ROOT,
            text=True,
        )
        peak_rss = int(timing.read_text().strip())
    out.write_text(stdout)
    receipt = {
        "variant": out.stem,
        "wall_seconds": perf_counter() - start,
        "peak_rss_kib": peak_rss,
    }
    with out.with_name("resources.jsonl").open("a") as resources:
        print(json.dumps(receipt), file=resources)
    print(json.dumps(receipt), flush=True)


def train(config: Screen) -> None:
    if platform.system() != "Linux" or not os.environ.get("ETUDE_INPUTS_DIR"):
        raise RuntimeError(
            "the release screen runs on a Linux Etude rental with staged corpora"
        )
    inputs = Path(os.environ["ETUDE_INPUTS_DIR"])
    for path in CORPORA:
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs / path, target)

    with track(clocks=["arms"], config=config) as run:
        env = os.environ | {"RUSTUP_TOOLCHAIN": RUST_TOOLCHAIN, "CARGO_BUILD_JOBS": "2"}
        cargo = str(Path.home() / ".cargo/bin/cargo")
        binary = ROOT / "managym/target/release/examples/bench_heuristic"
        (run.out / "provenance.json").write_text(
            json.dumps(
                {
                    "revision": os.environ["ETUDE_COMMIT"],
                    "rustc": subprocess.check_output(
                        [str(Path(cargo).with_name("rustc")), "--version"],
                        env=env,
                        text=True,
                    ).strip(),
                    "system": platform.platform(),
                    "cpu": next(
                        line.split(":", 1)[1].strip()
                        for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")
                    ),
                    "gpu": subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                        text=True,
                        timeout=10,
                    ).strip(),
                    "run": os.environ["ETUDE_RUN_ADDRESS"],
                },
                indent=2,
            )
            + "\n"
        )
        subprocess.run(
            [
                "timeout",
                "--kill-after=5",
                "1800",
                cargo,
                "build",
                "--locked",
                "--release",
                "--manifest-path",
                "managym/Cargo.toml",
                "--example",
                "bench_heuristic",
                "--target-dir",
                str(binary.parents[2]),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        bench_arm(
            binary, run.out / "wide-search-pilot.jsonl", 16, "wide_search", timeout=60
        )
        for arm, lever in enumerate(LEVERS, start=1):
            bench_arm(
                binary, run.out / f"{lever}.jsonl", config.deals, lever, timeout=300
            )
            run.log({"deals_per_set": config.deals}, arms=arm)


def training_jobs(revision: str = "HEAD") -> list[TrainingJob[Screen]]:
    return [
        TrainingJob(
            name="train-ablation",
            train=train,
            config=Screen(),
            seeds=(5532,),
            repo=str(ROOT),
            revision=revision,
            setup=machine_setup(" --no-install-workspace"),
            environment=(Variable(name="UV_NO_SYNC", value="1"),),
            inputs=corpus_inputs(),
            max_hours=2.0,
            max_usd=Decimal("4.00"),
            max_attempts=1,
        )
    ]
