"""Compare cold eager and Inductor self-play processes on one dedicated L4.

The outer Etude job holds the host. Every cell runs ordinary self-play in a
fresh process and Etude home, with a private compiler cache.
"""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from typing import Literal
from unittest.mock import patch

from etude.jobs import TrainingJob
from etude.spec import Variable
from etude.train.read import read
from etude.train.state import read_state
from etude.train.tracking import track
import psutil
from pydantic import BaseModel
import torch

from manabot.backends.torch.policy import ActorCritic
from manabot.experiment.setup import machine_setup
from manabot.policy.checkpoint import read_safetensors
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, corpus_path
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.state.continuation import LEARNER_FILE
import managym._managym as engine

Arm = Literal["eager", "compiled"]
Size = Literal["v3", "v2"]
ORDER: tuple[Arm, ...] = ("eager", "compiled", "compiled", "eager")
SEEDS = (40901, 40902)
CORPUS_SHA256 = "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb"


class Config(BaseModel):
    smoke: bool = False


class Cell(BaseModel):
    size: Size
    arm: Arm
    smoke: bool

    @property
    def updates(self) -> int:
        return 1 if self.smoke else 8


def settings(size: Size, *, smoke: bool = False) -> SelfPlay:
    config = (
        tla_trophy.smoke_config() if smoke else tla_trophy.Config(checkpoint_every=8)
    )
    base = tla_trophy.settings(config)
    if size == "v2":
        base = base.model_copy(
            update={
                "model": base.model.model_copy(
                    update={
                        "hidden_dim": 160,
                        "num_attention_heads": 5,
                        "attention_feedforward_dim": 1280,
                        "attention_qk_norm": False,
                    }
                ),
                "learning": base.learning.model_copy(
                    update={"epochs": 2, "logit_z_loss": 0.0}
                ),
            }
        )
    if smoke:
        return SelfPlay.model_validate(
            {**base.model_dump(), "batch_closure": "exact-quota"}
        )
    return base.model_copy(
        update={
            "run_settings": base.run_settings.model_copy(update={"record_games": 0.002})
        }
    )


def train_cell(config: Cell) -> None:
    workload = settings(config.size, smoke=config.smoke)
    if config.arm == "compiled":
        assert workload.device == "cuda" and workload.precision == "bf16"
        compiled = torch.compile(
            ActorCritic._forward_distribution_body, backend="inductor", dynamic=True
        )
        scope = patch.object(ActorCritic, "_forward_distribution_body", compiled)
    else:
        scope = nullcontext()
    with scope, track(clocks=CLOCKS, config=config) as run:
        (run.out / "benchmark_settings.json").write_text(workload.model_dump_json())
        self_play(workload, run, updates=config.updates)


def cell_declaration(directory: Path, cell: Cell, seed: int) -> Path:
    # The pinned corpus expands to over 6 MiB of settings. Bind it as a verified
    # input and keep the Etude run's config within its 1 MiB limit.
    corpus = corpus_input().model_copy(update={"uri": corpus_path().as_uri()})
    path = directory / "measurement.py"
    path.write_text(
        "from etude.jobs import TrainingJob\n"
        "from etude.spec import Input\n"
        "from experiments.tla_compile import Cell, train_cell\n\n"
        "def training_jobs() -> list[TrainingJob[Cell]]:\n"
        "    return [TrainingJob(name='measurement', train=train_cell, "
        f"config=Cell.model_validate_json({cell.model_dump_json()!r}), "
        f"inputs=(Input.model_validate_json({corpus.model_dump_json()!r}),), "
        f"seeds=({seed},))]\n"
    )
    return path


def command_output(*command: str) -> str:
    return subprocess.check_output(command, text=True, timeout=15).strip()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def retain_measurement(out: Path, seed: int, updates: int) -> None:
    recorded = read(out / "track", "measurement", f"measurement@{seed}")
    rows: list[dict[str, float]] = [
        {"updates": float(i)} for i in range(1, updates + 1)
    ]
    for metric in recorded.metrics():
        points = recorded.points(metric, "updates")
        for update, value in zip(points.x, points.y, strict=True):
            if update > 0:
                rows[int(update) - 1][metric] = float(value)
    if any("coordinates/training_seconds" not in row for row in rows):
        raise RuntimeError("benchmark completed without all timed updates")
    (out / "rows.json").write_text(json.dumps(rows, indent=2))
    saved = read_state(
        out / "track" / "measurement" / f"measurement@{seed}" / "out" / "state"
    )
    if saved is None:
        raise RuntimeError("benchmark finished without its portable save")
    arrays, header = read_safetensors(saved.path / LEARNER_FILE)
    tensors = {
        name: sha256(array.tobytes()).hexdigest()
        for name, array in sorted(arrays.items())
    }
    (out / "tensors.json").write_text(
        json.dumps(
            {
                "tensors": tensors,
                "adam_parameter_steps": json.loads(header["param_steps"]),
            }
        )
    )


def cgroup() -> Path:
    root = Path("/sys/fs/cgroup")
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if row.startswith("0::"):
            candidate = root / row[3:].lstrip("/")
            if (candidate / "memory.current").is_file():
                return candidate
    return root


def cgroup_readings(directory: Path, *names: str) -> dict[str, str]:
    return {
        name: path.read_text().strip()
        for name in names
        if (path := directory / name).is_file()
    }


def host_readings() -> dict[str, object]:
    return {
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "etude": version("etude-sdk"),
        "revision": os.getenv("ETUDE_COMMIT"),
        "engine_sha256": digest(Path(engine.__file__)),
        "lock_sha256": digest(ROOT / "uv.lock"),
        "corpus_sha256": corpus_input().sha256,
        "cpu": command_output("lscpu"),
        "cpus": sorted(os.sched_getaffinity(0)),
        "limits": cgroup_readings(cgroup(), "memory.max", "cpu.max"),
        "gpu": command_output("nvidia-smi", "-q"),
    }


def sample_memory(pid: int, path: Path, stopped: Event) -> None:
    parent = psutil.Process(pid)
    directory = cgroup()
    with path.open("w", buffering=1) as stream:
        while not stopped.is_set():
            processes = []
            try:
                children = [parent, *parent.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for process in children:
                try:
                    processes.append(
                        (
                            process.pid,
                            process.ppid(),
                            process.name(),
                            process.memory_info().rss,
                        )
                    )
                except psutil.NoSuchProcess:
                    continue
            stream.write(
                json.dumps(
                    {
                        "unix_ns": time.time_ns(),
                        "available_ram_bytes": psutil.virtual_memory().available,
                        "limits": cgroup_readings(
                            directory, "memory.current", "memory.peak"
                        ),
                        "processes": processes,
                        "gpu": command_output(
                            "nvidia-smi",
                            "--query-gpu=uuid,memory.free,memory.used",
                            "--format=csv,noheader,nounits",
                        ),
                    }
                )
                + "\n"
            )
            stopped.wait(2)


def execute_cell(out: Path, cell: Cell, seed: int) -> None:
    out.mkdir(parents=True)
    declaration = cell_declaration(out, cell, seed)
    env = {
        **{
            name: value
            for name, value in os.environ.items()
            if not name.startswith("ETUDE_")
            or name in {"ETUDE_COMMIT", "ETUDE_SOURCE_DIR"}
        },
        "PYTHONPATH": str(ROOT),
        "ETUDE_HOME": str(out),
        "TORCHINDUCTOR_CACHE_DIR": str(out / "inductor"),
        "TRITON_CACHE_DIR": str(out / "triton"),
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
        "TORCH_LOGS": "recompiles",
    }
    print(f"start {out.name} {cell.size} {seed} {cell.arm}", flush=True)
    started = time.time_ns()
    with (out / "run.log").open("w") as log:
        with subprocess.Popen(
            [sys.executable, "-m", "etude", "train", str(declaration)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            stopped = Event()
            sampler = Thread(
                target=sample_memory, args=(process.pid, out / "memory.jsonl", stopped)
            )
            if not cell.smoke:
                sampler.start()
            try:
                code = process.wait()
            finally:
                stopped.set()
                if not cell.smoke:
                    sampler.join()
    (out / "elapsed.json").write_text(
        json.dumps({"started_ns": started, "finished_ns": time.time_ns(), "exit": code})
    )
    for cache in ("inductor", "triton"):
        shutil.rmtree(out / cache, ignore_errors=True)
    if code:
        tail = (out / "run.log").read_text().splitlines()[-35:]
        raise RuntimeError(f"{out.name} exited {code}\n" + "\n".join(tail))
    retain_measurement(out, seed, cell.updates)
    print(f"finished {out.name}", flush=True)


@contextmanager
def staged_cells(out: Path) -> Iterator[Path]:
    """Publish receipts after the timed work so Etude's courier cannot compete."""
    # The courier walks the whole run directory. Stay outside it on the same
    # filesystem and use a hidden directory so run discovery skips nested homes.
    with TemporaryDirectory(prefix=".tla-compile-", dir=out.parent.parent) as folder:
        staging = Path(folder)
        try:
            yield staging
        finally:
            for cell in staging.iterdir():
                cell.rename(out / cell.name)


def train(config: Config) -> None:
    with track(config=config) as run:
        if corpus_input().sha256 != CORPUS_SHA256:
            raise ValueError("the prescribed TLA pool digest changed")
        if config.smoke:
            with staged_cells(run.out) as staging:
                execute_cell(
                    staging / "smoke",
                    Cell(size="v3", arm="eager", smoke=True),
                    SEEDS[0],
                )
            return
        if (
            command_output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
            != "NVIDIA L4"
        ):
            raise RuntimeError("this comparison needs one NVIDIA L4")
        (run.out / "host.json").write_text(json.dumps(host_readings(), indent=2))
        completed = 0
        with staged_cells(run.out) as staging:
            for size in ("v3", "v2"):
                for ordinal, arm in enumerate(ORDER, 1):
                    for seed in SEEDS:
                        cell = staging / f"{size}-solo-{ordinal}-{arm}-{seed}"
                        execute_cell(cell, Cell(size=size, arm=arm, smoke=False), seed)
                        completed += 1
                        run.log(cells=completed)


def training_jobs() -> list[TrainingJob[Config]]:
    return [
        TrainingJob(
            name="solo-timing",
            train=train,
            config=Config(),
            smoke=Config(smoke=True),
            seeds=(0,),
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            inputs=(corpus_input(),),
            environment=(
                Variable(name="OMP_NUM_THREADS", value="2"),
                Variable(name="MKL_NUM_THREADS", value="2"),
            ),
            max_hours=8,
            max_usd=Decimal("9"),
            max_attempts=1,
        )
    ]
