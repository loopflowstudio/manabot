"""Compare cold eager and Inductor self-play processes on one dedicated L4.

The outer Etude job holds the host. Every cell uses the maintained update
benchmark in a fresh process and Etude home, with a private compiler cache.
"""

from contextlib import nullcontext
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
from threading import Event, Thread
import time
from typing import Literal
from unittest.mock import patch

from etude.jobs import TrainingJob
from etude.spec import Variable
from etude.train.state import read_state
from etude.train.tracking import track
import psutil
from pydantic import BaseModel
import torch

from manabot.backends.torch.policy import ActorCritic
from manabot.experiment.setup import machine_setup
from manabot.policy.checkpoint import read_safetensors
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input
from manabot.training.loops.self_play import SelfPlay
from manabot.training.state.continuation import LEARNER_FILE
import managym._managym as engine
from scripts.bench_training_update import BenchmarkConfig, train as train_update

Arm = Literal["eager", "compiled"]
Size = Literal["v3", "v2"]
ORDER: tuple[Arm, ...] = ("eager", "compiled", "compiled", "eager")
SEEDS = (40901, 40902)
CORPUS_SHA256 = "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb"


class Config(BaseModel):
    smoke: bool = False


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


def v3() -> SelfPlay:
    return settings("v3")


def v2() -> SelfPlay:
    return settings("v2")


def smoke_settings() -> SelfPlay:
    return settings("v3", smoke=True)


def train_cell(config: BenchmarkConfig) -> None:
    arm = os.environ["BENCH_ARM"]
    if arm == "compiled":
        assert config.settings.device == "cuda" and config.settings.precision == "bf16"
        compiled = torch.compile(
            ActorCritic._forward_distribution_body, backend="inductor", dynamic=True
        )
        scope = patch.object(ActorCritic, "_forward_distribution_body", compiled)
    else:
        assert arm == "eager"
        scope = nullcontext()
    with scope:
        train_update(config)


def driver_file(directory: Path) -> Path:
    source = (ROOT / "scripts/bench_training_update.py").read_text()
    for old, new in (
        ("timeout=240,", "timeout=7200,"),
        (
            'TemporaryDirectory(prefix="manabot-update-")',
            'nullcontext(os.environ["BENCH_HOME"])',
        ),
        (
            "from scripts.bench_training_update import BenchmarkConfig, train",
            "from experiments.tla_compile import BenchmarkConfig, train_cell as train",
        ),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"update benchmark changed: {old}")
        source = source.replace(old, new)
    path = directory / "bench.py"
    path.write_text(source)
    return path


def command_output(*command: str) -> str:
    return subprocess.check_output(command, text=True, timeout=15).strip()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def retain_tensor_digests(out: Path, seed: int) -> None:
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


def execute_cell(
    driver: Path, out: Path, size: Size, seed: int, arm: Arm, *, smoke: bool = False
) -> None:
    out.mkdir(parents=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "BENCH_ARM": arm,
        "BENCH_HOME": str(out),
        "TORCHINDUCTOR_CACHE_DIR": str(out / "inductor"),
        "TRITON_CACHE_DIR": str(out / "triton"),
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
        "TORCH_LOGS": "recompiles",
    }
    recipe = "smoke_settings" if smoke else size
    print(f"start {out.name} {size} {seed} {arm}", flush=True)
    started = time.time_ns()
    with (out / "run.log").open("w") as log:
        with subprocess.Popen(
            [
                sys.executable,
                str(driver),
                "--recipe",
                f"experiments.tla_compile:{recipe}",
                "--device",
                "cpu" if smoke else "cuda",
                "--seed",
                str(seed),
                "--streams",
                "2" if smoke else "256",
                "--updates",
                "1" if smoke else "8",
                "--json",
                str(out / "rows.json"),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            stopped = Event()
            sampler = Thread(
                target=sample_memory, args=(process.pid, out / "memory.jsonl", stopped)
            )
            if not smoke:
                sampler.start()
            try:
                code = process.wait()
            finally:
                stopped.set()
                if not smoke:
                    sampler.join()
    (out / "elapsed.json").write_text(
        json.dumps({"started_ns": started, "finished_ns": time.time_ns(), "exit": code})
    )
    for cache in ("inductor", "triton"):
        shutil.rmtree(out / cache, ignore_errors=True)
    if code:
        tail = (out / "run.log").read_text().splitlines()[-35:]
        raise RuntimeError(f"{out.name} exited {code}\n" + "\n".join(tail))
    retain_tensor_digests(out, seed)
    print(f"finished {out.name}", flush=True)


def train(config: Config) -> None:
    with track(config=config) as run:
        if corpus_input().sha256 != CORPUS_SHA256:
            raise ValueError("the prescribed TLA pool digest changed")
        driver = driver_file(run.out)
        if config.smoke:
            execute_cell(driver, run.out / "smoke", "v3", SEEDS[0], "eager", smoke=True)
            return
        if (
            command_output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
            != "NVIDIA L4"
        ):
            raise RuntimeError("this comparison needs one NVIDIA L4")
        (run.out / "host.json").write_text(json.dumps(host_readings(), indent=2))
        staging = run.out.parent / "benchmark-cells"
        staging.mkdir()
        for size in ("v3", "v2"):
            for ordinal, arm in enumerate(ORDER, 1):
                for seed in SEEDS:
                    cell = staging / f"{size}-solo-{ordinal}-{arm}-{seed}"
                    try:
                        execute_cell(driver, cell, size, seed, arm)
                    finally:
                        if cell.exists():
                            cell.rename(run.out / cell.name)
                    run.log(
                        cells=(0 if size == "v3" else 8)
                        + (ordinal - 1) * 2
                        + SEEDS.index(seed)
                        + 1
                    )


def training_jobs() -> list[TrainingJob[Config]]:
    return [
        TrainingJob(
            name="solo",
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
            max_usd=Decimal("10"),
            max_attempts=1,
        )
    ]
