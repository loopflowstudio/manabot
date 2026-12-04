"""Compare cold eager and Inductor self-play processes on one dedicated L4.

The outer Etude job holds the host. Every cell runs ordinary self-play in a
fresh process and Etude home, with a private compiler cache.
"""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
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
from typing import Literal, NotRequired, TypedDict
from unittest.mock import patch

from etude.jobs import TrainingJob
from etude.spec import Variable
from etude.train.read import read
from etude.train.state import read_state
from etude.train.tracking import track
import numpy as np
import psutil
from pydantic import BaseModel
import torch

from manabot.backends.parity import minibatches
from manabot.backends.torch import rl, runtime
from manabot.backends.torch.arrays import from_numpy, on_device, to_numpy
from manabot.backends.torch.capture import capture
from manabot.backends.torch.checkpoint import read_policy, restore_policy
from manabot.backends.torch.learner import Learner, forward_precision
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.experiment.setup import machine_setup
from manabot.policy.captured_observations import unpack_observation
from manabot.policy.checkpoint import read_safetensors
from manabot.policy.prepare import Prepared
from manabot.policy.protocol import Settings, Targets
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, corpus_path
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.state.continuation import LEARNER_FILE
from manabot.training.updates.objective import minibatch_objective
import managym._managym as engine
from managym.recording import read_records
from managym.replay import walk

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
        scope = compiled_forward()
    else:
        scope = nullcontext()
    with scope, track(clocks=CLOCKS, config=config) as run:
        (run.out / "benchmark_settings.json").write_text(workload.model_dump_json())
        self_play(workload, run, updates=config.updates)


def compiled_forward() -> AbstractContextManager[None]:
    compiled = torch.compile(
        ActorCritic._forward_distribution_body, backend="inductor", dynamic=True
    )
    return patch.object(ActorCritic, "_forward_distribution_body", compiled)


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


@dataclass(frozen=True)
class ForwardEvidence:
    legal: np.ndarray
    logits: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class LearnerEvidence:
    forward: ForwardEvidence
    selected_log_ratios: np.ndarray
    gradients: dict[str, np.ndarray]
    loss: float


class ParityComparison(TypedDict):
    call: NotRequired[int]
    rows: int
    eager_repeat: dict[str, float]
    candidate: dict[str, float]


class ParityReport(TypedDict):
    checkpoint_sha256: str
    collection: list[ParityComparison]
    learner: ParityComparison
    within_eager_repeat: bool
    verified_games: NotRequired[list[dict[str, int | None]]]
    smoke: NotRequired[bool]


def forward_evidence(
    obs: Prepared[torch.Tensor], logits: torch.Tensor, values: torch.Tensor
) -> ForwardEvidence:
    legal = to_numpy(obs.legal)
    # Forward fills all padding coordinates with the policy's logit sentinel.
    if not np.array_equal(to_numpy(logits != -1e8), legal):
        raise ValueError("forward changed legal action support")
    return ForwardEvidence(legal, to_numpy(logits)[legal], to_numpy(values))


def max_difference(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape or not (
        np.isfinite(reference).all() and np.isfinite(candidate).all()
    ):
        raise ValueError("parity comparison received mismatched or nonfinite arrays")
    return float(np.abs(reference - candidate).max())


def forward_differences(
    reference: ForwardEvidence, candidate: ForwardEvidence
) -> dict[str, float]:
    if not np.array_equal(reference.legal, candidate.legal):
        raise ValueError("legal action masks differ")
    return {
        "logits": max_difference(reference.logits, candidate.logits),
        "values": max_difference(reference.values, candidate.values),
    }


def learner_differences(
    reference: LearnerEvidence, candidate: LearnerEvidence
) -> dict[str, float]:
    if reference.gradients.keys() != candidate.gradients.keys():
        raise ValueError("gradient parameter sets differ")
    return {
        **forward_differences(reference.forward, candidate.forward),
        "selected_log_ratios": max_difference(
            reference.selected_log_ratios, candidate.selected_log_ratios
        ),
        "gradients": max(
            max_difference(values, candidate.gradients[name])
            for name, values in reference.gradients.items()
        ),
        "loss": abs(reference.loss - candidate.loss),
    }


def evaluate_learner(
    learner: Learner,
    obs: Prepared[torch.Tensor],
    targets: Targets,
    settings: Settings,
) -> LearnerEvidence:
    device = learner.device
    actions = from_numpy(targets.actions.astype(np.int64), device)
    behavior_logs = from_numpy(targets.behavior_logs, device)
    actor_mask = from_numpy(targets.actor_mask.astype(bool), device)
    with learner.forward_precision():
        logits, values = learner.agent.forward_distribution(obs)
    logits, values = logits.float(), values.float()
    logs = rl.policy_logs(logits, obs.legal)
    loss, _, _ = minibatch_objective(
        rl,
        logits,
        values,
        obs.legal,
        actions=actions,
        advantages=from_numpy(targets.advantages, device),
        value_targets=from_numpy(targets.value_targets, device),
        behavior_logs=behavior_logs,
        reference=from_numpy(targets.reference, device),
        actor_mask=actor_mask,
        categorical=learner.agent.config.value_kind == "categorical_wdl",
        clip=settings.clip,
        collection_kl=settings.collection_kl,
        tau=settings.tau,
        reference_forward_kl=settings.reference_forward_kl,
        logit_z_loss=settings.logit_z_loss,
    )
    learner.accumulate(loss, first=True)
    evidence = LearnerEvidence(
        forward_evidence(obs, logits, values),
        to_numpy(
            (rl.action_logs(logs, actions) - rl.action_logs(behavior_logs, actions))[
                actor_mask
            ]
        ),
        {
            name: to_numpy(parameter.grad).copy()
            for name, parameter in learner.agent.named_parameters()
            if parameter.grad is not None
        },
        float(loss.detach()),
    )
    learner.step(
        loss,
        settings.max_grad_norm,
        accumulated=True,
        learning_rate=settings.learning_rate,
    )
    return evidence


def check_parity(
    directory: Path, workload: SelfPlay, candidate: AbstractContextManager[None]
) -> ParityReport:
    checkpoint_file = directory / "initial.pt"
    checkpoint = read_policy(checkpoint_file)
    device = torch.device(workload.device)
    precision = workload.precision

    def policy() -> ActorCritic:
        return (
            restore_policy(
                checkpoint,
                bucketed_shapes=workload.bucketed_shapes,
                live_tokens=workload.live_tokens,
            )
            .to(device)
            .train()
        )

    agent = policy()
    collection: list[ParityComparison] = []
    calls = json.loads((directory / "calls.json").read_text())
    with (
        torch.no_grad(),
        forward_precision(precision, device),
        PolicyInference(agent) as inference,
    ):
        for row in calls:
            with np.load(
                directory / "collection" / f"{row['index']:05d}.npz"
            ) as arrays:
                obs = inference.prepare(unpack_observation(arrays, checkpoint.space))
            reference = forward_evidence(obs, *agent.forward_distribution(obs))
            repeat = forward_evidence(obs, *agent.forward_distribution(obs))
            with candidate:
                actual = forward_evidence(obs, *agent.forward_distribution(obs))
            collection.append(
                {
                    "call": row["source_call"],
                    "rows": obs.batch,
                    "eager_repeat": forward_differences(reference, repeat),
                    "candidate": forward_differences(reference, actual),
                }
            )
    raw, targets, coefficients, _ = next(
        minibatches(directory, 1, space=checkpoint.space)
    )
    obs = on_device(agent.prepare(raw), device)
    del agent, inference

    def measure() -> LearnerEvidence:
        learner = Learner(
            policy(),
            device,
            precision=precision,
            minibatch_rows=obs.batch,
        )
        return evaluate_learner(learner, obs, targets, coefficients)

    reference = measure()
    repeat = measure()
    with candidate:
        actual = measure()
    learner_result: ParityComparison = {
        "rows": obs.batch,
        "eager_repeat": learner_differences(reference, repeat),
        "candidate": learner_differences(reference, actual),
    }
    comparisons = [*collection, learner_result]
    return {
        "checkpoint_sha256": digest(checkpoint_file),
        "collection": collection,
        "learner": learner_result,
        "within_eager_repeat": all(
            actual <= row["eager_repeat"][metric]
            for row in comparisons
            for metric, actual in row["candidate"].items()
        ),
    }


def verify_games(directory: Path) -> list[dict[str, int | None]]:
    verified = []
    for record in read_records(directory):
        game = record.games[0]
        if game.end is None or game.end.status != "complete":
            continue
        replay = walk(record)
        for _ in replay:
            pass
        if replay.stop is None or replay.stop.status != "complete":
            raise ValueError(
                f"recorded game did not replay to completion: {replay.stop}"
            )
        verified.append(
            {
                "seed": game.seed,
                "actions": replay.stop.index,
                "winner": replay.stop.winner,
            }
        )
    return verified


def train_parity(config: Config) -> None:
    workload = settings("v3", smoke=config.smoke)
    indices = (0,) if config.smoke else (0, 31, 127)
    if not config.smoke:
        workload = workload.model_copy(
            update={
                "run_settings": workload.run_settings.model_copy(
                    update={"record_games": 0.02}
                )
            }
        )
    with track(clocks=CLOCKS, config=config) as run:
        if not config.smoke:
            host = host_readings()
            if "NVIDIA L4" not in str(host["gpu"]):
                raise ValueError("the v3 comparison requires an NVIDIA L4")
            (run.out / "host.json").write_text(json.dumps(host, indent=2))
        directory = run.out / "capture"
        capture(directory, workload, run, collection_indices=indices, learner_count=1)
        calls = json.loads((directory / "calls.json").read_text())
        if tuple(row["source_call"] for row in calls) != indices:
            raise ValueError(
                "the capture did not reach every prescribed collection call"
            )
        candidate = nullcontext() if config.smoke else compiled_forward()
        with runtime.scoped(workload.threads, workload.precision, workload.device):
            result = check_parity(directory, workload, candidate)
        games = [] if config.smoke else verify_games(run.out / "games")
        if not config.smoke and not games:
            raise ValueError("the parity capture retained no completed game")
        result["verified_games"] = games
        result["smoke"] = config.smoke
        (run.out / "parity.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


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
        ),
        TrainingJob(
            name="v3-parity-rerun",
            train=train_parity,
            config=Config(),
            smoke=Config(smoke=True),
            seeds=(SEEDS[0],),
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            inputs=(corpus_input(),),
            environment=(
                Variable(name="OMP_NUM_THREADS", value="2"),
                Variable(name="MKL_NUM_THREADS", value="2"),
                Variable(name="TORCHINDUCTOR_COMPILE_THREADS", value="2"),
                Variable(name="TORCH_LOGS", value="recompiles"),
            ),
            max_hours=1,
            max_usd=Decimal("1.50"),
            max_attempts=1,
        ),
    ]
