"""Compare eager and Inductor self-play on one dedicated L4.

The timing job runs each cell in a fresh process and Etude home with a private
compiler cache. The parity job compares both forwards on one captured update.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Literal, NotRequired, TypedDict
from unittest.mock import patch

from etude.jobs import TrainingJob
from etude.report import Report, markdown_file
from etude.spec import Variable
from etude.train.read import read
from etude.train.state import read_state
from etude.train.tracking import track
import numpy as np
import psutil
from pydantic import BaseModel
import torch

from manabot.backends.torch import rl, runtime
from manabot.backends.torch.arrays import from_numpy, on_device, to_numpy
from manabot.backends.torch.capture import Settings, Targets, capture, minibatches
from manabot.backends.torch.checkpoint import read_policy, restore_policy
from manabot.backends.torch.compile import eager_forward
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.backends.torch.precision import forward_precision
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import file_sha256
from manabot.policy.captured_observations import unpack_observation
from manabot.policy.checkpoint import read_safetensors
from manabot.policy.inference import InferenceLayout
from manabot.policy.prepare import Prepared
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, corpus_path
from manabot.training.learning import IterationSchedule, recommended_training_precision
from manabot.training.loops.self_play import (
    CLOCKS,
    SelfPlay,
    collection_layout,
    self_play,
)
from manabot.training.panels import ML, PERF
from manabot.training.state.continuation import LEARNER_FILE
from manabot.training.updates.objective import minibatch_objective
import managym._managym as engine
from managym.recording import read_records
from managym.replay import walk

Arm = Literal["eager", "compiled"]
Size = Literal["small", "v2", "v3", "large"]
SCALE_SIZES: tuple[Size, ...] = ("small", "v2", "v3", "large")
ORDER: tuple[Arm, ...] = ("eager", "compiled", "compiled", "eager")
SEEDS = (40901, 40902)
CORPUS_SHA256 = "fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb"
INDUCTOR_ENV = {"TORCHINDUCTOR_COMPILE_THREADS": "2", "TORCH_LOGS": "recompiles"}


class Config(BaseModel):
    smoke: bool = False


class Cell(BaseModel):
    size: Size
    arm: Arm
    smoke: bool

    @property
    def updates(self) -> int:
        return 1 if self.smoke else 8


def settings(
    size: Size, *, smoke: bool = False, record_games: float = 0.002
) -> SelfPlay:
    config = (
        tla_trophy.smoke_config()
        if smoke
        else tla_trophy.Config(checkpoint_every=8, record_games=record_games)
    )
    base = tla_trophy.settings(config)
    # Retain the schedule used by the published timing cells.
    base = base.model_copy(
        update={
            "learning": base.learning.model_copy(
                update={"iteration_schedule": IterationSchedule(steps=2000)}
            )
        }
    )
    if size == "small":
        model = base.model.model_copy(
            update={
                "hidden_dim": 64,
                "attention_layers": 4,
                "num_attention_heads": 4,
                "attention_feedforward_dim": 256,
            }
        )
        base = base.model_copy(
            update={
                "model": model,
                "precision": recommended_training_precision(base.device, model),
            }
        )
    elif size == "v2":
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
    elif size == "large":
        model = base.model.model_copy(
            update={
                "hidden_dim": 512,
                "attention_layers": 12,
                "num_attention_heads": 8,
                "attention_feedforward_dim": 2048,
            }
        )
        base = base.model_copy(
            update={
                "model": model,
                "precision": recommended_training_precision(base.device, model),
                "bootstrap_rows": 256,
                "learner_rows": 256,
            }
        )
    if smoke:
        return SelfPlay.model_validate(
            {**base.model_dump(), "batch_closure": "exact-quota"}
        )
    return base


def train_cell(config: Cell) -> None:
    workload = settings(config.size, smoke=config.smoke)
    if config.arm == "compiled":
        assert workload.device == "cuda"
        scope: AbstractContextManager[object] = nullcontext()
    else:
        scope = eager_forward()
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


def record_host(out: Path) -> None:
    gpu_name = command_output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    readings = {
        "hostname": platform.node(),
        "gpu_name": gpu_name,
        "python": sys.version,
        "torch": torch.__version__,
        "etude": version("etude-sdk"),
        "revision": os.getenv("ETUDE_COMMIT"),
        "engine_sha256": file_sha256(engine.__file__),
        "lock_sha256": file_sha256(ROOT / "uv.lock"),
        "corpus_sha256": corpus_input().sha256,
        "cpu": command_output("lscpu"),
        "cpus": sorted(os.sched_getaffinity(0)),
        "limits": cgroup_readings(cgroup(), "memory.max", "cpu.max"),
        "gpu": command_output("nvidia-smi", "-q"),
    }
    (out / "host.json").write_text(json.dumps(readings, indent=2))


def wait_with_memory_samples(process: subprocess.Popen[bytes], path: Path) -> int:
    parent = psutil.Process(process.pid)
    directory = cgroup()
    with path.open("w", buffering=1) as stream:
        while process.poll() is None:
            processes = []
            try:
                children = [parent, *parent.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for child in children:
                try:
                    processes.append(
                        (
                            child.pid,
                            child.ppid(),
                            child.name(),
                            child.memory_info().rss,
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
            try:
                return process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                continue
    return process.wait()


def execute_cell(
    out: Path,
    cell: Cell,
    seed: int,
    *,
    inductor_env: dict[str, str] | None = None,
) -> None:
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
        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
        "MANABOT_COMPILE_CACHE": "0",
        **(INDUCTOR_ENV if inductor_env is None else inductor_env),
    }
    print(f"start {out.name} {cell.size} {seed} {cell.arm}", flush=True)
    started = time.time_ns()
    try:
        with (
            (out / "run.log").open("w") as log,
            subprocess.Popen(
                [sys.executable, "-m", "etude", "train", str(declaration)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process,
        ):
            try:
                code = (
                    process.wait()
                    if cell.smoke
                    else wait_with_memory_samples(process, out / "memory.jsonl")
                )
            except BaseException:
                # Stop this cell and its workers before Popen waits on exit.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                raise
        (out / "elapsed.json").write_text(
            json.dumps(
                {"started_ns": started, "finished_ns": time.time_ns(), "exit": code}
            )
        )
    finally:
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
    with track(config=config) as run, staged_cells(run.out) as staging:
        if corpus_input().sha256 != CORPUS_SHA256:
            raise ValueError("the prescribed TLA pool digest changed")
        if config.smoke:
            execute_cell(
                staging / "smoke", Cell(size="v3", arm="eager", smoke=True), SEEDS[0]
            )
            return
        record_host(run.out)
        completed = 0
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


def compare_trials[T](
    rows: int,
    measure: Callable[[], T],
    differences: Callable[[T, T], dict[str, float]],
    candidate: AbstractContextManager[object],
) -> ParityComparison:
    reference = measure()
    # Release the repeat's gradient arrays before allocating the candidate's.
    repeat = differences(reference, measure())
    with candidate:
        actual = measure()
    return {
        "rows": rows,
        "eager_repeat": repeat,
        "candidate": differences(reference, actual),
    }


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
    logs, partition = rl.policy_logs_and_partition(
        logits, obs.legal, check_numerics=False
    )
    loss, _, _ = minibatch_objective(
        logits,
        values,
        obs.legal,
        actions=actions,
        advantages=from_numpy(targets.advantages, device),
        value_targets=from_numpy(targets.value_targets, device),
        behavior_logs=behavior_logs,
        reference=from_numpy(targets.reference, device),
        actor_mask=actor_mask,
        logs=logs,
        log_partition=partition,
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


def compare_collection(
    directory: Path,
    agent: ActorCritic,
    candidate: AbstractContextManager[object],
    *,
    layout: InferenceLayout | None,
) -> list[ParityComparison]:
    collection: list[ParityComparison] = []
    calls = json.loads((directory / "calls.json").read_text())
    with PolicyInference(agent, layout=layout) as inference:
        for row in calls:
            with np.load(
                directory / "collection" / f"{row['index']:05d}.npz"
            ) as arrays:
                obs = inference.prepare(
                    unpack_observation(arrays, agent.observation_space)
                )
            comparison = compare_trials(
                obs.batch,
                lambda: forward_evidence(obs, *agent.forward_distribution(obs)),
                forward_differences,
                candidate,
            )
            comparison["call"] = row.get("source_call", row["index"])
            collection.append(comparison)
    return collection


def check_parity(
    directory: Path, workload: SelfPlay, candidate: AbstractContextManager[None]
) -> ParityReport:
    checkpoint_file = directory / "initial.pt"
    checkpoint = read_policy(checkpoint_file)
    device = torch.device(workload.device)
    precision = workload.precision
    layout = collection_layout(workload)

    def policy() -> ActorCritic:
        return restore_policy(checkpoint).to(device).train()

    agent = policy()
    with torch.no_grad(), forward_precision(precision, device):
        collection = compare_collection(directory, agent, candidate, layout=layout)
    if not collection:
        raise ValueError("parity capture has no collection calls")
    raw, targets, coefficients, _ = next(
        minibatches(directory, 1, space=checkpoint.space)
    )
    obs = on_device(agent.prepare(raw, layout=layout), device)
    del agent

    def measure() -> LearnerEvidence:
        learner = Learner(
            policy(),
            device,
            precision=precision,
            minibatch_rows=obs.batch,
        )
        return evaluate_learner(learner, obs, targets, coefficients)

    learner_result = compare_trials(obs.batch, measure, learner_differences, candidate)
    return {
        "checkpoint_sha256": file_sha256(checkpoint_file),
        "collection": collection,
        "learner": learner_result,
        "within_eager_repeat": all(
            actual <= row["eager_repeat"][metric]
            for row in [*collection, learner_result]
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
    workload = settings("v3", smoke=config.smoke, record_games=0.02)
    indices = (0,) if config.smoke else (0, 31, 127)
    with track(clocks=CLOCKS, config=config) as run:
        if not config.smoke:
            record_host(run.out)
        directory = run.out / "capture"
        capture(directory, workload, run, collection_indices=indices, learner_count=1)
        candidate = nullcontext() if config.smoke else compiled_forward()
        with runtime.scoped(workload.threads, workload.precision, workload.device):
            result = check_parity(directory, workload, candidate)
        games = [] if config.smoke else verify_games(run.out / "games")
        if not config.smoke and not games:
            raise ValueError("the parity capture retained no completed game")
        result["verified_games"] = games
        result["smoke"] = config.smoke
        receipt = json.dumps(result, indent=2, allow_nan=False)
        (run.out / "parity.json").write_text(receipt)
        print(receipt, flush=True)


def train_scale(config: Config) -> None:
    """Measure integrated default CUDA compile vs eager from ~1M to ~56M params."""
    with track(config=config) as run, staged_cells(run.out) as staging:
        if corpus_input().sha256 != CORPUS_SHA256:
            raise ValueError("the prescribed TLA pool digest changed")
        if config.smoke:
            execute_cell(
                staging / "smoke", Cell(size="small", arm="eager", smoke=True), SEEDS[0]
            )
            return
        record_host(run.out)
        completed = 0
        for size in SCALE_SIZES:
            for arm in ("eager", "compiled"):
                cell = staging / f"{size}-{arm}-{SEEDS[0]}"
                execute_cell(
                    cell,
                    Cell(size=size, arm=arm, smoke=False),
                    SEEDS[0],
                    inductor_env={"TORCH_LOGS": "recompiles"},
                )
                completed += 1
                run.log(cells=completed)
        verify_cuda_features(staging / "cuda-features")


class FeatureCell(BaseModel):
    updates: int
    arm: Arm


def train_feature_cell(config: FeatureCell) -> None:
    base = settings("small", smoke=False, record_games=0.0)
    gru_workload = SelfPlay.model_validate(
        {
            **base.model_dump(),
            "model": {
                **base.model.model_dump(),
                "decision_memory": "gru",
                "decision_memory_summaries": 1,
                "policy_film": True,
                "recent_events": False,
            },
            "observation": {
                **base.observation.model_dump(),
                "max_decision_records": 32,
                "max_decision_reference_details": 2048,
                "max_decision_references": 256,
                "max_decision_members": 256,
            },
            "learning": {**base.learning.model_dump(), "ema": 0.99},
            "batch_closure": "exact-quota",
            "streams": 32,
            "workers": 2,
            "transitions": 16,
            "collection_rows": 32,
            "bootstrap_rows": 32,
            "learner_rows": 32,
            "checkpoint_every": 1,
        }
    )
    scope: AbstractContextManager[object] = (
        eager_forward() if config.arm == "eager" else nullcontext()
    )
    with scope, track(clocks=CLOCKS, config={"feature": "gru_ema_resume"}) as run:
        self_play(gru_workload, run, updates=config.updates)


def verify_cuda_features(out: Path) -> None:
    """Verify GRU decision memory, exact-quota, ema-self, and eager->compiled resume on CUDA."""
    out.mkdir(parents=True, exist_ok=True)
    corpus = corpus_input().model_copy(update={"uri": corpus_path().as_uri()})
    base_env = {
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
        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
        "TORCH_LOGS": "recompiles",
    }
    try:
        declaration = out / "feature.py"
        for updates, arm in ((1, "eager"), (2, "compiled")):
            cell = FeatureCell(updates=updates, arm=arm)
            declaration.write_text(
                "from etude.jobs import TrainingJob\n"
                "from etude.spec import Input\n"
                "from experiments.tla_compile import FeatureCell, train_feature_cell\n\n"
                "def training_jobs() -> list[TrainingJob[FeatureCell]]:\n"
                "    return [TrainingJob(name='feature', train=train_feature_cell, "
                f"config=FeatureCell.model_validate_json({cell.model_dump_json()!r}), "
                f"inputs=(Input.model_validate_json({corpus.model_dump_json()!r}),), "
                f"seeds=({SEEDS[0]},))]\n"
            )
            log_path = out / f"feature_{arm}.log"
            with log_path.open("w") as log:
                subprocess.run(
                    [sys.executable, "-m", "etude", "train", str(declaration)],
                    env=base_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    finally:
        for cache in ("inductor", "triton"):
            shutil.rmtree(out / cache, ignore_errors=True)
    (out / "verified.json").write_text(
        json.dumps({"gru_exact_quota_ema_self_resume": True}, indent=2)
    )


def training_jobs() -> list[TrainingJob[Config]]:
    threads = tuple(
        Variable(name=name, value="2")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    )
    compile_env = tuple(
        Variable(name=name, value=value) for name, value in INDUCTOR_ENV.items()
    )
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
            environment=threads,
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
            environment=(*threads, *compile_env),
            max_hours=1,
            max_usd=Decimal("1.50"),
            max_attempts=1,
        ),
        TrainingJob(
            name="integrated-scale",
            train=train_scale,
            config=Config(),
            smoke=Config(smoke=True),
            seeds=(0,),
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            inputs=(corpus_input(),),
            environment=threads,
            max_hours=3,
            max_usd=Decimal("4"),
            max_attempts=1,
        ),
    ]


def report() -> Report:
    return Report(
        title="CUDA self-play forward compilation",
        summary=(
            "Inductor gave 1.30×–1.75× steady-state speedups on L4 with "
            "roughly unchanged VRAM, paying back cold compilation after 11–41 updates."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("throughput", "training", "cuda", "inductor"),
        revisit=(
            "Short uncached runs or packed GPUs change the compile payback.",
            "New observation or model shapes bring back recompile churn.",
        ),
        body=markdown_file("reports/tla_compile.md"),
        perf=PERF,
        ml=ML,
    )
