"""Single-host timing and retained-minibatch traces for the TLA Scene study."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import socket
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING, Literal, TypedDict, cast
from unittest.mock import patch
from urllib.request import urlopen

from etude.eval.source import source_commit
from etude.jobs import TrainingJob
from etude.train.tracking import track
import numpy as np
from pydantic import BaseModel

from experiments import tla_frontier as frontier
from experiments.gpu_packing_bench import probe_hardware
from manabot.experiment.setup import machine_setup
from scripts.bench_training_update import BenchmarkConfig, measure_run

if TYPE_CHECKING:
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.rollout import AdmittedRollout
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.learning import Precision

SEED = 60901
HISTORICAL_REVISION = "0ebc997d0337deb899cc7c9e54d5fecdc918f955"
HISTORICAL_FILES = {
    "manabot/scene/input.py": "7e8f637f1505116e8be40195669ab118cb4fee6d822a499572b6d19d5cd81744",
    "manabot/backends/torch/scene_policy.py": "72ca2cfd76ef21515a899c4908c9b2a8af7fb25162219ebe4b344572e9b652b1",
}
FORWARD_PHASE = "Learning/Minibatches/Forward and loss"

type Scorer = Literal["scene", "scene-pre-r14", "v11"]


class TimingConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


@dataclass(frozen=True)
class Arm:
    scorer: Scorer
    updates: int
    execution_rows: int
    size: frontier.SizeLabel = frontier.SMALL
    minibatch_rows: int | None = None
    block: int = 1

    @property
    def label(self) -> str:
        return f"{self.scorer}-{self.size}-{self.execution_rows}"


MATCHED: tuple[Scorer, ...] = ("scene-pre-r14", "scene", "v11")


def timing_arms(config: TimingConfig) -> Iterator[Arm]:
    if config.device == "cpu":
        for scorer in MATCHED:
            yield Arm(scorer, 1, 16)
        return
    for block, order in enumerate((MATCHED, MATCHED[::-1]), 1):
        for scorer in order:
            yield Arm(scorer, 5, 16, block=block)
    for rows in (64, 128, 256):
        for scorer in ("scene", "v11") if rows != 128 else ("v11", "scene"):
            yield Arm(scorer, 5, rows, minibatch_rows=256)
    yield Arm("scene", 5, 64, frontier.LARGE, minibatch_rows=256)


class Reading(BenchmarkConfig):
    historical: Path | None = None
    use_historical: bool = False
    trace_out: Path | None = None


def reading(config: TimingConfig, arm: Arm, history: Path) -> Reading:
    smoke = config.device == "cpu"
    settings = frontier.settings(
        frontier.FrontierConfig(
            size=arm.size,
            updates=arm.updates,
            device=config.device,
            streams=2 if smoke else 16,
            workers=2 if smoke else 4,
            policy_input="v11" if arm.scorer == "v11" else "scene",
            checkpoint_every=arm.updates,
            checkpoint_weights="raw",
            unreadable_threshold=0 if arm.scorer == "v11" else 0.01,
        ),
        compare_inputs=True,
    )
    settings.collection_rows = arm.execution_rows
    settings.learner_rows = arm.execution_rows
    assert arm.minibatch_rows is None or arm.minibatch_rows >= arm.execution_rows
    settings.learning = settings.learning.model_copy(
        update={"minibatch_rows": arm.minibatch_rows}
    )
    return Reading(
        settings=settings,
        updates=arm.updates,
        historical=history if arm.scorer != "v11" else None,
        use_historical=arm.scorer == "scene-pre-r14",
    )


def fetch_historical(directory: Path) -> None:
    for name, digest in HISTORICAL_FILES.items():
        url = f"https://raw.githubusercontent.com/loopflowstudio/manabot/{HISTORICAL_REVISION}/{name}"
        with urlopen(url, timeout=20) as response:
            data = response.read(64 * 1024)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"historical Scene source digest differs for {name}")
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def load_source(name: str, path: Path, stack: ExitStack) -> ModuleType:
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    stack.callback(sys.modules.pop, name)
    spec.loader.exec_module(module)
    return module


@contextmanager
def historical_scorer(directory: Path) -> Iterator[ModuleType]:
    """Load the pinned scorer with its own preparer and the installed engine."""
    from manabot.scene import input as installed_input

    with ExitStack() as stack:
        source, policy = HISTORICAL_FILES
        old_input = load_source(
            "manabot.scene._pre_r14_input", directory / source, stack
        )
        # The historical scorer imports this name. All installed callers keep
        # their existing bindings, and the normal import is restored immediately.
        name = installed_input.__name__
        sys.modules[name] = old_input
        try:
            old_policy = load_source(
                "manabot.backends.torch._pre_r14_scene_policy",
                directory / policy,
                stack,
            )
        finally:
            sys.modules[name] = installed_input
        yield old_policy


@contextmanager
def use_historical_scorer(directory: Path) -> Iterator[None]:
    """Use the two frozen files for complete updates in one benchmark process."""
    from manabot.backends.torch import checkpoint, collection, runtime

    with (
        historical_scorer(directory) as legacy,
        patch.object(runtime, "ScenePolicy", legacy.ScenePolicy),
        patch.object(checkpoint, "ScenePolicy", legacy.ScenePolicy),
        patch.multiple(
            collection,
            ScenePolicy=legacy.ScenePolicy,
            SceneInference=legacy.SceneInference,
        ),
    ):
        yield


def weight_digest(agent: "ScenePolicy | ActorCritic") -> str:
    digest = sha256()
    for name, parameter in sorted(agent.state_dict().items()):
        digest.update(name.encode() + b"\0")
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def trace_minibatch(
    out: Path,
    agent: "ScenePolicy | ActorCritic",
    admitted: "AdmittedRollout",
    indexes: np.ndarray,
    device: "torch.device",
    precision: "Precision",
    weights: str,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Trace a warmed forward/backward without touching learner gradients or Adam."""
    import torch
    from torch.nn import functional as F
    from torch.profiler import ProfilerActivity, profile, record_function

    from manabot.backends.torch.arrays import transfer
    from manabot.backends.torch.learner import forward_precision
    from manabot.backends.torch.rl import policy_logs

    rows = admitted.batch.observations(indexes).observation
    out.mkdir(parents=True, exist_ok=True)

    def score() -> tuple[torch.Tensor, torch.Tensor, int, int]:
        with record_function("Prepare observations"):
            host = agent.prepare_admitted(rows)
        with record_function("Transfer observations"):
            prepared, transferred, copies = transfer(host, device)
        with record_function("Learner forward"), forward_precision(precision, device):
            logits, values = agent.forward_distribution(prepared)
        with record_function("Learner backward"):
            logs = policy_logs(logits.float(), prepared.legal)
            # Use the same scalar probe objective in both implementations.
            legal = logs.masked_fill(~prepared.legal, 0)
            loss = legal.square().mean() + values.float().square().mean()
            torch.autograd.grad(loss, tuple(agent.parameters()), allow_unused=True)
        return legal.detach(), values.detach().float(), transferred, copies

    sdpa_widths: set[int] = set()
    sdpa = F.scaled_dot_product_attention

    def record_width(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sdpa_widths.update(part.shape[-1] for part in (query, key, value))
        return sdpa(query, key, value, attn_mask=attn_mask)

    # Capture the actual padded inputs during warmup, outside the timed trace.
    with patch.object(F, "scaled_dot_product_attention", record_width):
        score()
    (sdpa_head_dim,) = sdpa_widths
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as trace:
        logs, values, transferred, copies = score()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    trace.export_chrome_trace(str(out / "learner.json.gz"))
    events = trace.key_averages()
    width, heads = (
        (agent.config.width, agent.config.heads)
        if hasattr(agent.config, "width")
        else (agent.config.hidden_dim, agent.config.num_attention_heads)
    )
    receipt = {
        "device": str(device),
        "precision": precision,
        "row_indexes": indexes.tolist(),
        "weights_sha256": weights,
        "width": width,
        "heads": heads,
        "learned_head_dim": width // heads,
        "sdpa_head_dim": sdpa_head_dim,
        "observation_bytes": transferred,
        "observation_copies": copies,
        "attention_ops": {
            event.key: event.count
            for event in events
            if "attention" in event.key or "sdpa" in event.key
        },
        "events": [
            {
                "name": event.key,
                "calls": event.count,
                "cpu_us": event.cpu_time_total,
                "self_cpu_us": event.self_cpu_time_total,
                "device_us": event.device_time_total,
                "self_device_us": event.self_device_time_total,
            }
            for event in events
        ],
    }
    (out / "sdpa_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return logs, values


@contextmanager
def trace_learner(config: Reading) -> Iterator[None]:
    """Replay the first admitted learner chunk of the last, separate update."""
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.rollout import AdmittedRollout
    from manabot.backends.torch.scene_policy import ScenePolicy

    out = config.trace_out
    assert out is not None
    original = AdmittedRollout.admit_rows
    traced = False

    def admit_rows(self: AdmittedRollout, indexes: np.ndarray, chunk_rows: int) -> None:
        nonlocal traced
        original(self, indexes, chunk_rows)
        if not traced:
            traced = True
            agent = self.agent
            assert isinstance(agent, (ScenePolicy, ActorCritic))
            indexes = indexes[:chunk_rows]
            device = next(agent.parameters()).device
            # Scoring a clone keeps compile, program and other execution caches
            # from changing the actual learner in this diagnostic run.
            current = deepcopy(agent)
            weights = weight_digest(current)
            name = "scene" if isinstance(current, ScenePolicy) else "v11"
            current_result = trace_minibatch(
                out / name,
                current,
                self,
                indexes,
                device,
                config.settings.precision,
                weights,
            )
            if isinstance(current, ScenePolicy):
                assert config.historical is not None
                with historical_scorer(config.historical) as legacy:
                    with torch.random.fork_rng(devices=[]):
                        old = legacy.ScenePolicy(
                            current.config.width,
                            current.config.heads,
                            depth=current.config.depth,
                            encoder=current.config.encoder,
                            space=current.observation_space,
                        )
                    old.to(device).train()
                    old.load_state_dict(current.state_dict(), strict=True)
                    assert weight_digest(old) == weights
                    baseline_result = trace_minibatch(
                        out / "scene-pre-r14",
                        old,
                        self,
                        indexes,
                        device,
                        config.settings.precision,
                        weights,
                    )
                atol = 2e-3 if device.type == "cuda" else 1e-6
                for candidate, reference in zip(
                    current_result, baseline_result, strict=True
                ):
                    torch.testing.assert_close(candidate, reference, atol=atol, rtol=0)

    with patch.object(AdmittedRollout, "admit_rows", admit_rows):
        yield
    if not traced:
        raise RuntimeError("diagnostic update never admitted a learner chunk")


def run_reading(config: Reading) -> None:
    from manabot.training.loops import self_play as execution

    original_step = execution.step

    def record_step(
        settings: execution.SelfPlay,
        learner: execution.SelfPlayLearner,
        ema: execution.BackendPolicy | None,
        collector: execution.Collector,
        counts: execution.Counts,
        rng: np.random.Generator,
        *,
        out: Path,
        backend: execution.SelfPlayBackend | None = None,
        settings_digest: str | None = None,
        teacher: execution.BackendPolicy | None = None,
        deck_belief: object = None,
        hand_belief: object = None,
    ) -> dict[str, object]:
        # Read the production profiler's entry count; no new timer or GPU sync.
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        before = node.count if node else 0
        with ExitStack() as stack:
            if config.trace_out is not None and counts.updates + 1 == config.updates:
                stack.enter_context(trace_learner(config))
            row = original_step(
                settings,
                learner,
                ema,
                collector,
                counts,
                rng,
                out=out,
                backend=backend,
                settings_digest=settings_digest,
                teacher=teacher,
                deck_belief=deck_belief,
                hand_belief=hand_belief,
            )
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        row["learner_forwards"] = (node.count if node else 0) - before
        return row

    with ExitStack() as stack:
        if config.use_historical:
            assert config.historical is not None
            stack.enter_context(use_historical_scorer(config.historical))
        stack.enter_context(patch.object(execution, "step", record_step))
        with track(clocks=execution.CLOCKS, config=config) as run:
            execution.self_play(config.settings, run, updates=config.updates)


def number(row: dict[str, object], key: str) -> float:
    return float(cast(float, row[key]))


class TimingSummary(TypedDict):
    active_ms_per_row: float
    phase_ms_per_row: dict[str, float]
    optimizer_steps: int
    learner_rows_per_forward: float | None


def timing_summary(rows: Sequence[dict[str, object]]) -> TimingSummary:
    """Per-update rates over collected rows and independent nested phase medians."""
    active = [
        1000
        * (number(row, "time/collection") + number(row, "time/learning"))
        / number(row, "rows")
        for row in rows
    ]
    forwards = sum(number(row, "learner_forwards") for row in rows)
    return {
        "active_ms_per_row": median(active),
        "phase_ms_per_row": {
            key: median(
                1000 * number(row, key) / number(row, "rows")
                for row in rows
                if key in row
            )
            for key in sorted(
                {key for row in rows for key in row if key.startswith("time/")}
            )
        },
        "optimizer_steps": sum(
            int(number(row, "numerical/optimizer_steps")) for row in rows
        ),
        "learner_rows_per_forward": (
            sum(number(row, "optimizer_exposures") for row in rows) / forwards
            if forwards
            else None
        ),
    }


def train_timing(config: TimingConfig) -> None:
    import torch

    hardware = probe_hardware()
    if config.device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        if gpu.name != "NVIDIA L4":
            raise ValueError(f"this timing job needs an NVIDIA L4, found {gpu.name}")
        hardware["gpu_uuid"] = str(gpu.uuid)
    readings: list[dict[str, object]] = []
    receipt: dict[str, object] = {
        "host": socket.gethostname(),
        "hardware": hardware,
        "source_commit": source_commit([__file__]),
        "historical_scene_commit": HISTORICAL_REVISION,
        "mode": "smoke" if config.device == "cpu" else "l4",
        "compilation": "eager",
        "readings": readings,
    }
    matched: dict[Scorer, list[dict[str, object]]] = {arm: [] for arm in MATCHED}
    with (
        track(clocks=["readings"], config=config) as run,
        TemporaryDirectory(prefix="scene-pre-r14-") as historical,
    ):
        history = Path(historical)
        fetch_historical(history)
        out = run.out / "timing.json"
        for index, arm in enumerate(timing_arms(config), 1):
            result = measure_run(
                reading(config, arm, history), run_reading, seed=run.seed, timeout=900
            )
            # Each fresh process has its own warmup. The one-update CPU smoke
            # exercises receipt writing without supplying a warm timing point.
            warm = result["rows"][1:]
            summary = timing_summary(warm) if warm else None
            readings.append(
                {
                    "scorer": arm.scorer,
                    "arm": arm.label,
                    "block": arm.block,
                    "settings": result["recipe_settings"],
                    "seed": run.seed,
                    "rows": result["rows"],
                    "warm": summary,
                }
            )
            if arm.execution_rows == 16:
                matched[arm.scorer].extend(warm)
            out.write_text(json.dumps(receipt, indent=2) + "\n")
            metrics = (
                {"active_ms_per_row": summary["active_ms_per_row"]} if summary else {}
            )
            run.log({"arm": arm.label, **metrics}, readings=index)
        if config.device == "cuda":
            summaries = {arm: timing_summary(rows) for arm, rows in matched.items()}
            control = summaries["v11"]["active_ms_per_row"]
            receipt["matched"] = summaries
            receipt["scene_over_v11"] = (
                summaries["scene"]["active_ms_per_row"] / control
            )
            out.write_text(json.dumps(receipt, indent=2) + "\n")
        for scorer in ("scene", "v11"):
            arm = Arm(scorer, 2 if config.device == "cuda" else 1, 16)
            diagnostic = reading(config, arm, history).model_copy(
                update={"trace_out": run.out / "profiles"}
            )
            measure_run(diagnostic, run_reading, seed=run.seed, timeout=900)


def timing_job(revision: str) -> TrainingJob[TimingConfig]:
    return TrainingJob(
        name="timing",
        train=train_timing,
        config=TimingConfig(),
        smoke=TimingConfig(device="cpu"),
        seeds=(SEED,),
        repo=str(frontier.ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts")
        + "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
        "tests/training/test_scene_self_play.py -k train_mode_collection_and_learner_agree\n",
        max_hours=1,
        max_usd=Decimal("1.50"),
        max_attempts=1,
    )


def train(config: TimingConfig) -> None:
    # Etude loads standalone recipe files with runpy. Resolve the children from
    # the importable module so the same job can run from a launcher bundle.
    from experiments.tla_scene_timing import train_timing

    train_timing(config)
