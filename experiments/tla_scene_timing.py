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
from typing import TYPE_CHECKING, Any, Literal, TypedDict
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
from scripts.bench_training_update import BenchmarkConfig, UpdateRow, measure_run

if TYPE_CHECKING:
    import torch

    from manabot.backends.torch.learner import Learner
    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.rollout import AdmittedRollout
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.policy.prepare import Prepared
    from manabot.scene.config import Encoder
    from manabot.scene.rows import SceneSpace
    from manabot.training.learning import Precision
    from manabot.training.rollout.actions import ActionRows

SEED = 60901
HISTORICAL_REVISION = "0ebc997d0337deb899cc7c9e54d5fecdc918f955"
HISTORICAL_FILES = {
    "manabot/scene/input.py": "7e8f637f1505116e8be40195669ab118cb4fee6d822a499572b6d19d5cd81744",
    "manabot/backends/torch/scene_policy.py": "72ca2cfd76ef21515a899c4908c9b2a8af7fb25162219ebe4b344572e9b652b1",
}
PARITY_CHECK = (
    "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
    "tests/training/test_scene_self_play.py "
    "-k scene_collection_and_learner_agree_at_training_sizes\n"
)
FORWARD_PHASE = "Learning/Minibatches/Forward and loss"

type Scorer = Literal["scene", "scene-pre-r14", "v11"]
type Workload = tuple[frontier.SizeLabel, int, int | None]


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
    def workload(self) -> Workload:
        return self.size, self.execution_rows, self.minibatch_rows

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


def reading(config: TimingConfig, arm: Arm, history: Path | None = None) -> Reading:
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
        # The checkpoint writer reads the catalog and layout separately. The
        # pinned vocabulary contains its catalog and only supports the v1 layout.
        old_input.Vocabulary.catalog = property(lambda vocabulary: vocabulary)
        old_input.Vocabulary.card_frames = False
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

    with historical_scorer(directory) as legacy:

        class PinnedScenePolicy(legacy.ScenePolicy):
            def __init__(
                self,
                width: int,
                heads: int | None,
                *,
                depth: int,
                encoder: Encoder,
                card_frames: bool = False,
                space: SceneSpace | None = None,
            ) -> None:
                if card_frames:
                    raise ValueError(
                        "The pre-R14 scorer uses the original Scene layout"
                    )
                super().__init__(
                    width, heads, depth=depth, encoder=encoder, space=space
                )

        with (
            patch.object(runtime, "ScenePolicy", PinnedScenePolicy),
            patch.object(checkpoint, "ScenePolicy", PinnedScenePolicy),
            patch.multiple(
                collection,
                ScenePolicy=PinnedScenePolicy,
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
    """Profile the first learner execution chunk of the separate diagnostic update."""
    import torch

    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.rollout import AdmittedRollout
    from manabot.backends.torch.scene_policy import ScenePolicy

    out = config.trace_out
    assert out is not None
    original = AdmittedRollout.rows
    traced = False

    def rows(
        self: AdmittedRollout, indexes: np.ndarray, device: torch.device
    ) -> tuple[Prepared[torch.Tensor], ActionRows]:
        nonlocal traced
        if not traced:
            traced = True
            agent = self.agent
            assert isinstance(agent, (ScenePolicy, ActorCritic))
            # Keep the diagnostic out of the learner's execution caches.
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
            if isinstance(current, ScenePolicy) and config.historical is not None:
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

        return original(self, indexes, device)

    with patch.object(AdmittedRollout, "rows", rows):
        yield
    if not traced:
        raise RuntimeError("diagnostic update never prepared a learner execution chunk")


def run_reading(config: Reading) -> None:
    from manabot.backends.torch.compile import eager_forward
    from manabot.training.loops import self_play as execution

    original_step = execution.step

    def record_step(
        settings: execution.SelfPlay,
        learner: Learner[ActorCritic | ScenePolicy],
        ema: ActorCritic | ScenePolicy | None,
        collector: execution.Collector,
        counts: execution.Counts,
        rng: np.random.Generator,
        **options: Any,  # Forward the self-play loop's keyword arguments untouched.
    ) -> dict[str, object]:
        # Read the production profiler's entry count; no new timer or GPU sync.
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        before = node.count if node else 0
        with ExitStack() as stack:
            if config.trace_out is not None and counts.updates + 1 == config.updates:
                stack.enter_context(trace_learner(config))
            row = original_step(
                settings, learner, ema, collector, counts, rng, **options
            )
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        row["learner_forwards"] = (node.count if node else 0) - before
        return row

    with eager_forward(), ExitStack() as stack:
        if config.use_historical:
            assert config.historical is not None
            stack.enter_context(use_historical_scorer(config.historical))
        stack.enter_context(patch.object(execution, "step", record_step))
        with track(clocks=execution.CLOCKS, config=config) as run:
            execution.self_play(config.settings, run, updates=config.updates)


class TimingSummary(TypedDict):
    active_ms_per_row: float
    phase_ms_per_row: dict[str, float]
    optimizer_steps: int
    learner_rows_per_forward: float | None
    collected_rows: int
    learner_forwards: int
    optimizer_exposures: int
    peak_allocated_cuda_bytes: int | None


def timing_summary(rows: Sequence[UpdateRow]) -> TimingSummary:
    """Per-update rates over collected rows and independent nested phase medians."""
    active = [
        1000 * (row["time/collection"] + row["time/learning"]) / row["rows"]
        for row in rows
    ]
    forwards = sum(row["learner_forwards"] for row in rows)
    exposures = sum(row["optimizer_exposures"] for row in rows)
    allocations = (
        int(row["memory/peak_allocated_cuda_bytes"])
        for row in rows
        if "memory/peak_allocated_cuda_bytes" in row
    )
    return {
        "active_ms_per_row": median(active),
        "phase_ms_per_row": {
            key: median(1000 * row[key] / row["rows"] for row in rows if key in row)
            for key in sorted(
                {key for row in rows for key in row if key.startswith("time/")}
            )
        },
        "optimizer_steps": sum(int(row["numerical/optimizer_steps"]) for row in rows),
        "learner_rows_per_forward": exposures / forwards if forwards else None,
        "collected_rows": int(sum(row["rows"] for row in rows)),
        "learner_forwards": int(forwards),
        "optimizer_exposures": int(exposures),
        "peak_allocated_cuda_bytes": max(allocations, default=None),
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
        "mode": "l4" if config.device == "cuda" else "smoke",
        "readings": readings,
    }
    warm_rows: dict[tuple[Workload, Scorer], list[UpdateRow]] = {}
    workloads: dict[Workload, dict[Scorer, TimingSummary]] = {}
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
                    "execution_mode": "eager",
                    "settings": result["recipe_settings"],
                    "seed": run.seed,
                    "rows": result["rows"],
                    "warm": summary,
                }
            )
            if warm:
                # Each reading reports its own block. The workload pools warm
                # updates across blocks, so its median weights each update once.
                pooled = warm_rows.setdefault((arm.workload, arm.scorer), [])
                pooled.extend(warm)
                workloads.setdefault(arm.workload, {})[arm.scorer] = timing_summary(
                    pooled
                )
            receipt["workloads"] = [
                {
                    "size": size,
                    "execution_rows": rows,
                    "minibatch_rows": minibatch,
                    "scorers": scorers,
                }
                for (size, rows, minibatch), scorers in workloads.items()
            ]
            out.write_text(json.dumps(receipt, indent=2) + "\n")
            metrics = (
                {"active_ms_per_row": summary["active_ms_per_row"]} if summary else {}
            )
            run.log({"arm": arm.label, **metrics}, readings=index)
        if config.device == "cuda":
            summaries = workloads[frontier.SMALL, 16, None]
            control = summaries["v11"]["active_ms_per_row"]
            receipt["matched"] = summaries
            receipt["scene_over_v11"] = (
                summaries["scene"]["active_ms_per_row"] / control
            )
            out.write_text(json.dumps(receipt, indent=2) + "\n")
        updates = 2 if config.device == "cuda" else 1
        for arm in (Arm("scene", updates, 16), Arm("v11", updates, 16)):
            diagnostic = reading(config, arm, history).model_copy(
                update={"trace_out": run.out / "profiles"}
            )
            measure_run(diagnostic, run_reading, seed=run.seed, timeout=900)


def timing_job(revision: str) -> TrainingJob[TimingConfig]:
    return TrainingJob(
        name="timing",
        train=train,
        config=TimingConfig(),
        smoke=TimingConfig(device="cpu"),
        seeds=(SEED,),
        repo=str(frontier.ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts") + PARITY_CHECK,
        max_hours=1,
        max_usd=Decimal("1.50"),
        max_attempts=1,
    )


def train(config: TimingConfig) -> None:
    # Local Etude attempts load the entry point with runpy. Resolve the child
    # config and function from their importable module for the timing workers.
    from experiments.tla_scene_timing import train_timing

    train_timing(config)
