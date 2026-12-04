"""Single-host timing and retained-minibatch traces for the TLA Scene study."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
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

    from manabot.backends.torch.policy import ActorCritic
    from manabot.backends.torch.rollout import AdmittedRollout
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.training.learning import Precision

SEED = 60901
PREPARATION_SEED = 60905
COMPILE_SEED = 60906
ATTENTION_SEED = 60908
HISTORICAL_REVISION = "0ebc997d0337deb899cc7c9e54d5fecdc918f955"
HISTORICAL_FILES = {
    "manabot/scene/input.py": "7e8f637f1505116e8be40195669ab118cb4fee6d822a499572b6d19d5cd81744",
    "manabot/backends/torch/scene_policy.py": "72ca2cfd76ef21515a899c4908c9b2a8af7fb25162219ebe4b344572e9b652b1",
}
PARITY_CHECK = (
    "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
    "tests/training/test_scene_self_play.py -k train_mode_collection_and_learner_agree\n"
)
COMPILE_CHECK = (
    "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
    "tests/training/test_scene_self_play.py -k 'implementation and compiled'\n"
)
ATTENTION_CHECK = (
    "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
    "tests/model/test_scene_multiplicity.py tests/training/test_scene_self_play.py "
    "-k 'fractional_count or native_stacks or (implementation and packed_keys)'\n"
)
FORWARD_PHASE = "Learning/Minibatches/Forward and loss"

type Scorer = Literal["scene", "scene-pre-r14", "v11"]
type Implementation = Literal["eager", "chunk-numeric", "compiled", "packed-keys"]
type Workload = tuple[frontier.SizeLabel, int, int | None]


class TimingConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"
    compare_preparation: bool = False
    compare_compile: bool = False
    compare_attention: bool = False


@dataclass(frozen=True)
class Arm:
    scorer: Scorer
    updates: int
    execution_rows: int
    size: frontier.SizeLabel = frontier.SMALL
    minibatch_rows: int | None = None
    block: int = 1
    implementation: Implementation = "eager"

    @property
    def workload(self) -> Workload:
        return self.size, self.execution_rows, self.minibatch_rows

    @property
    def label(self) -> str:
        return f"{self.scorer}-{self.implementation}-{self.size}-{self.execution_rows}"


MATCHED: tuple[Scorer, ...] = ("scene-pre-r14", "scene", "v11")


def timing_arms(config: TimingConfig) -> Iterator[Arm]:
    if config.compare_preparation or config.compare_compile or config.compare_attention:
        cpu = config.device == "cpu"
        workloads: list[Workload] = (
            [(frontier.SMALL, 16, None)]
            if cpu
            else [
                (size, rows, None if rows == 16 else 256)
                for size in frontier.SIZES
                for rows in (16, 64, 128)
            ]
        )
        candidate: Implementation = "chunk-numeric"
        if config.compare_compile:
            candidate = "compiled"
        elif config.compare_attention:
            candidate = "packed-keys"
        eager_first: tuple[Implementation, ...] = ("eager", candidate)
        arms = [
            Arm(
                "scene",
                1 if cpu else 5,
                rows,
                size,
                minibatch,
                implementation=implementation,
            )
            for index, (size, rows, minibatch) in enumerate(workloads)
            for implementation in (eager_first if index % 2 == 0 else eager_first[::-1])
        ]
        yield from arms
        if not cpu:
            yield from (replace(arm, block=2) for arm in reversed(arms))
        return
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
    implementation: Implementation = "eager"
    chunk_numeric: bool = False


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
        implementation=arm.implementation,
        chunk_numeric=(
            config.compare_compile
            or config.compare_attention
            or arm.implementation == "chunk-numeric"
        ),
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

    with patch.object(AdmittedRollout, "admit_rows", admit_rows):
        yield
    if not traced:
        raise RuntimeError("diagnostic update never admitted a learner chunk")


@contextmanager
def compile_scene_blocks(backend: str) -> Iterator[None]:
    """Compile the same tensor region for every block without wrapping modules."""
    import torch

    from manabot.backends.torch.scene_policy import SceneBlock

    # Inductor can fuse away the BF16 rounding between Torch operators.
    options = {"emulate_precision_casts": True} if backend == "inductor" else None
    compiled = torch.compile(
        SceneBlock.update_nodes,
        backend=backend,
        dynamic=True,
        fullgraph=True,
        options=options,
    )
    with patch.object(SceneBlock, "update_nodes", compiled):
        yield


def pack_multiplicity_keys(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_count: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write the original FlashAttention coordinates directly at padded width."""
    import torch
    from torch.nn import functional as F

    width = q.shape[-1]
    padded = (width + 8) // 8 * 8
    shape = q.shape[:-1]
    zeros = q.new_zeros((padded - width - 1,)).expand(*shape, -1)
    ones = q.new_full((1,), padded**0.5).expand(*shape, 1)
    bias = log_count.to(k.dtype)[:, None, None].expand(*shape, 1)
    return (
        torch.cat((q * (padded / width) ** 0.5, ones, zeros), dim=-1),
        torch.cat((k, bias, zeros), dim=-1),
        F.pad(v, (0, padded - width)),
    )


def compilation_metrics() -> dict[str, float]:
    from torch._dynamo.utils import compilation_time_metrics, counters, guard_failures

    frames = compilation_time_metrics.get("_compile.compile_inner", [])
    backwards = compilation_time_metrics.get("compile_fx.<locals>.bw_compiler", [])
    return {
        "compile/seconds": sum(frames) + sum(backwards),
        "compile/graphs": counters["stats"]["unique_graphs"],
        "compile/guard_failures": sum(map(len, guard_failures.values())),
        "compile/graph_breaks": sum(counters["graph_break"].values()),
    }


def run_reading(config: Reading) -> None:
    from manabot.backends.torch import scene_policy
    from manabot.training.loops import self_play as execution

    original_step = execution.step
    compiled = config.implementation == "compiled"

    def record_step(
        settings: execution.SelfPlay,
        learner: execution.SelfPlayLearner,
        ema: execution.BackendPolicy | None,
        collector: execution.Collector,
        counts: execution.Counts,
        rng: np.random.Generator,
        **options: Any,  # Forward the self-play loop's keyword arguments untouched.
    ) -> dict[str, object]:
        # Read the production profiler's entry count; no new timer or GPU sync.
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        before = node.count if node else 0
        compile_before = compilation_metrics() if compiled else {}
        with ExitStack() as stack:
            if config.trace_out is not None and counts.updates + 1 == config.updates:
                stack.enter_context(trace_learner(config))
            row = original_step(
                settings, learner, ema, collector, counts, rng, **options
            )
        node = learner.profiler.node_cache.get(FORWARD_PHASE)
        row["learner_forwards"] = (node.count if node else 0) - before
        if compiled:
            row.update(
                {
                    key: value - compile_before[key]
                    for key, value in compilation_metrics().items()
                }
            )
            if counts.updates == 1 and row["compile/graphs"] == 0:
                raise RuntimeError("Scene block compilation did not run")
        return row

    with ExitStack() as stack:
        if config.use_historical:
            assert config.historical is not None
            stack.enter_context(use_historical_scorer(config.historical))
        if config.chunk_numeric:
            stack.enter_context(
                patch.object(
                    scene_policy,
                    "prepare_rows",
                    partial(scene_policy.prepare_rows, chunk_numeric=True),
                )
            )
        if compiled:
            cache = Path(
                stack.enter_context(TemporaryDirectory(prefix="scene-compile-"))
            )
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
                        "TRITON_CACHE_DIR": str(cache / "triton"),
                    },
                )
            )
            from torch._dynamo import config as dynamo

            stack.enter_context(dynamo.patch(fail_on_recompile_limit_hit=True))
            backend = "aot_eager" if config.settings.device == "cpu" else "inductor"
            stack.enter_context(compile_scene_blocks(backend))
        if config.implementation == "packed-keys":
            stack.enter_context(
                patch.object(scene_policy, "multiplicity_keys", pack_multiplicity_keys)
            )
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
    allocations = [
        int(row["memory/peak_allocated_cuda_bytes"])
        for row in rows
        if "memory/peak_allocated_cuda_bytes" in row
    ]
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
        "peak_allocated_cuda_bytes": max(allocations) if allocations else None,
    }


class WorkloadSummary(TypedDict):
    size: frontier.SizeLabel
    execution_rows: int
    minibatch_rows: int | None
    implementations: dict[str, TimingSummary]
    chunk_numeric_over_eager_by_block: dict[int, float]
    compiled_over_eager_by_block: dict[int, float]
    packed_keys_over_eager_by_block: dict[int, float]
    compile_break_even_updates_by_block: dict[int, float | None]


def summarize_workloads(
    readings: Sequence[tuple[Arm, list[UpdateRow]]],
) -> list[WorkloadSummary]:
    by_workload: dict[
        Workload, dict[tuple[Scorer, Implementation], list[UpdateRow]]
    ] = {}
    blocks: dict[Workload, dict[int, dict[str, list[UpdateRow]]]] = {}
    for arm, all_rows in readings:
        rows = all_rows[1:]
        if not rows:
            continue
        by_workload.setdefault(arm.workload, {}).setdefault(
            (arm.scorer, arm.implementation), []
        ).extend(rows)
        if arm.scorer == "scene":
            blocks.setdefault(arm.workload, {}).setdefault(arm.block, {})[
                arm.implementation
            ] = all_rows
    summaries: list[WorkloadSummary] = []
    for workload, arms in by_workload.items():
        size, execution_rows, minibatch_rows = workload
        prep_ratios: dict[int, float] = {}
        compile_ratios: dict[int, float] = {}
        attention_ratios: dict[int, float] = {}
        break_even: dict[int, float | None] = {}
        for block, implementations in blocks.get(workload, {}).items():
            eager = implementations.get("eager")
            if eager is None:
                continue
            eager_rate = timing_summary(eager[1:])["active_ms_per_row"]
            if (prep := implementations.get("chunk-numeric")) is not None:
                prep_ratios[block] = (
                    timing_summary(prep[1:])["active_ms_per_row"] / eager_rate
                )
            if (attention := implementations.get("packed-keys")) is not None:
                attention_ratios[block] = (
                    timing_summary(attention[1:])["active_ms_per_row"] / eager_rate
                )
            if (compiled := implementations.get("compiled")) is not None:
                warm = compiled[1:]
                compile_ratios[block] = (
                    timing_summary(warm)["active_ms_per_row"] / eager_rate
                )
                # A compiler-free warm sample is needed to estimate steady savings.
                steady = [row for row in warm if row["compile/seconds"] == 0]
                savings = (
                    (eager_rate - timing_summary(steady)["active_ms_per_row"])
                    * median(row["rows"] for row in eager[1:])
                    / 1000
                    if steady
                    else 0
                )
                break_even[block] = (
                    sum(row["compile/seconds"] for row in compiled) / savings
                    if savings > 0
                    else None
                )
        summaries.append(
            {
                "size": size,
                "execution_rows": execution_rows,
                "minibatch_rows": minibatch_rows,
                "implementations": {
                    f"{scorer}-{implementation}": timing_summary(rows)
                    for (scorer, implementation), rows in arms.items()
                },
                "chunk_numeric_over_eager_by_block": prep_ratios,
                "compiled_over_eager_by_block": compile_ratios,
                "packed_keys_over_eager_by_block": attention_ratios,
                "compile_break_even_updates_by_block": break_even,
            }
        )
    return summaries


def train_timing(config: TimingConfig) -> None:
    import torch

    alternate_gpu = config.compare_compile or config.compare_attention
    matched_timing = not (config.compare_preparation or alternate_gpu)
    hardware = probe_hardware()
    mode = "smoke"
    if config.device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        if not alternate_gpu and gpu.name != "NVIDIA L4":
            raise ValueError(f"this timing job needs an NVIDIA L4, found {gpu.name}")
        hardware["gpu_uuid"] = str(gpu.uuid)
        mode = "cuda" if alternate_gpu else "l4"
    readings: list[dict[str, object]] = []
    receipt: dict[str, object] = {
        "host": socket.gethostname(),
        "hardware": hardware,
        "source_commit": source_commit([__file__]),
        "historical_scene_commit": HISTORICAL_REVISION if matched_timing else None,
        "mode": mode,
        "compilation": "scene-block-update" if config.compare_compile else "eager",
        "readings": readings,
    }
    matched: dict[Scorer, list[UpdateRow]] = {arm: [] for arm in MATCHED}
    samples: list[tuple[Arm, list[UpdateRow]]] = []
    with (
        track(clocks=["readings"], config=config) as run,
        TemporaryDirectory(prefix="scene-pre-r14-") as historical,
    ):
        history = Path(historical) if matched_timing else None
        if history is not None:
            fetch_historical(history)
        out = run.out / "timing.json"
        for index, arm in enumerate(timing_arms(config), 1):
            result = measure_run(
                reading(config, arm, history), run_reading, seed=run.seed, timeout=900
            )
            # Each fresh process has its own warmup. The one-update CPU smoke
            # exercises receipt writing without supplying a warm timing point.
            warm = result["rows"][1:]
            samples.append((arm, result["rows"]))
            summary = timing_summary(warm) if warm else None
            readings.append(
                {
                    "scorer": arm.scorer,
                    "arm": arm.label,
                    "implementation": arm.implementation,
                    "block": arm.block,
                    "settings": result["recipe_settings"],
                    "seed": run.seed,
                    "rows": result["rows"],
                    "warm": summary,
                }
            )
            if arm.workload == (frontier.SMALL, 16, None):
                matched[arm.scorer].extend(warm)
            receipt["workloads"] = summarize_workloads(samples)
            out.write_text(json.dumps(receipt, indent=2) + "\n")
            metrics = (
                {"active_ms_per_row": summary["active_ms_per_row"]} if summary else {}
            )
            run.log({"arm": arm.label, **metrics}, readings=index)
        if config.device == "cuda" and matched_timing:
            summaries = {arm: timing_summary(rows) for arm, rows in matched.items()}
            control = summaries["v11"]["active_ms_per_row"]
            receipt["matched"] = summaries
            receipt["scene_over_v11"] = (
                summaries["scene"]["active_ms_per_row"] / control
            )
            out.write_text(json.dumps(receipt, indent=2) + "\n")
        if config.compare_compile:
            diagnostics = ()
        elif config.compare_attention:
            diagnostics = (
                tuple(
                    Arm("scene", 2, 64, size, 256, implementation=implementation)
                    for size in frontier.SIZES
                    for implementation in ("eager", "packed-keys")
                )
                if config.device == "cuda"
                else ()
            )
        elif config.compare_preparation:
            diagnostics = (
                (
                    Arm(
                        "scene",
                        2,
                        64,
                        frontier.LARGE,
                        256,
                        implementation="chunk-numeric",
                    ),
                )
                if config.device == "cuda"
                else ()
            )
        else:
            updates = 2 if config.device == "cuda" else 1
            diagnostics = (Arm("scene", updates, 16), Arm("v11", updates, 16))
        for arm in diagnostics:
            diagnostic = reading(config, arm, history).model_copy(
                update={
                    "trace_out": run.out / "profiles" / arm.label
                    if config.compare_attention
                    else run.out / "profiles"
                }
            )
            measure_run(diagnostic, run_reading, seed=run.seed, timeout=900)


def timing_job(
    revision: str,
    *,
    compare_preparation: bool = False,
    compare_compile: bool = False,
    compare_attention: bool = False,
) -> TrainingJob[TimingConfig]:
    config = TimingConfig(
        compare_preparation=compare_preparation,
        compare_compile=compare_compile,
        compare_attention=compare_attention,
    )
    name, seed = "timing", SEED
    check, hours, cap = PARITY_CHECK, 1, "1.50"
    if compare_compile:
        name, seed = "timing-compile", COMPILE_SEED
        check, hours, cap = COMPILE_CHECK, 2, "6.06"
    elif compare_attention:
        name, seed = "timing-attention", ATTENTION_SEED
        check, cap = ATTENTION_CHECK, "3.37"
    elif compare_preparation:
        name, seed = "timing-preparation", PREPARATION_SEED
    return TrainingJob(
        name=name,
        train=train,
        config=config,
        smoke=config.model_copy(update={"device": "cpu"}),
        seeds=(seed,),
        repo=str(frontier.ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts") + check,
        max_hours=hours,
        max_usd=Decimal(cap),
        max_attempts=1,
    )


def train(config: TimingConfig) -> None:
    # Local Etude attempts load the entry point with runpy. Resolve the child
    # config and function from their importable module for the timing workers.
    from experiments.tla_scene_timing import train_timing

    train_timing(config)
