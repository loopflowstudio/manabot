"""Exploratory Colab L4 aligned-head BF16 bench and equal-time screen.

Measures live-token jagged SDPA throughput, `behavior_log_ratio_*` drift, SDPA
kernel dispatch, fused CUDA Adam, wide packed `minibatch_rows`, and model width
on a two-slot Colab L4 (`<= $1`), then screens `epochs=1` vs `epochs=2` on the
winning aligned-head BF16 configuration (`<= $9` cumulative, `$0` `mini-r2`
eval) against retained `tla_learning_utilization/control@4090{1,2}` float32
checkpoints at equal updates and equal active training time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Aligned,
    CheckpointPlayer,
    CheckpointRef,
    Fraction,
    Seating,
    checkpoint_player,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import tla_learning_utilization as util, tla_trophies as trophies
from experiments.tla_frontier import learning, model
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, validate_training_model
from manabot.sim.registration import EvalPrecision
from manabot.training.learning import (
    IterationSchedule,
    Precision,
    recommended_training_precision,
)
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves, head_to_head

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


EVAL_PRECISION: EvalPrecision = "bf16"
HEURISTIC_VERSION = "native-v4"

BENCH_SEED = 40901
BENCH_UPDATES = 8
SCREEN_SEEDS: tuple[int, ...] = util.SEEDS
SCREEN_UPDATES = util.TARGET_UPDATES
SCHEDULE_STEPS = util.SCHEDULE_STEPS
CHECKPOINT_EVERY = util.CHECKPOINT_EVERY
H2H_UPDATES: tuple[int, ...] = util.H2H_UPDATES
EXTRA_PAIRS = util.EXTRA_PAIRS

HELD_OUT = "tla-bf16-held-out-32"
HELD_OUT_EXTRA = "tla-bf16-held-out-extra-128"
HALF_TRAINING = "tla-bf16-half-training-32"
HALF_TRAINING_SEATINGS = tuple(f"BF16 half-training deal {i + 1}" for i in range(32))
VS_CONTROL_UPDATES = "tla-bf16-vs-control-updates-32"
VS_CONTROL_UPDATES_EXTRA = "tla-bf16-vs-control-updates-extra-128"
VS_CONTROL_UPDATES_SEATINGS = tuple(
    f"BF16 vs control equal-updates deal {i + 1}" for i in range(32)
)
VS_CONTROL_UPDATES_EXTRA_SEATINGS = tuple(
    f"BF16 vs control equal-updates deal {i + 1}" for i in EXTRA_PAIRS
)
VS_CONTROL_TIME = "tla-bf16-vs-control-time-32"
VS_CONTROL_TIME_EXTRA = "tla-bf16-vs-control-time-extra-128"
VS_CONTROL_TIME_SEATINGS = tuple(
    f"BF16 vs control equal-time deal {i + 1}" for i in range(32)
)
VS_CONTROL_TIME_EXTRA_SEATINGS = tuple(
    f"BF16 vs control equal-time deal {i + 1}" for i in EXTRA_PAIRS
)
EP2_VS_EP1_UPDATES = "tla-bf16-ep2-vs-ep1-updates-32"
EP2_VS_EP1_UPDATES_EXTRA = "tla-bf16-ep2-vs-ep1-updates-extra-128"
EP2_VS_EP1_UPDATES_SEATINGS = tuple(
    f"BF16 ep2 vs ep1 equal-updates deal {i + 1}" for i in range(32)
)
EP2_VS_EP1_UPDATES_EXTRA_SEATINGS = tuple(
    f"BF16 ep2 vs ep1 equal-updates deal {i + 1}" for i in EXTRA_PAIRS
)
EP2_VS_EP1_TIME = "tla-bf16-ep2-vs-ep1-time-32"
EP2_VS_EP1_TIME_EXTRA = "tla-bf16-ep2-vs-ep1-time-extra-128"
EP2_VS_EP1_TIME_SEATINGS = tuple(
    f"BF16 ep2 vs ep1 equal-time deal {i + 1}" for i in range(32)
)
EP2_VS_EP1_TIME_EXTRA_SEATINGS = tuple(
    f"BF16 ep2 vs ep1 equal-time deal {i + 1}" for i in EXTRA_PAIRS
)


@dataclass(frozen=True)
class RetainedControl:
    seed: int
    update: int
    training_seconds: float
    sha256: str
    size_bytes: int

    @property
    def file(self) -> str:
        return f"out/policies/{self.update:08d}-raw.safetensors"

    @property
    def uri(self) -> str:
        return (
            f"r2://manabot/jobs/tla_learning_utilization/"
            f"control@{self.seed}/{self.file}"
        )

    def ref(self) -> CheckpointRef:
        return CheckpointRef(
            name=self.file,
            artifact=ArtifactRef(
                uri=self.uri,
                sha256=self.sha256,
                size_bytes=self.size_bytes,
            ),
            at={
                "updates": float(self.update),
                "training_seconds": self.training_seconds,
            },
            experiment="tla_learning_utilization",
            job="control",
            seed=self.seed,
            role="policy",
        )

    def player(self) -> CheckpointPlayer:
        return checkpoint_player(self.ref())


# Retained float32 w160l8 control checkpoints from `tla_learning_utilization`.
RETAINED_CONTROLS: dict[int, tuple[RetainedControl, ...]] = {
    40901: (
        RetainedControl(
            40901,
            100,
            9482.469,
            "df7a33ec8f9fa5d9817beff955ecf7681e01618f24e79f51d25e7c66008c3573",
            33_997_178,
        ),
        RetainedControl(
            40901,
            200,
            18464.329,
            "aa1a2c959b86301086b8429bc503a836e6b6d69a0517363568133e3007b04334",
            33_997_178,
        ),
        RetainedControl(
            40901,
            300,
            27629.106,
            "c63f863c42b4548f298335a647bcc76be59bc4342cf4a6b2722f3da5473a24a9",
            33_997_178,
        ),
        RetainedControl(
            40901,
            400,
            37783.204,
            "ad0d3d2b1bbf6305c7f343aeb1edfef45d1721505f60f91ed109f22c0be48d7d",
            33_997_178,
        ),
    ),
    40902: (
        RetainedControl(
            40902,
            100,
            9638.218,
            "bd6a75cadf2247ed2e29aa6f431bc7ecfc1e9e9271363777e3403bf92bd70e23",
            33_997_178,
        ),
        RetainedControl(
            40902,
            200,
            18436.240,
            "60a7a9ed891d43a763bedfa63844a36db7274b61e195484c8a227b6fd4cc54e9",
            33_997_178,
        ),
        RetainedControl(
            40902,
            300,
            27008.106,
            "63819343fa9cd30050acdd75e501655d00cc897baef6da63c6c018076e8efb24",
            33_997_178,
        ),
        RetainedControl(
            40902,
            400,
            35882.972,
            "1ab592e33e099fc829c3e5c3c6e60e9dddc1931d967f79c4e3c3cfbf787b5c65",
            33_997_178,
        ),
    ),
}


@dataclass(frozen=True)
class BenchArm:
    label: str
    hidden_dim: int
    num_attention_heads: int
    attention_feedforward_dim: int | None = None
    precision: Precision | None = None
    fused_adam: bool = False
    compile_forward: bool = False
    minibatch_rows: int | None = None
    validate_alignment: bool = True


# Pinned FFN=1280 on 5x32 keeps parameter count identical to incumbent 8x20
# (6,030,440 params); larger widths keep their derived FFN and are labeled as
# larger models.
BENCH_ARMS: dict[str, BenchArm] = {
    "f32-8x20": BenchArm(
        "Bench f32 8x20 (incumbent)",
        hidden_dim=160,
        num_attention_heads=8,
        precision="float32",
        validate_alignment=False,
    ),
    "bf16-8x20": BenchArm(
        "Bench bf16 8x20 (unaligned)",
        hidden_dim=160,
        num_attention_heads=8,
        precision="bf16",
        validate_alignment=False,
    ),
    "bf16-5x32": BenchArm(
        "Bench bf16 5x32 (aligned, ffn=1280)",
        hidden_dim=160,
        num_attention_heads=5,
        attention_feedforward_dim=1280,
    ),
    "bf16-5x32-fused": BenchArm(
        "Bench bf16 5x32 + fused Adam",
        hidden_dim=160,
        num_attention_heads=5,
        attention_feedforward_dim=1280,
        fused_adam=True,
    ),
    "bf16-5x32-compiled": BenchArm(
        "Bench bf16 5x32 + fused + compile",
        hidden_dim=160,
        num_attention_heads=5,
        attention_feedforward_dim=1280,
        fused_adam=True,
        compile_forward=True,
    ),
    "bf16-5x32-mb256": BenchArm(
        "Bench bf16 5x32 + fused + mb256",
        hidden_dim=160,
        num_attention_heads=5,
        attention_feedforward_dim=1280,
        fused_adam=True,
        minibatch_rows=256,
    ),
    "bf16-5x32-mb512": BenchArm(
        "Bench bf16 5x32 + fused + mb512",
        hidden_dim=160,
        num_attention_heads=5,
        attention_feedforward_dim=1280,
        fused_adam=True,
        minibatch_rows=512,
    ),
    "bf16-w192": BenchArm(
        "Bench bf16 w192 (8x24) + fused + mb256",
        hidden_dim=192,
        num_attention_heads=8,
        fused_adam=True,
        minibatch_rows=256,
    ),
    "bf16-w256": BenchArm(
        "Bench bf16 w256 (8x32) + fused + mb256",
        hidden_dim=256,
        num_attention_heads=8,
        fused_adam=True,
        minibatch_rows=256,
    ),
    "bf16-w384": BenchArm(
        "Bench bf16 w384 (8x48) + fused + mb256",
        hidden_dim=384,
        num_attention_heads=8,
        fused_adam=True,
        minibatch_rows=256,
    ),
}

DEFAULT_SCREEN_ARM = "bf16-5x32-mb256"
SCREEN_ARMS: dict[str, tuple[str, int]] = {
    "screen-ep1": ("Screen aligned bf16 (1 epoch)", 1),
    "screen-ep2": ("Screen aligned bf16 (2 epochs)", 2),
}


class Config(util.Config):
    hidden_dim: int = 160
    num_attention_heads: int = 5
    attention_feedforward_dim: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    precision: Precision | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    fused_adam: bool = Field(default=False, exclude_if=lambda value: not value)
    compile_forward: bool = Field(default=False, exclude_if=lambda value: not value)
    minibatch_rows: int | None = Field(
        default=None, ge=1, strict=True, exclude_if=lambda value: value is None
    )
    record_sdpa_receipt: bool = Field(default=False, exclude_if=lambda value: not value)
    validate_alignment: bool = Field(default=True, exclude_if=lambda value: value)


def model_config(config: Config) -> ModelConfig:
    candidate = model("w160l8").model_copy(
        update={
            "hidden_dim": config.hidden_dim,
            "num_attention_heads": config.num_attention_heads,
            "attention_feedforward_dim": config.attention_feedforward_dim,
            "focus_film": True,
            "stream_norm": True,
        }
    )
    if config.validate_alignment:
        validate_training_model(candidate)
    return candidate


def settings(config: Config) -> "SelfPlay":
    base = trophies.settings(config)
    resolved_model = model_config(config)
    if config.device == "cpu":
        resolved_precision: Precision = "float32"
    elif config.precision is not None:
        resolved_precision = config.precision
    else:
        resolved_precision = recommended_training_precision(
            config.device, resolved_model, backend="torch"
        )
    return base.model_copy(
        update={
            "workers": config.workers,
            "precision": resolved_precision,
            "model": resolved_model,
            "learning": learning("w64").model_copy(
                update={
                    "advantage_quantile": config.advantage_quantile,
                    "min_advantage": config.min_advantage,
                    "epochs": config.epochs,
                    "minibatch_rows": config.minibatch_rows,
                    "tau_scale": config.tau_scale,
                    "iteration_schedule": IterationSchedule(
                        steps=config.schedule_steps,
                        reference_steps=10_000,
                    ),
                }
            ),
        }
    )


def _assert_5x32_matches_8x20_params(space: Any, candidate: ModelConfig) -> None:
    """Confirm pinned 5x32 (ffn=1280) matches incumbent 8x20 parameter count."""
    from manabot.backends.torch.policy import ActorCritic

    incumbent = candidate.model_copy(
        update={"num_attention_heads": 8, "attention_feedforward_dim": None}
    )
    actual = sum(p.numel() for p in ActorCritic(space, candidate).parameters())
    expected = sum(p.numel() for p in ActorCritic(space, incumbent).parameters())
    if actual != expected:
        raise AssertionError(
            f"5x32 parameter count ({actual}) differs from incumbent 8x20 ({expected})"
        )


def _bind_compiled_forward(agent: Any, *, device: str) -> None:
    """Bench-only wrapper compiling the post-guard body of `forward_distribution`.

    Bound on `agent`'s instance dict so `named_parameters()`, `state_dict()`,
    checkpoint export, and `deepcopy(ema)` remain untouched.
    """
    import torch

    original_body = agent._forward_distribution_body
    backend = "inductor" if device == "cuda" else "eager"
    compiled_body = torch.compile(original_body, backend=backend, dynamic=True)

    class _CompiledBody:
        def __call__(self, obs: Any, programs: Any) -> Any:
            return compiled_body(obs, programs)

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            # EMA copies keep the uncompiled bound method on the cloned module.
            return None

    agent.__dict__["_forward_distribution_body"] = _CompiledBody()


def _attach_sdpa_receipt(
    agent: Any,
    *,
    out: Path,
    config: Config,
    resolved_precision: Precision,
    live_tokens: bool,
    bucketed_shapes: bool,
    target_call: int,
) -> None:
    """Profile one grad-enabled forward and write the dispatched attention ops."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    original_forward = agent.forward_distribution
    state = {"calls": 0, "done": False}
    param_count = sum(p.numel() for p in agent.parameters())

    class _ReceiptForward:
        def __call__(self, obs: Any) -> Any:
            if state["done"] or not torch.is_grad_enabled():
                return original_forward(obs)
            state["calls"] += 1
            if state["calls"] < target_call:
                return original_forward(obs)
            state["done"] = True
            activities = [ProfilerActivity.CPU]
            if config.device == "cuda" and torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)
            with profile(activities=activities) as prof:
                result = original_forward(obs)
            ops: dict[str, int] = {}
            for event in prof.key_averages():
                key = event.key
                lower = key.lower()
                if any(
                    token in lower
                    for token in ("attention", "sdpa", "flash", "efficient")
                ):
                    ops[key] = ops.get(key, 0) + int(event.count)
            receipt = {
                "device": config.device,
                "precision": resolved_precision,
                "live_tokens": live_tokens,
                "bucketed_shapes": bucketed_shapes,
                "hidden_dim": config.hidden_dim,
                "num_attention_heads": config.num_attention_heads,
                "head_dim": config.hidden_dim // config.num_attention_heads,
                "attention_feedforward_dim": config.attention_feedforward_dim,
                "parameter_count": param_count,
                "fused_adam": config.fused_adam,
                "compile_forward": config.compile_forward,
                "minibatch_rows": config.minibatch_rows,
                "attention_ops": dict(sorted(ops.items())),
            }
            out.mkdir(parents=True, exist_ok=True)
            (out / "sdpa_receipt.json").write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            )
            return result

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            return None

    agent.__dict__["forward_distribution"] = _ReceiptForward()


class _BenchRuntime:
    """Delegates to Torch runtime while wiring bench-only fused Adam, compile, and receipt."""

    def __init__(
        self,
        base: Any,
        *,
        config: Config,
        resolved_precision: Precision,
        live_tokens: bool,
        bucketed_shapes: bool,
        out: Path,
    ) -> None:
        self._base = base
        self._config = config
        self._resolved_precision = resolved_precision
        self._live_tokens = live_tokens
        self._bucketed_shapes = bucketed_shapes
        self._out = out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def create_learner(
        self,
        agent: Any,
        device: str,
        *,
        minibatch_rows: int,
        precision: Precision = "float32",
        execution_rows: int | None = None,
        bootstrap_rows: int | None = None,
    ) -> Any:
        learner = self._base.create_learner(
            agent,
            device,
            minibatch_rows=minibatch_rows,
            precision=precision,
            execution_rows=execution_rows,
            bootstrap_rows=bootstrap_rows,
            fused_adam=self._config.fused_adam,
        )
        if self._config.compile_forward:
            _bind_compiled_forward(learner.agent, device=device)
        if self._config.record_sdpa_receipt:
            target_call = (
                2 if self._config.compile_forward and self._config.updates > 1 else 1
            )
            _attach_sdpa_receipt(
                learner.agent,
                out=self._out,
                config=self._config,
                resolved_precision=self._resolved_precision,
                live_tokens=self._live_tokens,
                bucketed_shapes=self._bucketed_shapes,
                target_call=target_call,
            )
        return learner


class _BenchBackend:
    """Thin TorchBackend wrapper for bench-only instrumentation."""

    def __init__(self, base: Any, runtime: _BenchRuntime) -> None:
        self._base = base
        self.runtime = runtime

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def train(config: Config) -> None:
    from manabot.backends import resolve
    from manabot.env.observation import ObservationSpace
    from manabot.training.loops.self_play import CLOCKS, collection_layout, self_play

    torch_backend = resolve("torch")
    resolved = settings(config)
    if config.hidden_dim == 160 and config.num_attention_heads == 5:
        _assert_5x32_matches_8x20_params(
            ObservationSpace(resolved.observation), resolved.model
        )
    with track(clocks=CLOCKS, config=config) as run:
        backend: Any = torch_backend
        if config.fused_adam or config.compile_forward or config.record_sdpa_receipt:
            layout = collection_layout(resolved, "torch")
            assert layout is not None
            runtime = _BenchRuntime(
                torch_backend.runtime,
                config=config,
                resolved_precision=resolved.precision,
                live_tokens=layout.attention == "live_tokens",
                bucketed_shapes=layout.bucketed_shapes,
                out=run.out,
            )
            backend = _BenchBackend(torch_backend, runtime)
        self_play(resolved, run, updates=config.updates, backend=backend)


def _bench_job(
    name: str,
    arm: BenchArm,
    *,
    revision: str | None,
    updates: int,
    hours: float,
    usd_per_run: float,
    threads: int,
    workers: Literal[1, 2, 4],
    streams: int,
    rows: int,
) -> TrainingJob:
    return TrainingJob(
        name=name,
        train=train,
        config=Config(
            updates=updates,
            schedule_steps=SCHEDULE_STEPS,
            hidden_dim=arm.hidden_dim,
            num_attention_heads=arm.num_attention_heads,
            attention_feedforward_dim=arm.attention_feedforward_dim,
            precision=arm.precision,
            fused_adam=arm.fused_adam,
            compile_forward=arm.compile_forward,
            minibatch_rows=arm.minibatch_rows,
            record_sdpa_receipt=True,
            validate_alignment=arm.validate_alignment,
            threads=threads,
            workers=workers,
            streams=streams,
            rows=rows,
            checkpoint_every=updates,
        ),
        smoke=Config(
            updates=1,
            schedule_steps=SCHEDULE_STEPS,
            hidden_dim=arm.hidden_dim,
            num_attention_heads=arm.num_attention_heads,
            attention_feedforward_dim=arm.attention_feedforward_dim,
            precision=arm.precision,
            fused_adam=arm.fused_adam,
            compile_forward=arm.compile_forward,
            minibatch_rows=arm.minibatch_rows,
            record_sdpa_receipt=True,
            validate_alignment=arm.validate_alignment,
            device="cpu",
            threads=1,
            streams=2,
            rows=64,
            checkpoint_every=1,
        ),
        environment=tuple(
            Variable(name=var, value=str(threads))
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        seeds=(BENCH_SEED,),
        repo=str(trophies.ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts"),
        inputs=(trophies.corpus_input(),),
        extras=("artifacts",),
        max_hours=hours,
        max_usd=Decimal(str(usd_per_run)),
        max_attempts=1,
    )


def training_jobs(
    revision: str | None = None,
    stage: Literal["all", "bench", "screen"] = "all",
    screen_arm: str = DEFAULT_SCREEN_ARM,
    bench_updates: int = BENCH_UPDATES,
    screen_updates: int = SCREEN_UPDATES,
    schedule_steps: int = SCHEDULE_STEPS,
    bench_hours: float = 1.0,
    bench_usd_per_run: float = 0.15,
    screen_hours: float = 20.0,
    screen_usd_per_run: float = 2.10,
    attempts: int = 4,
    threads: int = 2,
    workers: Literal[1, 2, 4] = 4,
    streams: int = 256,
    rows: int = 512,
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> list[TrainingJob]:
    if screen_arm not in BENCH_ARMS:
        raise ValueError(
            f"unknown screen_arm {screen_arm!r}; choose from {sorted(BENCH_ARMS)}"
        )
    jobs: list[TrainingJob] = []
    if stage in ("all", "bench"):
        jobs.extend(
            _bench_job(
                name,
                arm,
                revision=revision,
                updates=bench_updates,
                hours=bench_hours,
                usd_per_run=bench_usd_per_run,
                threads=threads,
                workers=workers,
                streams=streams,
                rows=rows,
            )
            for name, arm in BENCH_ARMS.items()
        )
    if stage in ("all", "screen"):
        chosen = BENCH_ARMS[screen_arm]
        for name, (_, epochs) in SCREEN_ARMS.items():
            jobs.append(
                TrainingJob(
                    name=name,
                    train=train,
                    config=Config(
                        updates=screen_updates,
                        schedule_steps=schedule_steps,
                        hidden_dim=chosen.hidden_dim,
                        num_attention_heads=chosen.num_attention_heads,
                        attention_feedforward_dim=chosen.attention_feedforward_dim,
                        precision=chosen.precision,
                        fused_adam=chosen.fused_adam,
                        compile_forward=False,
                        minibatch_rows=chosen.minibatch_rows,
                        epochs=epochs,
                        validate_alignment=chosen.validate_alignment,
                        threads=threads,
                        workers=workers,
                        streams=streams,
                        rows=rows,
                        checkpoint_every=checkpoint_every,
                    ),
                    smoke=Config(
                        updates=1,
                        schedule_steps=schedule_steps,
                        hidden_dim=chosen.hidden_dim,
                        num_attention_heads=chosen.num_attention_heads,
                        attention_feedforward_dim=chosen.attention_feedforward_dim,
                        precision=chosen.precision,
                        fused_adam=chosen.fused_adam,
                        compile_forward=False,
                        minibatch_rows=chosen.minibatch_rows,
                        epochs=epochs,
                        validate_alignment=chosen.validate_alignment,
                        device="cpu",
                        threads=1,
                        streams=2,
                        rows=64,
                        checkpoint_every=1,
                    ),
                    environment=tuple(
                        Variable(name=var, value=str(threads))
                        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                    ),
                    seeds=SCREEN_SEEDS,
                    repo=str(trophies.ROOT),
                    revision=revision,
                    setup=machine_setup(" --extra artifacts"),
                    inputs=(trophies.corpus_input(),),
                    extras=("artifacts",),
                    max_hours=screen_hours,
                    max_usd=Decimal(str(screen_usd_per_run)),
                    max_attempts=attempts,
                )
            )
    return jobs


def _extra_seatings(
    template: Seating,
    names: tuple[str, ...],
    *,
    games: int,
    one_seed: bool,
    opponent: Aligned | CheckpointPlayer | None = None,
    tags: tuple[str, ...] = (),
) -> tuple[Seating, ...]:
    return tuple(
        template.model_copy(
            update={
                "name": label,
                "config": trophies.held_out_deal(i, EVAL_PRECISION),
                "games": games,
                "tags": tags,
                **({"seeds": "one"} if one_seed else {}),
                **(
                    {}
                    if opponent is None
                    else {"players": (template.players[0], opponent)}
                ),
            }
        )
        for i, label in zip(EXTRA_PAIRS, names, strict=True)
    )


def _nearest_control(
    target_seconds: float,
    controls: Sequence[RetainedControl],
) -> RetainedControl | None:
    if not controls:
        return None
    if max(c.training_seconds for c in controls) < target_seconds * 0.5:
        return None
    return min(
        controls,
        key=lambda c: (abs(c.training_seconds - target_seconds), c.training_seconds),
    )


def screen_arm_evaluations(
    runs: Sequence[TrainingRunSummary],
    arm: str,
    ep1_runs: Sequence[TrainingRunSummary],
) -> list[EvalJob]:
    held_out = trophies.held_out_jobs(
        runs, precision=EVAL_PRECISION, heuristic_version=HEURISTIC_VERSION
    )
    if not held_out:
        return []
    (shared,) = held_out
    benchmark = shared.tournament
    env = benchmark.environment.model_copy(
        update={"config": {**benchmark.environment.config, "cards": True}}
    )

    def against(
        name: str,
        checkpoints: Sequence[CheckpointRecord],
        seating_names: tuple[str, ...] | None = None,
        opponent: Fraction | Aligned | CheckpointPlayer | None = None,
        opponent_seeds: int = 1,
        one_seed: bool = False,
        base: tuple[Seating, ...] = benchmark.seatings,
        tags: tuple[str, ...] = (),
    ) -> EvalJob:
        names = seating_names or tuple(s.name for s in base)
        seatings = tuple(
            seating.model_copy(
                update={
                    "name": label,
                    "games": 1 if one_seed else seating.games * opponent_seeds,
                    "tags": tags,
                    **({"seeds": "one"} if one_seed else {}),
                    **(
                        {}
                        if opponent is None
                        else {"players": (seating.players[0], opponent)}
                    ),
                }
            )
            for seating, label in zip(base, names, strict=True)
        )
        return shared.model_copy(
            update={
                "name": name,
                "tournament": benchmark.model_copy(
                    update={
                        "name": name,
                        "environment": env,
                        "seatings": seatings,
                        "rollups": CARD_ROLLUPS,
                    }
                ),
                "checkpoints": checkpoints,
            }
        )

    half = Fraction(clock="updates", value=0.5, trained=True)
    half_eligible = [
        c for c in shared.checkpoints if c.at.get("updates", 0) in H2H_UPDATES
    ]
    jobs = [against(f"{HELD_OUT}-{arm}", shared.checkpoints)]
    if half_eligible:
        jobs.append(
            against(
                f"{HALF_TRAINING}-{arm}",
                half_eligible,
                HALF_TRAINING_SEATINGS,
                half,
            )
        )

    endpoint = [c for c in shared.checkpoints if c.at.get("updates") == SCREEN_UPDATES]
    if endpoint:
        extra_heur = _extra_seatings(
            benchmark.seatings[0],
            tuple(f"Held-out pair {i + 1}" for i in EXTRA_PAIRS),
            games=benchmark.seatings[0].games,
            one_seed=False,
            tags=(f"{HELD_OUT_EXTRA}-{arm}",),
        )
        jobs.append(
            shared.model_copy(
                update={
                    "name": f"{HELD_OUT_EXTRA}-{arm}-u{SCREEN_UPDATES}",
                    "tournament": benchmark.model_copy(
                        update={
                            "name": f"{HELD_OUT_EXTRA}-{arm}-u{SCREEN_UPDATES}",
                            "environment": env,
                            "seatings": extra_heur,
                            "rollups": CARD_ROLLUPS,
                        }
                    ),
                    "checkpoints": endpoint,
                }
            )
        )

    # Against retained float32 control (equal updates + equal training_seconds).
    for run in runs:
        controls = RETAINED_CONTROLS.get(run.seed, ())
        if not controls:
            continue
        control_by_update = {c.update: c for c in controls}
        for ckpt in run.checkpoints:
            update = int(ckpt.at.get("updates", 0))
            if update not in H2H_UPDATES or update not in control_by_update:
                continue
            ctrl = control_by_update[update]
            jobs.append(
                against(
                    f"{VS_CONTROL_UPDATES}-{arm}-s{run.seed}-u{update}",
                    (ckpt,),
                    VS_CONTROL_UPDATES_SEATINGS,
                    ctrl.player(),
                    one_seed=True,
                )
            )
            if update == SCREEN_UPDATES:
                extra_h2h = _extra_seatings(
                    benchmark.seatings[0],
                    VS_CONTROL_UPDATES_EXTRA_SEATINGS,
                    games=1,
                    one_seed=True,
                    opponent=ctrl.player(),
                )
                jobs.append(
                    shared.model_copy(
                        update={
                            "name": f"{VS_CONTROL_UPDATES_EXTRA}-{arm}-s{run.seed}-u{update}",
                            "tournament": benchmark.model_copy(
                                update={
                                    "name": f"{VS_CONTROL_UPDATES_EXTRA}-{arm}-s{run.seed}-u{update}",
                                    "environment": env,
                                    "seatings": extra_h2h,
                                    "rollups": CARD_ROLLUPS,
                                }
                            ),
                            "checkpoints": (ckpt,),
                        }
                    )
                )

        treated_ckpts = list(run.checkpoints)
        seen_time_pairs: set[tuple[int, int]] = set()
        matched_time: list[tuple[int, CheckpointRecord, RetainedControl]] = []
        for ctrl in controls:
            partner = util.equal_time_partner(
                ctrl.training_seconds, treated_ckpts, run.ended
            )
            if partner is None:
                continue
            pair_key = (int(partner.at["updates"]), ctrl.update)
            if pair_key in seen_time_pairs:
                continue
            seen_time_pairs.add(pair_key)
            matched_time.append((ctrl.update, partner, ctrl))
        # If the aligned bf16 run finishes u400 faster than control@u400, match
        # its final checkpoint against the nearest retained control milestone.
        final_ckpts = [
            c
            for c in treated_ckpts
            if c.at.get("updates") == SCREEN_UPDATES and "training_seconds" in c.at
        ]
        if final_ckpts:
            final_ckpt = final_ckpts[-1]
            nearest = _nearest_control(
                float(final_ckpt.at["training_seconds"]), controls
            )
            if nearest is not None:
                pair_key = (SCREEN_UPDATES, nearest.update)
                if pair_key not in seen_time_pairs:
                    seen_time_pairs.add(pair_key)
                    matched_time.append((nearest.update, final_ckpt, nearest))
        matched_time.sort(key=lambda item: (item[0], int(item[1].at["updates"])))
        for ctrl_update, partner, ctrl in matched_time:
            jobs.append(
                against(
                    f"{VS_CONTROL_TIME}-{arm}-s{run.seed}-u{int(partner.at['updates'])}-c{ctrl_update}",
                    (partner,),
                    VS_CONTROL_TIME_SEATINGS,
                    ctrl.player(),
                    one_seed=True,
                )
            )
        if matched_time and run.ended:
            ctrl_update, partner, ctrl = matched_time[-1]
            extra_time = _extra_seatings(
                benchmark.seatings[0],
                VS_CONTROL_TIME_EXTRA_SEATINGS,
                games=1,
                one_seed=True,
                opponent=ctrl.player(),
            )
            jobs.append(
                shared.model_copy(
                    update={
                        "name": f"{VS_CONTROL_TIME_EXTRA}-{arm}-s{run.seed}-u{int(partner.at['updates'])}-c{ctrl_update}",
                        "tournament": benchmark.model_copy(
                            update={
                                "name": f"{VS_CONTROL_TIME_EXTRA}-{arm}-s{run.seed}-u{int(partner.at['updates'])}-c{ctrl_update}",
                                "environment": env,
                                "seatings": extra_time,
                                "rollups": CARD_ROLLUPS,
                            }
                        ),
                        "checkpoints": (partner,),
                    }
                )
            )

    # Head-to-head: screen-ep2 vs screen-ep1 at equal updates and equal time.
    ep1_seeds = len({run.seed for run in ep1_runs})
    if arm == "screen-ep2" and ep1_seeds:
        compared = [
            c for c in shared.checkpoints if c.at.get("updates", 0) in H2H_UPDATES
        ]
        if compared:
            jobs.append(
                against(
                    f"{EP2_VS_EP1_UPDATES}-{arm}",
                    compared,
                    EP2_VS_EP1_UPDATES_SEATINGS,
                    Aligned(clock="updates", job="screen-ep1"),
                    opponent_seeds=ep1_seeds,
                )
            )
        if endpoint:
            extra_ep = _extra_seatings(
                benchmark.seatings[0],
                EP2_VS_EP1_UPDATES_EXTRA_SEATINGS,
                games=benchmark.seatings[0].games * ep1_seeds,
                one_seed=False,
                opponent=Aligned(clock="updates", job="screen-ep1"),
            )
            jobs.append(
                shared.model_copy(
                    update={
                        "name": f"{EP2_VS_EP1_UPDATES_EXTRA}-{arm}-u{SCREEN_UPDATES}",
                        "tournament": benchmark.model_copy(
                            update={
                                "name": f"{EP2_VS_EP1_UPDATES_EXTRA}-{arm}-u{SCREEN_UPDATES}",
                                "environment": env,
                                "seatings": extra_ep,
                                "rollups": CARD_ROLLUPS,
                            }
                        ),
                        "checkpoints": endpoint,
                    }
                )
            )
        ep1_by_seed = {run.seed: run for run in ep1_runs}
        for run in runs:
            ep1_run = ep1_by_seed.get(run.seed)
            if ep1_run is None:
                continue
            ep1_milestones = sorted(
                (
                    c
                    for c in ep1_run.checkpoints
                    if c.at.get("updates", 0) in H2H_UPDATES
                    and "training_seconds" in c.at
                ),
                key=lambda c: c.at["updates"],
            )
            matched_ep: list[tuple[int, CheckpointRecord, CheckpointRecord]] = []
            seen_ep: set[tuple[int, int]] = set()
            for ep1_ckpt in ep1_milestones:
                ep1_update = int(ep1_ckpt.at["updates"])
                partner = util.equal_time_partner(
                    float(ep1_ckpt.at["training_seconds"]),
                    list(run.checkpoints),
                    run.ended,
                )
                if partner is None:
                    continue
                pair_key = (int(partner.at["updates"]), ep1_update)
                if pair_key in seen_ep:
                    continue
                seen_ep.add(pair_key)
                matched_ep.append((ep1_update, partner, ep1_ckpt))
                jobs.append(
                    against(
                        f"{EP2_VS_EP1_TIME}-s{run.seed}-u{int(partner.at['updates'])}-e{ep1_update}",
                        (partner,),
                        EP2_VS_EP1_TIME_SEATINGS,
                        checkpoint_player(ep1_ckpt.ref),
                        one_seed=True,
                    )
                )
            if matched_ep and ep1_run.ended:
                ep1_update, partner, ep1_ckpt = matched_ep[-1]
                extra_ep_time = _extra_seatings(
                    benchmark.seatings[0],
                    EP2_VS_EP1_TIME_EXTRA_SEATINGS,
                    games=1,
                    one_seed=True,
                    opponent=checkpoint_player(ep1_ckpt.ref),
                )
                jobs.append(
                    shared.model_copy(
                        update={
                            "name": f"{EP2_VS_EP1_TIME_EXTRA}-s{run.seed}-u{int(partner.at['updates'])}-e{ep1_update}",
                            "tournament": benchmark.model_copy(
                                update={
                                    "name": f"{EP2_VS_EP1_TIME_EXTRA}-s{run.seed}-u{int(partner.at['updates'])}-e{ep1_update}",
                                    "environment": env,
                                    "seatings": extra_ep_time,
                                    "rollups": CARD_ROLLUPS,
                                }
                            ),
                            "checkpoints": (partner,),
                        }
                    )
                )

    return jobs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Screen-only evaluations; bench arms produce throughput/health telemetry only."""
    ep1_runs = [run for run in state.runs if run.launch == "screen-ep1"]
    return [
        job
        for arm in SCREEN_ARMS
        for job in screen_arm_evaluations(
            [run for run in state.runs if run.launch == arm],
            arm,
            ep1_runs,
        )
    ]


def report() -> Report:
    held_out = tuple(
        selection
        for arm in SCREEN_ARMS
        for selection in (
            Matches(tournament=f"{HELD_OUT}-{arm}"),
            Matches(tag=f"{HELD_OUT_EXTRA}-{arm}"),
        )
    )
    labels = {
        **{name: arm.label for name, arm in BENCH_ARMS.items()},
        **{name: label for name, (label, _) in SCREEN_ARMS.items()},
    }
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(title="Score against the heuristic", matches=held_out),
            head_to_head("Against itself at half its updates", HALF_TRAINING_SEATINGS),
            head_to_head(
                "Against retained float32 control at equal updates",
                (*VS_CONTROL_UPDATES_SEATINGS, *VS_CONTROL_UPDATES_EXTRA_SEATINGS),
            ),
            head_to_head(
                "Against retained float32 control at equal training time",
                (*VS_CONTROL_TIME_SEATINGS, *VS_CONTROL_TIME_EXTRA_SEATINGS),
            ),
            head_to_head(
                "Two epochs vs one epoch at equal updates",
                (*EP2_VS_EP1_UPDATES_SEATINGS, *EP2_VS_EP1_UPDATES_EXTRA_SEATINGS),
            ),
            head_to_head(
                "Two epochs vs one epoch at equal training time",
                (*EP2_VS_EP1_TIME_SEATINGS, *EP2_VS_EP1_TIME_EXTRA_SEATINGS),
            ),
            *behaviour_curves(matches=held_out),
        ),
        baseline="screen-ep1",
        labels=labels,
        perf=PERF,
        ml=ML,
    )
