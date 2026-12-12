"""Small-model Scene ExIt vs pure-RL on closed-deck TLA trophy self-play.

Design and run a four-stage trial on a compact `w160l8-p4` RMSNorm+SwiGLU
Transformer Scene policy (5.78M params, 5x32 BF16-aligned heads, `ema=0.99`
with warmup):

1. `anchor`: Train two independent warm `u400` anchors (`81001`, `81002`)
   packed on one Colab host (`colab-g4-s8` preferred, `colab-l4-4x-s2`
   fallback), exporting raw, EMA, and learner milestones.
2. `probe`: Measure throughput (labels/s, updates/hr, phase breakdown, RSS,
   VRAM, GPU util) on Colab (`colab-g4-s8` / `colab-l4-4x-s2`) across stream
   counts (`64/128/192/256`) and rollout mana (`auto` vs `manual`).
3. `train`: Run 6 active hours of matched equal-wall-time and equal-dollar
   training across 3 arms (`pure-rl`, `exit-hybrid`, `exit-pure`) x 2 seeds
   packed onto Colab, saving hourly active-time milestones (`1h..6h`).
4. `evaluate`: Score `0h..6h` curves vs `native-v4` and `2h/4h/6h` direct
   head-to-head on held-out closed-deck TLA deals (64 deals/pair; 128 deals
   at the 6h endpoint).

Execution of Stages 2-3 requires sibling task `15c5b2` (Scene search parity)
and the ExIt throughput prerequisites from `04d456` (persistent rollout
`VectorEnv`, Rust parallel determinization, `rollout_mana_payment="auto"`,
`checkpoint_every_seconds`) to land on `main` first.

    uv run etude check experiments/small_exit.py
    uv run etude check experiments/small_exit.py --stage probe --fixture
    uv run etude check experiments/small_exit.py --stage train --fixture
"""

from dataclasses import dataclass
from decimal import Decimal
import json
import os
from time import perf_counter
from typing import Literal, get_args

from etude import Resources
from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Line,
    Seating,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score, Series, markdown_file
from etude.spec import Input, Variable
from etude.stopping import Stopped
from etude.train.tracking import TrainingRun, track
import numpy as np
from pydantic import Field
import torch

from manabot.backends.torch import runtime
from manabot.env.decision_settings import DecisionSettings
from manabot.eval import tla_trophy_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.infra.files import atomic_json
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene.config import SceneConfig
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.search_exit import (
    SearchExit,
    SearchTeacher,
    search_exit,
    search_exit_step,
)
from manabot.training.loops.self_play import (
    CLOCKS,
    Counts,
    SelfPlay,
    clocks,
    close_collector,
    create,
    device_settings,
    game_attempts,
    resource_metrics,
    sample_resources,
    self_play,
    self_play_collector,
    step,
)
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy, GameErrorState
from manabot.training.updates.search_target import SearchTargetLearning

Stage = Literal["anchor", "probe", "train", "evaluate"]
Arm = Literal["pure-rl", "exit-pure", "exit-hybrid"]
ARMS: tuple[Arm, ...] = get_args(Arm)
SEEDS: tuple[int, ...] = (81001, 81002)
PROBE_SEED = 81001

# Compact BF16-eligible Scene architecture: 5.78M params (4.9x smaller than
# v11-w384l8), sitting right at BF16_MIN_HIDDEN_DIM=160 with 5x32 FlashAttention
# heads, RoPE, card_frames=False, and RMSNorm + SwiGLU.
MODEL = SceneConfig(
    width=160,
    heads=5,
    depth=8,
    encoder="transformer",
    card_frames=False,
    program_depth=4,
    mlp_mult=4,
    backbone="rmsnorm_swiglu",
)
validate_training_head_width(MODEL.width, MODEL.heads)

ANCHOR_UPDATE = 400
ANCHOR_CHECKPOINT_EVERY = 200
HOUR = 3600
ACTIVE_HOURS = 6
ACTIVE_SECONDS = ACTIVE_HOURS * HOUR

# Locked ExIt teacher carried forward from #913 / 04d456: flat_mirror with
# end-of-turn horizon (48-ply cap), 16 CRN worlds/offer, acting beta=0.05,
# alpha=0.02, prior_floor=0.01, committed mana-payment gate, and auto rollout mana.
TEACHER = SearchTeacher(
    worlds=16,
    depth=48,
    turn_horizon=1,
    gate="no_mana_payment",
    alpha=0.02,
    beta=0.05,
    prior_floor=0.01,
)
DEFAULT_SEARCH_PROBABILITY = 0.50
DEFAULT_SEARCH_STREAMS = 128
DEFAULT_FORWARD_ROWS = 1024
DEFAULT_BATCH_ROOTS = 2048
DEFAULT_TARGET_BETA = 0.10
DEFAULT_ROLLOUT_MANA_PAYMENT: Literal["auto", "manual"] = "auto"

# Stage 1 (anchor): 2 seeds packed on 1 colab-g4-s8 (80 GiB VRAM, 100 GiB RAM,
# 16 vCPUs) or 1 colab-l4-4x-s2 fallback (21 GiB VRAM, 48 GiB RAM, 12 vCPUs).
# Keep max_hours=11.9 on Colab G4 jobs so short probes/anchors never cut a scarce
# G4 lease short; updates/max_training_seconds + max_usd are the real stops.
COLAB_LEASE_HOURS = 11.9
ANCHOR_RESOURCES = Resources(vram_gb=8, ram_gb=12, vcpus=6)
ANCHOR_MAX_HOURS = COLAB_LEASE_HOURS
ANCHOR_MAX_USD = Decimal("1.80")
COLAB_MAX_ATTEMPTS = 12

# Stage 2 (probe): Colab timing & memory sweep (~15-25 min actual).
# Request 6 vCPUs / 24 GiB RAM / 12 GiB VRAM so the probe packs immediately onto
# an active colab-g4-s8 or colab-l4-4x-s2 without waiting for an empty host.
PROBE_RESOURCES = Resources(vram_gb=12, ram_gb=24, vcpus=6)
PROBE_MAX_HOURS = COLAB_LEASE_HOURS
PROBE_MAX_USD = Decimal("2.45")

# Stage 3 (train): Colab-only placement (no RunPod).
# - g4-6arm (default): pack all 6 runs (2 seeds x 3 arms) onto 1 colab-g4-s8
#   (80 GiB VRAM, 100 GiB RAM, 16 vCPUs -> 6 GiB VRAM, 9 GiB RAM, 2 vCPUs/arm;
#   Stage 2 measured 2.41 GiB peak VRAM and 5.59 GiB peak RSS at 128 streams).
# - g4-3arm: 2 x colab-g4-s8 (3 arms/pod = 1 seed/pod, 5 vCPUs & 28 GiB RAM/arm).
# - l4-3arm (fallback): 2 x colab-l4-4x-s2 (3 arms/pod = 1 seed/pod, 4 vCPUs & 14 GiB RAM/arm).
TRAIN_MAX_HOURS = COLAB_LEASE_HOURS
TRAIN_RESOURCES_G4_6ARM = Resources(vram_gb=6, ram_gb=9, vcpus=2)
TRAIN_MAX_USD_G4_6ARM = Decimal("1.50")
TRAIN_RESOURCES_G4_3ARM = Resources(vram_gb=20, ram_gb=28, vcpus=5)
TRAIN_MAX_USD_G4_3ARM = Decimal("2.50")
TRAIN_RESOURCES_L4_3ARM = Resources(vram_gb=6, ram_gb=14, vcpus=4)
TRAIN_MAX_USD_L4_3ARM = Decimal("2.00")

# Stage 4 (evaluate): closed-deck TLA trophy deals in BF16.
CURVE_DEALS = range(64)
ENDPOINT_DEALS = range(128)
H2H_HOURS = (2, 4, 6)
EVAL_SHARD_USD = Decimal("0.20")


@dataclass(frozen=True)
class ProbeCell:
    kind: Literal["pure-rl", "exit-pure"]
    search_streams: int
    forward_rows: int
    rollout_mana_payment: Literal["auto", "manual"]


PROBE_CELLS: tuple[ProbeCell, ...] = (
    ProbeCell("pure-rl", 256, 512, "manual"),
    ProbeCell("exit-pure", 64, 512, "auto"),
    ProbeCell("exit-pure", 128, 1024, "auto"),
    ProbeCell("exit-pure", 192, 1024, "auto"),
    ProbeCell("exit-pure", 256, 2048, "auto"),
    ProbeCell("exit-pure", 128, 1024, "manual"),
)


def anchor_ref(seed: int, sha256: str, size_bytes: int) -> CheckpointRef:
    name = f"out/policies/{ANCHOR_UPDATE:08d}-raw.safetensors"
    return CheckpointRef(
        experiment="small_exit",
        job="anchor-u400",
        seed=seed,
        name=name,
        at={"updates": ANCHOR_UPDATE},
        artifact=ArtifactRef(
            uri=f"r2://manabot/jobs/small_exit/anchor-u400@{seed}/{name}",
            sha256=sha256,
            size_bytes=size_bytes,
        ),
    )


# Stage 1 (`--stage anchor`, commit e45f91b3e3ec) delivered u400 raw milestones:
ANCHORS: dict[int, CheckpointRef] = {
    81001: anchor_ref(
        81001,
        "3a34aa5313067086805a0314c9cbcc6aac42c4068286dd16fdfc726b37f1400b",
        23248824,
    ),
    81002: anchor_ref(
        81002,
        "69463716ce4436bed67544b1be0b4ba14c57295127a12fc10ba1d8c6c5103899",
        23248824,
    ),
}


def anchor_input(seed: int) -> Input:
    if seed not in ANCHORS:
        raise ValueError(
            f"Stage 1 u400 anchor for seed {seed} is not pinned in ANCHORS yet. "
            "Run `--stage anchor` first and record its delivered SHA-256 and byte size."
        )
    ref = ANCHORS[seed]
    artifact = ref.artifact
    assert artifact.sha256 is not None and artifact.size_bytes is not None
    return Input(
        name="anchor.safetensors",
        key=f"sha256/{artifact.sha256}",
        sha256=artifact.sha256,
        size_bytes=artifact.size_bytes,
        uri=artifact.uri,
    )


class Config(tla_trophy.Config):
    stage: Literal["anchor", "probe", "train"] = "anchor"
    arm: Arm = "pure-rl"
    fixture: bool = False
    scene: SceneConfig = MODEL
    # Combat edits require legacy v11 observation columns; keep disabled for Scene.
    combat_probe_every: int = 0
    updates: int = Field(default=ANCHOR_UPDATE, ge=1)
    checkpoint_every: int = Field(default=ANCHOR_CHECKPOINT_EVERY, ge=1)
    checkpoint_every_seconds: float | None = Field(default=None, gt=0)
    max_training_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    teacher: SearchTeacher = TEACHER
    rollout_mana_payment: Literal["auto", "manual"] = DEFAULT_ROLLOUT_MANA_PAYMENT
    search_probability: float = Field(default=DEFAULT_SEARCH_PROBABILITY, gt=0, le=1)
    search_streams: int = Field(default=DEFAULT_SEARCH_STREAMS, ge=1)
    forward_rows: int = Field(default=DEFAULT_FORWARD_ROWS, ge=1)
    batch_roots: int = Field(default=DEFAULT_BATCH_ROOTS, ge=1)
    target_beta: float = Field(default=DEFAULT_TARGET_BETA, gt=0, allow_inf_nan=False)
    hybrid_rl_steps: int = Field(default=1, ge=1)


def _fork_rates(base: SelfPlay) -> tuple[float, float]:
    """Hold the parent's standing LR and tau at ANCHOR_UPDATE + 1 across all arms."""
    learning = base.learning
    assert isinstance(learning, DampedPolicyLearning)
    return learning.rates(ANCHOR_UPDATE + 1)


def settings(config: Config) -> SelfPlay:
    if config.fixture:
        base = gray_ogre_self_play(horizon=2)
        assert base.match is not None
        return base.model_copy(
            update={
                "model": None,
                "observation": None,
                "decisions": DecisionSettings.from_config(base.v11_observation),
                "scene": SceneConfig(
                    width=32,
                    heads=2,
                    depth=2,
                    encoder="transformer",
                    card_frames=False,
                    program_depth=2,
                    mlp_mult=2,
                    backbone="rmsnorm_swiglu",
                ),
                "match": base.match.model_copy(update={"decklists": "closed"}),
                "learning": DampedPolicyLearning(
                    gradient="damped_policy",
                    minibatch_rows=4,
                    learning_rate_min=1e-4,
                    learning_rate_max=1e-4,
                    tau_scale=0.01,
                    tau_power=0.0,
                ),
                "transitions": 1,
                "streams": config.streams,
                "workers": config.workers,
                "threads": config.threads,
                "checkpoint_every": config.checkpoint_every,
                "checkpoint_weights": "raw",
                "checkpoint_learner": config.stage == "anchor",
                "game_errors": GameErrorPolicy(recover_capacity=True),
                "run_settings": config.run_settings,
            }
        )

    base = tla_trophy.settings(config, scene=config.scene)
    if config.stage == "anchor":
        # Full standing tla-v3 schedule (4,000-step IterationSchedule, ema=0.99
        # with warmup). Export learner milestones so raw, EMA, and Adam are archived.
        return base.model_copy(
            update={
                "checkpoint_weights": "raw",
                "checkpoint_learner": True,
            }
        )

    # Stage 2/3 arms fork from the u400 raw milestone with fresh Adam, 5-step LR
    # warmup, and constant standing u400 rate (lr=1.0e-4, tau=0.01259) so pure-RL
    # keeps its natural mid-ramp speed and all arms share identical optimizer setup.
    parent_lr, parent_tau = _fork_rates(base)
    learning = base.learning
    assert isinstance(learning, DampedPolicyLearning)
    return base.model_copy(
        update={
            "learning": learning.model_copy(
                update={
                    "iteration_schedule": None,
                    "learning_rate_min": parent_lr,
                    "learning_rate_max": parent_lr,
                    "warmup_updates": 5,
                    "tau_scale": parent_tau,
                    "tau_power": 0.0,
                }
            ),
            "checkpoint_every": config.checkpoint_every,
            "checkpoint_weights": "raw",
            # Keep learner milestone on pure-rl so its 6h endpoint (~u1200-1600)
            # doubles as a free mature Scene anchor for optional follow-up cohorts.
            "checkpoint_learner": config.arm == "pure-rl",
        }
    )


def _dynamo_unique_graphs() -> int:
    try:
        return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
    except Exception:
        return 0


def _run_probe(config: Config, run: TrainingRun) -> None:
    """Measure pure-RL and Scene ExIt throughput, phases, memory, and GPU util."""
    base = settings(config)
    if not config.fixture:
        base = base.model_copy(update={"pretrained": run.input("anchor.safetensors")})
    assert isinstance(base.learning, DampedPolicyLearning)

    def check_stop() -> None:
        if run.should_stop:
            raise Stopped()

    cells = PROBE_CELLS[:2] if config.fixture else PROBE_CELLS
    summary_rows: list[dict[str, object]] = []
    log_counts = Counts()

    with (
        device_settings(base),
        game_attempts(base, run, log_counts) as (_, record_attempt, _),
    ):
        # Untimed warmup compiles both pure-RL and Scene ExIt graphs before timing.
        warm_rng = np.random.default_rng(run.seed)
        warm_learner, warm_ema = create(base, seed=run.seed)
        warm_counts = Counts()
        warm_collector = self_play_collector(
            base, seed=run.seed + 1, start=0, record_attempt=record_attempt
        )
        try:
            step(
                base,
                warm_learner,
                warm_ema,
                warm_collector,
                warm_counts,
                warm_rng,
                out=run.out,
                settings_digest="probe-warmup",
            )
        finally:
            close_collector(warm_collector)

        warm_exit = SearchExit(
            self_play=base,
            teacher=config.teacher.model_copy(
                update={"rollout_mana_payment": config.rollout_mana_payment}
            ),
            search_probability=config.search_probability,
            search_streams=2 if config.fixture else 16,
            forward_rows=16 if config.fixture else 512,
            batch_roots=6 if config.fixture else None,
            target_learning=SearchTargetLearning(
                target_beta=config.target_beta, tau=base.learning.tau_scale
            ),
            hybrid_rl_steps=0,
        )
        search_exit_step(
            warm_exit,
            warm_learner,
            warm_ema,
            warm_counts,
            warm_rng,
            seed=run.seed + 2,
            check=check_stop,
            game_errors=GameErrorState(),
            record_attempt=record_attempt,
        )
        del warm_learner, warm_ema
        runtime.synchronize(base.device)

        for idx, cell in enumerate(cells):
            check_stop()
            cell_name = (
                f"pure-rl-s{cell.search_streams}"
                if cell.kind == "pure-rl"
                else (
                    f"exit-s{cell.search_streams}-f{cell.forward_rows}"
                    f"-{cell.rollout_mana_payment}"
                )
            )
            learner, ema = create(base, seed=run.seed)
            cell_rng = np.random.default_rng(run.seed + 100 + idx)
            cell_counts = Counts()
            runtime.reset_peak_memory(base.device)
            graphs_before = _dynamo_unique_graphs()

            with sample_resources(base.device) as sampled:
                wall_started = perf_counter()
                if cell.kind == "pure-rl":
                    n_steps = 1 if config.fixture else 4
                    collector = self_play_collector(
                        base,
                        seed=run.seed + 1000 + idx,
                        start=0,
                        record_attempt=record_attempt,
                    )
                    phase_totals: dict[str, float] = {}
                    try:
                        for _ in range(n_steps):
                            check_stop()
                            metrics = step(
                                base,
                                learner,
                                ema,
                                collector,
                                cell_counts,
                                cell_rng,
                                out=run.out,
                                settings_digest=f"probe-{cell_name}",
                            )
                            for k, v in metrics.items():
                                if k.startswith("time/") and isinstance(
                                    v, (int, float)
                                ):
                                    phase_totals[k] = phase_totals.get(k, 0.0) + float(
                                        v
                                    )
                    finally:
                        close_collector(collector)
                    runtime.synchronize(base.device)
                    wall_seconds = perf_counter() - wall_started
                    res = resource_metrics(base.device)
                    entry: dict[str, object] = {
                        "cell": cell_name,
                        "kind": cell.kind,
                        "streams": base.streams,
                        "forward_rows": cell.forward_rows,
                        "rollout_mana_payment": cell.rollout_mana_payment,
                        "steps": n_steps,
                        "wall_seconds": wall_seconds,
                        "active_seconds": cell_counts.training_seconds,
                        "updates_per_hour": 3600.0 * n_steps / wall_seconds,
                        "transitions_per_second": (
                            cell_counts.learner_transitions / wall_seconds
                        ),
                        "games": cell_counts.games,
                        "decisions": cell_counts.environment_decisions,
                        "dynamo_new_graphs": _dynamo_unique_graphs() - graphs_before,
                        "vram_peak_gib": res.get("coordinates/vram_peak_bytes", 0)
                        / (1024**3),
                        "phases": phase_totals,
                    }
                else:
                    exit_cfg = SearchExit(
                        self_play=base,
                        teacher=config.teacher.model_copy(
                            update={"rollout_mana_payment": cell.rollout_mana_payment}
                        ),
                        search_probability=config.search_probability,
                        search_streams=2 if config.fixture else cell.search_streams,
                        forward_rows=16 if config.fixture else cell.forward_rows,
                        batch_roots=config.batch_roots if config.fixture else None,
                        target_learning=SearchTargetLearning(
                            target_beta=config.target_beta,
                            tau=base.learning.tau_scale,
                        ),
                        hybrid_rl_steps=0,
                    )
                    metrics, _ = search_exit_step(
                        exit_cfg,
                        learner,
                        ema,
                        cell_counts,
                        cell_rng,
                        seed=run.seed + 2000 + idx,
                        check=check_stop,
                        game_errors=GameErrorState(),
                    )
                    runtime.synchronize(base.device)
                    wall_seconds = perf_counter() - wall_started
                    res = resource_metrics(base.device)
                    phases = {
                        k: float(v)
                        for k, v in metrics.items()
                        if k.startswith("time/") and isinstance(v, (int, float))
                    }
                    retained = int(metrics.get("exit/roots", 0))
                    repro_per_s = float(
                        metrics.get("labels/reproducible_overrides_per_second", 0.0)
                    )
                    entry = {
                        "cell": cell_name,
                        "kind": cell.kind,
                        "search_streams": exit_cfg.search_streams,
                        "forward_rows": exit_cfg.forward_rows,
                        "rollout_mana_payment": cell.rollout_mana_payment,
                        "wall_seconds": wall_seconds,
                        "active_seconds": cell_counts.training_seconds,
                        "generations_per_hour": 3600.0 / wall_seconds,
                        "retained_roots": retained,
                        "retained_roots_per_wall_s": retained / wall_seconds,
                        "retained_roots_per_active_s": float(
                            metrics.get("throughput/retained_roots_per_second", 0.0)
                        ),
                        "reproducible_overrides_per_second": repro_per_s,
                        "games": int(metrics.get("exit/games", 0)),
                        "decisions": cell_counts.environment_decisions,
                        "searched": int(metrics.get("exit/searched", 0)),
                        "fallbacks": int(metrics.get("exit/search_fallbacks", 0)),
                        "gate_skipped": int(metrics.get("exit/gate_skipped", 0)),
                        "override_rate": float(
                            metrics.get("labels/override_rate", 0.0)
                        ),
                        "split_half_agreement": float(
                            metrics.get("labels/split_half_agreement", 0.0)
                        ),
                        "held_out_q_gain": float(
                            metrics.get("labels/held_out_q_gain", 0.0)
                        ),
                        "card_vector_cache_hit_rate": float(
                            metrics.get("perf/card_vector_cache_hit_rate", 0.0)
                        ),
                        "card_vector_cache_misses": int(
                            metrics.get("perf/card_vector_cache_misses", 0)
                        ),
                        "dynamo_new_graphs": _dynamo_unique_graphs() - graphs_before,
                        "vram_peak_gib": res.get("coordinates/vram_peak_bytes", 0)
                        / (1024**3),
                        "phases": phases,
                    }
            entry["peak_rss_gib"] = sampled.get("peak_process_tree_rss_bytes", 0) / (
                1024**3
            )
            if "shared_gpu_utilization_mean_pct" in sampled:
                entry["gpu_util_mean_pct"] = sampled["shared_gpu_utilization_mean_pct"]
            summary_rows.append(entry)

            log_counts.updates += 1
            log_counts.training_seconds += cell_counts.training_seconds
            log_counts.games += cell_counts.games
            log_counts.environment_decisions += cell_counts.environment_decisions
            log_counts.learner_transitions += cell_counts.learner_transitions
            log_row: dict[str, object] = {
                "probe/cell": cell_name,
                "probe/wall_seconds": entry["wall_seconds"],
                "probe/active_seconds": entry["active_seconds"],
                "probe/peak_rss_gib": entry["peak_rss_gib"],
                "probe/vram_peak_gib": entry["vram_peak_gib"],
                "probe/dynamo_new_graphs": entry["dynamo_new_graphs"],
            }
            if "retained_roots_per_wall_s" in entry:
                log_row["probe/retained_roots_per_wall_s"] = entry[
                    "retained_roots_per_wall_s"
                ]
                log_row["probe/card_vector_cache_hit_rate"] = entry[
                    "card_vector_cache_hit_rate"
                ]
            if "gpu_util_mean_pct" in entry:
                log_row["probe/gpu_util_mean_pct"] = entry["gpu_util_mean_pct"]
            run.log(log_row, updates=log_counts.updates, **clocks(log_counts))
            del learner, ema

    hardware = {
        "device": base.device,
        "precision": base.precision,
        "cpu_count": os.cpu_count(),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if base.device == "cuda" and torch.cuda.is_available()
            else base.device
        ),
    }
    payload = {"hardware": hardware, "cells": summary_rows}
    atomic_json(run.out / "probe_summary.json", payload)
    print(json.dumps(payload, indent=2))


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution

    admit_execution(config.device)
    if config.stage == "anchor":
        with track(clocks=CLOCKS, config=config, strict=True) as run:
            self_play(settings(config), run, updates=config.updates)
        return

    if config.stage == "probe":
        with track(clocks=CLOCKS, config=config, strict=True) as run:
            _run_probe(config, run)
        return

    with track(clocks=CLOCKS, config=config, strict=True) as run:
        base = settings(config)
        if not config.fixture:
            base = base.model_copy(
                update={"pretrained": run.input("anchor.safetensors")}
            )
        if config.checkpoint_every_seconds is not None:
            base = base.model_copy(
                update={"checkpoint_every_seconds": config.checkpoint_every_seconds}
            )
        time_cap = config.max_training_seconds
        if config.arm == "pure-rl":
            self_play(base, run, updates=config.updates, max_training_seconds=time_cap)
        else:
            teacher = config.teacher.model_copy(
                update={"rollout_mana_payment": config.rollout_mana_payment}
            )
            assert isinstance(base.learning, DampedPolicyLearning)
            parent_tau = base.learning.tau_scale
            search_exit(
                SearchExit(
                    self_play=base,
                    teacher=teacher,
                    search_probability=config.search_probability,
                    search_streams=config.search_streams,
                    forward_rows=config.forward_rows,
                    batch_roots=config.batch_roots,
                    target_learning=SearchTargetLearning(
                        target_beta=config.target_beta,
                        tau=parent_tau,
                    ),
                    hybrid_rl_steps=(
                        config.hybrid_rl_steps if config.arm == "exit-hybrid" else 0
                    ),
                ),
                run,
                updates=config.updates,
                max_training_seconds=time_cap,
            )


def _env_vars(threads: int, *, fixture: bool) -> tuple[Variable, ...]:
    root = str(tla_trophy.ROOT)
    base = tuple(
        Variable(name=name, value=str(threads))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    )
    if fixture:
        return (
            Variable(name="UV_WORKING_DIR", value=root),
            Variable(name="UV_NO_SYNC", value="1"),
            *base,
        )
    return (Variable(name="TORCHINDUCTOR_COMPILE_THREADS", value="2"), *base)


def training_jobs(
    revision: str | None = None,
    stage: Stage = "anchor",
    fixture: bool = False,
    placement: Literal["g4-6arm", "g4-3arm", "l4-3arm"] = "g4-6arm",
) -> list[TrainingJob[Config]]:
    """Declare Stage 1 warm anchors, Stage 2 hardware probe, or Stage 3 6h trial."""
    from experiments.small_exit import Config, train

    if stage == "evaluate":
        return []

    root = str(tla_trophy.ROOT)
    if stage == "anchor":
        smoke = tla_trophy.smoke_config(
            Config,
            stage="anchor",
            arm="pure-rl",
            fixture=True,
            updates=1,
            checkpoint_every=1,
        )
        full = Config(
            stage="anchor",
            arm="pure-rl",
            updates=ANCHOR_UPDATE,
            checkpoint_every=ANCHOR_CHECKPOINT_EVERY,
            workers=4,
            threads=2,
        )
        return [
            TrainingJob(
                name="anchor-u400",
                train=train,
                config=smoke if fixture else full,
                smoke=smoke,
                seeds=(SEEDS[0],) if fixture else SEEDS,
                repo=None if fixture else root,
                revision=revision,
                setup=None if fixture else machine_setup(" --extra artifacts"),
                inputs=() if fixture else (tla_trophy.corpus_input(),),
                extras=() if fixture else ("artifacts",),
                environment=_env_vars(1 if fixture else full.threads, fixture=fixture),
                resources=None if fixture else ANCHOR_RESOURCES,
                max_hours=ANCHOR_MAX_HOURS,
                max_usd=ANCHOR_MAX_USD,
                max_attempts=COLAB_MAX_ATTEMPTS,
            )
        ]

    if stage == "probe":
        smoke = tla_trophy.smoke_config(
            Config,
            stage="probe",
            arm="exit-pure",
            fixture=True,
            updates=1,
            checkpoint_every=1,
            teacher=SearchTeacher(worlds=2, depth=2),
            search_probability=1.0,
            search_streams=2,
            forward_rows=16,
            batch_roots=6,
        )
        full = Config(
            stage="probe",
            arm="exit-pure",
            updates=len(PROBE_CELLS) + 1,
            checkpoint_every=len(PROBE_CELLS) + 1,
            workers=4,
            threads=2,
        )
        probe_name = (
            "throughput-probe-colab-l4"
            if placement == "l4-3arm"
            else "throughput-probe-colab-g4"
        )
        return [
            TrainingJob(
                name=probe_name,
                train=train,
                config=smoke if fixture else full,
                smoke=smoke,
                seeds=(PROBE_SEED,),
                repo=None if fixture else root,
                revision=revision,
                setup=None if fixture else machine_setup(" --extra artifacts"),
                inputs=(
                    ()
                    if fixture
                    else (tla_trophy.corpus_input(), anchor_input(PROBE_SEED))
                ),
                extras=() if fixture else ("artifacts",),
                environment=_env_vars(1 if fixture else full.threads, fixture=fixture),
                resources=None if fixture else PROBE_RESOURCES,
                max_hours=PROBE_MAX_HOURS,
                max_usd=PROBE_MAX_USD,
                max_attempts=3,
            )
        ]

    # Stage 3: matched 6-hour equal-wall-time and equal-dollar trial (2 seeds x 3 arms).
    if placement == "g4-3arm":
        resources = TRAIN_RESOURCES_G4_3ARM
        cap = TRAIN_MAX_USD_G4_3ARM
        workers = 4
    elif placement == "l4-3arm":
        resources = TRAIN_RESOURCES_L4_3ARM
        cap = TRAIN_MAX_USD_L4_3ARM
        workers = 4
    else:
        resources = TRAIN_RESOURCES_G4_6ARM
        cap = TRAIN_MAX_USD_G4_6ARM
        workers = 4

    jobs: list[TrainingJob[Config]] = []
    for seed in SEEDS:
        for arm in ARMS:
            smoke = tla_trophy.smoke_config(
                Config,
                stage="train",
                arm=arm,
                fixture=True,
                updates=2 if arm == "exit-hybrid" else 1,
                checkpoint_every=1,
                checkpoint_every_seconds=None,
                max_training_seconds=None,
                teacher=SearchTeacher(worlds=2, depth=2),
                search_probability=1.0,
                search_streams=2,
                forward_rows=16,
                batch_roots=6,
            )
            full = Config(
                stage="train",
                arm=arm,
                updates=10_000,
                checkpoint_every=10_000,
                checkpoint_every_seconds=float(HOUR),
                max_training_seconds=float(ACTIVE_SECONDS),
                workers=workers,
                threads=2,
            )
            jobs.append(
                TrainingJob(
                    name=f"s{seed}-u400-{arm}",
                    train=train,
                    config=smoke if fixture else full,
                    smoke=smoke,
                    seeds=(seed,),
                    repo=None if fixture else root,
                    revision=revision,
                    setup=None if fixture else machine_setup(" --extra artifacts"),
                    inputs=(
                        ()
                        if fixture
                        else (tla_trophy.corpus_input(), anchor_input(seed))
                    ),
                    extras=() if fixture else ("artifacts",),
                    environment=_env_vars(
                        1 if fixture else full.threads, fixture=fixture
                    ),
                    resources=None if fixture else resources,
                    max_hours=TRAIN_MAX_HOURS,
                    max_usd=cap,
                    max_attempts=COLAB_MAX_ATTEMPTS,
                )
            )
    return jobs


def checkpoint_at_hour(line: Line, hour: int) -> CheckpointRef | None:
    """Select the first checkpoint crossing `hour` active hours within `[h, h+1)`."""
    if not line.ended:
        return None
    return min(
        (
            ref
            for ref in line.checkpoints
            if ref.at.get("updates", 0) > 0
            and hour * HOUR <= ref.at.get("training_seconds", -1) < (hour + 1) * HOUR
        ),
        key=lambda ref: (ref.at["training_seconds"], ref.at["updates"]),
        default=None,
    )


def _ended_lines(state: ExperimentState) -> dict[tuple[str, int], Line]:
    found: dict[tuple[str, int], Line] = {}
    for line in state.lines:
        if line.role != "policy" or not line.ended:
            continue
        key = (line.launch, line.seed)
        if key in found:
            raise ValueError(
                f"multiple ended lines for {line.launch}@{line.seed}; "
                "scope --source to one matched cohort"
            )
        found[key] = line
    return found


def _shard_eval(
    name: str,
    seatings: list[Seating[tla_trophy_deals.Deal]],
    *,
    pools: Input,
    environment: Environment,
) -> EvalJob:
    return EvalJob(
        play_batch=tla_trophy_deals.play_batch,
        workers=2,
        tournament=Benchmark(
            name=name,
            environment=environment,
            seatings=tuple(seatings),
            rollups=CARD_ROLLUPS,
        ),
        inputs=(pools,),
        environment=(
            Variable(name="MANABOT_EVAL_DEVICE", value="cuda"),
            Variable(name="MANABOT_TORCH_COMPILE", value="0"),
            Variable(name="MANABOT_EVAL_SHARD", value=name),
            Variable(name="OMP_NUM_THREADS", value="1"),
            Variable(name="MKL_NUM_THREADS", value="1"),
        ),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=COLAB_LEASE_HOURS,
        max_usd=EVAL_SHARD_USD,
        max_attempts=4,
        resources=Resources(vram_gb=5, ram_gb=10, vcpus=2),
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Schedule closed-deck TLA curves vs native-v4 and 2h/4h/6h direct H2H."""
    lines = _ended_lines(state)
    if not lines:
        return []
    pools = tla_trophy.corpus_input()
    environment = tla_trophy_deals.trophy_environment(pools.sha256)
    native = tla_trophy_deals.trophy_heuristic(HEURISTIC_VERSION)
    jobs: list[EvalJob] = []

    for seed in SEEDS:
        if seed in ANCHORS:
            anchor = CheckpointPlayer(name="anchor-u400", checkpoint=ANCHORS[seed])
            seats = [
                Seating(
                    name=f"anchor-vs-native-deal-{i}",
                    players=(anchor, native),
                    config=tla_trophy_deals.held_out_deal(i, "bf16"),
                    games=1,
                    tags=(f"s{seed}-0h-native", "0h-native"),
                )
                for i in CURVE_DEALS
            ]
            jobs.append(
                _shard_eval(
                    f"small-exit-0h-s{seed}-agents-v1",
                    seats,
                    pools=pools,
                    environment=environment,
                )
            )

        arm_lines = {
            arm: lines[(f"s{seed}-u400-{arm}", seed)]
            for arm in ARMS
            if (f"s{seed}-u400-{arm}", seed) in lines
        }
        if len(arm_lines) != len(ARMS):
            continue

        for hour in range(1, ACTIVE_HOURS + 1):
            refs = {
                arm: ref
                for arm, line in arm_lines.items()
                if (ref := checkpoint_at_hour(line, hour)) is not None
            }
            if len(refs) != len(ARMS):
                continue
            players = {
                arm: CheckpointPlayer(name=arm, checkpoint=refs[arm]) for arm in ARMS
            }
            deals = ENDPOINT_DEALS if hour == ACTIVE_HOURS else CURVE_DEALS
            native_pairs: list[tuple[CheckpointPlayer, CheckpointPlayer | Code]] = [
                (players[arm], native) for arm in ARMS
            ]
            h2h_pairs: list[tuple[CheckpointPlayer, CheckpointPlayer | Code]] = (
                [
                    (players["exit-hybrid"], players["pure-rl"]),
                    (players["exit-pure"], players["pure-rl"]),
                    (players["exit-hybrid"], players["exit-pure"]),
                ]
                if hour in H2H_HOURS
                else []
            )
            shard_groups: list[
                tuple[str, list[tuple[CheckpointPlayer, CheckpointPlayer | Code]]]
            ] = (
                [
                    (f"small-exit-{hour}h-native-s{seed}-agents-v1", native_pairs),
                    (f"small-exit-{hour}h-h2h-s{seed}-agents-v1", h2h_pairs),
                ]
                if hour == ACTIVE_HOURS
                else [
                    (
                        f"small-exit-{hour}h-s{seed}-agents-v1",
                        [*native_pairs, *h2h_pairs],
                    )
                ]
            )
            for shard_name, pairs in shard_groups:
                seats = []
                for first, second in pairs:
                    label = f"{first.name}-vs-{second.name}"
                    seats.extend(
                        Seating(
                            name=f"{label}-deal-{i}",
                            players=(first, second),
                            config=tla_trophy_deals.held_out_deal(i, "bf16"),
                            games=1,
                            tags=(
                                f"{hour}h-{label}",
                                f"s{seed}-{hour}h-{label}",
                                "endpoint-h2h"
                                if hour == ACTIVE_HOURS and second != native
                                else f"{hour}h-native"
                                if second == native
                                else f"{hour}h-h2h",
                            ),
                        )
                        for i in deals
                    )
                jobs.append(
                    _shard_eval(
                        shard_name,
                        seats,
                        pools=pools,
                        environment=environment,
                    )
                )
    return jobs


def report() -> Report:
    return Report(
        title="Small-model Scene ExIt vs pure-RL on TLA",
        summary=(
            "Pre-launch design for a 2-seed, 6-hour equal-wall-time and equal-dollar "
            "comparison of pure-RL, exit-hybrid, and exit-pure on a compact w160l8-p4 "
            "RMSNorm+SwiGLU Scene policy (5.78M params, ema=0.99 with warmup)."
        ),
        tier="experiment",
        tags=("scene", "search", "expert-iteration", "tla"),
        revisit=(
            "mature u1200+ anchor once u400 results land",
            "Scene Value Lens split-half GapMSE once value_lens supports Scene",
            "w256l8-p4 scale-up if small-model ExIt beats pure-RL",
        ),
        body=markdown_file("reports/small_exit.md"),
        clock="training_seconds",
        baseline=f"s{SEEDS[0]}-u400-pure-rl",
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0, 1)
        ),
        evals=(
            Curve(
                title="Held-out TLA vs native-v4 (hourly active time)",
                matches=Matches(tag="6h-native"),
            ),
            Curve(
                title="6h endpoint direct head-to-head (128 paired deals/seed)",
                matches=Matches(tag="endpoint-h2h"),
            ),
        ),
        ml=(
            *ML,
            Series(
                title="ExIt label quality",
                keys=(
                    "labels/held_out_q_gain",
                    "labels/split_half_agreement",
                    "labels/override_rate",
                    "labels/kl_search_to_raw",
                ),
                unit="score",
            ),
        ),
        perf=(
            *PERF,
            Series(
                title="ExIt throughput and search counts",
                keys=(
                    "exit/roots",
                    "exit/searched",
                    "exit/search_fallbacks",
                    "exit/gate_skipped",
                ),
                unit="count",
            ),
        ),
    )
