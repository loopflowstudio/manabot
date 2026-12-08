"""Calibrate search distillation, then compare it with hot-LR self-play."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import TYPE_CHECKING, Literal, get_args

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Line,
    Match,
    Seating,
    TournamentRun,
    assemble,
    restore,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.records import RUNNING_HOURS, ArtifactRef
from etude.report import Report, markdown_file
from etude.run import RunListing
from etude.spec import Input, Variable
from etude.stopping import Stopped
from etude.storage import storage_from_uri
from etude.train.records import RowTable
from etude.train.tracking import TrainingRun, track
import numpy as np
from pydantic import Field, JsonValue, TypeAdapter
import torch

from manabot.backends.inference import load_evaluator, select_device
from manabot.backends.torch import runtime
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.eval import search_benchmark, tla_trophy_deals
from manabot.eval.agents import checkpoint_digest
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.tla_control import DEFAULT_EVAL_RESOURCES, read_endpoint_deals
from manabot.eval.value_lens import LensCapture, capture_root_pack, score_root_pack
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel
from manabot.infra.profiler import Profiler
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.inference import PolicyEvaluator, V11Policy
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.search.decision_bucket import SEARCH_GATES, DecisionBucket
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.search_exit import (
    SearchExit,
    SearchTeacher,
    SelectedRoot,
    determinize_search_roots,
    evaluate_search_batch,
    score_search_roots,
    search_exit,
    search_exit_step,
    search_game_outcome,
    select_search_roots,
    start_search_games,
    step_search_games,
)
from manabot.training.loops.self_play import (
    CLOCKS,
    COLLECTION_SEED,
    MINIBATCH_SEED,
    Counts,
    SelfPlay,
    collection_layout,
    create,
    device_settings,
    resource_metrics,
    sample_resources,
    self_play,
)
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy, GameErrorState
from manabot.training.state.policy_sources import admit_policies
from manabot.training.updates.search_target import (
    SearchTarget,
    SearchTargetLearning,
    held_out_q_gain,
    paired_game_gain,
    search_target_quality,
)
import managym
from managym.search import FloatArray

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


Arm = Literal["pure-rl", "exit-pure", "exit-hybrid"]
ARMS: tuple[Arm, ...] = get_args(Arm)
SEEDS = (79101, 79102)
ACTIVE_SECONDS = 9000.0
RAW_DEALS = range(64)
RAW_SHARD_USD = Decimal("0.45")
SEARCH_SHARD_USD = Decimal("0.40")
LENS_USD = Decimal("1.00")
LENS = "value-lens"
PROBE_ENTROPY_BETAS = (0.02, 0.1, 0.3, 1.0)
PROBE_TIMING_MAX_USD = Decimal("2.35")
TRAINING_MAX_USD = Decimal("1.80")
PROBE_INCUMBENT = SearchTeacher(rollouts=64, depth=12)
PROBE_INCUMBENT_PROBABILITY = 0.25
PROBE_QUALITY_SHA256 = (
    "ae452c5a16f91d6fc40a59144beb9d4fa875d27316235563239df8ae754bc80f"
)
PROBE_QUALITY_RUN = "search_exit/throughput-probe@79101"
PROBE_QUALITY_KEY = f"artifacts/{PROBE_QUALITY_SHA256}.json"
PROBE_QUALITY = Input(
    name="probe-quality.json",
    run=PROBE_QUALITY_RUN,
    key=PROBE_QUALITY_KEY,
    sha256=PROBE_QUALITY_SHA256,
    size_bytes=98_908,
    uri=f"r2://manabot/jobs/{PROBE_QUALITY_RUN}/{PROBE_QUALITY_KEY}",
)
PROBE_PHASES = (
    "determinization",
    "load",
    "step",
    "encode",
    "forward",
    "prepare",
    "model_and_check",
    "cuda_model",
    "readback",
    "gather",
    "sample",
    "gate",
    "live_step",
    "learning",
)
WARM_SHA256 = "71c317f6796c133c38cc3b9107aa528200661f24fd9af5060ba53478ae9cdbba"
WARM = Input(
    name="warm.safetensors",
    key=f"sha256/{WARM_SHA256}",
    sha256=WARM_SHA256,
    size_bytes=121_280_178,
    uri=(
        "r2://manabot/jobs/g4_champion_credit/champion-u4000@65501/"
        "out/policies/00001600-raw.safetensors"
    ),
)
WARM_CHECKPOINT = CheckpointRef(
    experiment="g4_champion_credit",
    job="champion-u4000",
    seed=65501,
    name="out/policies/00001600-raw.safetensors",
    at={"updates": 1600},
    artifact=ArtifactRef(uri=WARM.uri, sha256=WARM.sha256, size_bytes=WARM.size_bytes),
)


class Config(tla_trophy.Config):
    arm: Arm
    fixture: bool = False
    updates: int = Field(default=10_000, ge=1)
    checkpoint_every: int = Field(default=5, ge=1)
    rows: int = Field(default=256, ge=1)
    max_training_seconds: float | None = Field(
        default=ACTIVE_SECONDS, gt=0, allow_inf_nan=False
    )
    teacher: SearchTeacher = PROBE_INCUMBENT
    search_probability: float = Field(default=PROBE_INCUMBENT_PROBABILITY, gt=0, le=1)
    search_streams: int = Field(default=64, ge=1)
    batch_roots: int = Field(default=2048, ge=1)
    target_beta: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    hybrid_rl_steps: int = Field(default=1, ge=1)


def settings(config: Config) -> SelfPlay:
    # The production control derives its deck source, architecture, precision
    # and advantage filter from the standing trophy recipe.
    if config.fixture:
        base = gray_ogre_self_play(horizon=2)
        assert base.match is not None
        base = base.model_copy(
            update={
                "match": base.match.model_copy(update={"decklists": "closed"}),
                "transitions": 1,
                "game_errors": GameErrorPolicy(recover_capacity=True),
                "checkpoint_weights": "raw",
            }
        )
        learning = DampedPolicyLearning(gradient="damped_policy", minibatch_rows=4)
    else:
        base = tla_trophy.settings(config)
        learning = base.learning
        assert isinstance(learning, DampedPolicyLearning)
    return base.model_copy(
        update={
            "learning": learning.model_copy(
                update={
                    "iteration_schedule": None,
                    "learning_rate_min": 5e-5,
                    "learning_rate_max": 5e-5,
                    "warmup_updates": 0 if config.fixture else 5,
                    "tau_scale": 0.01,
                    "tau_power": 0.0,
                }
            ),
            "threads": config.threads,
            "workers": config.workers,
            "streams": config.streams,
            "checkpoint_every": config.checkpoint_every,
            "checkpoint_learner": False,
            "run_settings": config.run_settings,
        }
    )


def train(config: Config) -> None:
    with track(clocks=CLOCKS, config=config, strict=True) as run:
        base = settings(config)
        if not config.fixture:
            base = base.model_copy(update={"pretrained": run.input(WARM.name)})
        time_cap = config.max_training_seconds
        if config.arm == "pure-rl":
            self_play(base, run, updates=config.updates, max_training_seconds=time_cap)
        else:
            search_exit(
                SearchExit(
                    self_play=base,
                    teacher=config.teacher,
                    search_probability=config.search_probability,
                    search_streams=config.search_streams,
                    batch_roots=config.batch_roots,
                    target_learning=SearchTargetLearning(
                        target_beta=config.target_beta
                    ),
                    hybrid_rl_steps=(
                        config.hybrid_rl_steps if config.arm == "exit-hybrid" else 0
                    ),
                ),
                run,
                updates=config.updates,
                max_training_seconds=time_cap,
            )


@dataclass(frozen=True)
class ProbeRoot:
    game_seed: int
    bucket: DecisionBucket
    scores: tuple[SearchTarget, SearchTarget]  # depth-only, then end-of-turn
    prefix_overflow: bool
    rollout_overflows: tuple[int, int]


def probe_root_chunks(
    roots: Sequence[SelectedRoot], worlds: int, *, slots: int = 8192
) -> Iterator[list[SelectedRoot]]:
    chunk: list[SelectedRoot] = []
    used = 0
    for root in roots:
        cost = worlds * len(root.actions)
        if chunk and used + cost > slots:
            yield chunk
            chunk, used = [], 0
        chunk.append(root)
        used += cost
    if chunk:
        yield chunk


@torch.no_grad()
def probe_quality_roots(
    window: SearchExit,
    incumbent: SearchTeacher,
    learner: Learner[ActorCritic],
    *,
    seed: int,
    worlds: int,
    roots_per_game: int,
    profiler: Profiler,
    check: Callable[[], None],
) -> tuple[list[ProbeRoot], dict[str, int]]:
    """Sample one raw-policy cohort and score the same worlds at both horizons."""
    base = window.self_play
    agent = learner.agent
    layout = agent.observation_space.layout
    vector, traces, buffers = start_search_games(
        base, layout, window.search_streams, seed
    )
    active = [True] * window.search_streams
    pending: list[list[ProbeRoot]] = [[] for _ in active]
    collected: list[ProbeRoot] = []
    rng = np.random.default_rng(seed)
    fallbacks = completed = 0
    with agent.inference_scope(layout=collection_layout(base)) as inference:
        evaluate = partial(evaluate_search_batch, learner, inference, profiler)
        while any(active):
            check()
            selection = select_search_roots(
                window, vector, active, learner, inference, rng, profiler
            )
            selected = [
                item
                for item in selection.roots
                if len(pending[item.slot]) < roots_per_game
            ]
            for chunk in probe_root_chunks(selected, worlds):
                roots = determinize_search_roots(
                    vector, traces, chunk, lambda _: worlds, profiler, check
                )
                fallbacks += len(chunk) - len(roots)
                if not roots:
                    continue
                depth_scores = score_search_roots(
                    base, incumbent, roots, evaluate, layout, profiler, check
                )
                turn_scores = score_search_roots(
                    base, window.teacher, roots, evaluate, layout, profiler, check
                )
                batch = selection.batch
                compact = batch.gather([(batch, item.decision.row) for item in roots])
                for row, (item, depth, turn) in enumerate(
                    zip(roots, depth_scores, turn_scores, strict=True)
                ):
                    decision = item.decision
                    assert decision.bucket is not None
                    game = traces[decision.slot]
                    target = SearchTarget(
                        (compact, row),
                        item.root.viewer,
                        decision.prior,
                        decision.actions,
                        depth.values,
                        selection.actions[decision.slot],
                        decision.raw_value,
                        decision_index=len(game.actions),
                    )
                    pending[decision.slot].append(
                        ProbeRoot(
                            game.seed,
                            decision.bucket,
                            (target, replace(target, values=turn.values)),
                            decision.prefix_overflow,
                            (depth.truncated_decisions, turn.truncated_decisions),
                        )
                    )

            with profiler.track("live_step"):
                infos = step_search_games(base, vector, selection.actions, active)
            for slot, enabled in enumerate(active):
                if not enabled:
                    continue
                game = traces[slot]
                game.actions.append(selection.actions[slot])
                outcome = search_game_outcome(
                    base, buffers, slot, infos[slot], len(game.actions)
                )
                if outcome is None:
                    continue
                if outcome == "completed":
                    completed += 1
                    collected.extend(pending[slot])
                pending[slot].clear()
                active[slot] = False
    return collected, {"games_completed": completed, "search_fallbacks": fallbacks}


def measure_probe_teacher(
    teacher: SearchTeacher,
    roots: Sequence[ProbeRoot],
    fit_worlds: int,
    target_beta: float,
) -> tuple[FloatArray, dict[str, float | int]]:
    fit_horizon = int(teacher.turn_horizon is not None)
    gate = SEARCH_GATES[teacher.gate]
    gains = np.zeros((len(roots), 2))
    targets: list[SearchTarget] = []
    prefix_overflows = 0
    for row, root in enumerate(roots):
        if not gate(root.bucket):
            continue
        target = root.scores[fit_horizon]
        count = teacher.world_count(len(target.actions))
        if count > fit_worlds:
            raise ValueError("probe candidate needs more worlds than the fit prefix")
        fit = target.values[:count]
        targets.append(replace(target, values=fit))
        prefix_overflows += root.prefix_overflow
        for horizon, judge in enumerate(root.scores):
            gains[row, horizon] = held_out_q_gain(
                target.prior,
                target.actions,
                fit,
                judge.values[fit_worlds:],
                alpha=teacher.alpha,
                beta=target_beta,
            )
    metrics = {
        "roots": len(roots),
        "searched_roots": len(targets),
        "gate_skipped": len(roots) - len(targets),
        "searched_prefix_overflows": prefix_overflows,
        "reproducible_overrides": 0,
    }
    if targets:
        quality = search_target_quality(
            targets,
            alpha=teacher.alpha,
            target_beta=target_beta,
            entropy_betas=PROBE_ENTROPY_BETAS,
        )
        # This is split-half fit-prefix telemetry. The disjoint judge ranks candidates.
        quality["fit_split_half_q_gain"] = quality.pop("held_out_q_gain")
        metrics.update(quality)
    return gains, metrics


type ProbeQuality = dict[SearchTeacher, dict[str, float | int]]


def probe_quality(
    candidates: Sequence[SearchTeacher],
    incumbent: SearchTeacher,
    roots: Sequence[ProbeRoot],
    fit_worlds: int,
    target_beta: float,
) -> ProbeQuality:
    baseline, _ = measure_probe_teacher(incumbent, roots, fit_worlds, target_beta)
    seeds = [root.game_seed for root in roots]
    results = {}
    for teacher in candidates:
        gains, metrics = measure_probe_teacher(teacher, roots, fit_worlds, target_beta)
        if roots:
            for horizon, judge in enumerate(("depth", "end_of_turn")):
                gain, _ = paired_game_gain(gains[:, horizon].tolist(), seeds)
                paired, se = paired_game_gain(
                    (gains - baseline)[:, horizon].tolist(), seeds
                )
                metrics[f"{judge}_held_out_q_gain"] = gain
                metrics[f"{judge}_paired_q_gain"] = paired
                if se is not None:
                    metrics[f"{judge}_paired_q_gain_se"] = se
        results[teacher] = metrics
    return results


def held_probe_quality(path: Path) -> ProbeQuality:
    metrics = TypeAdapter(dict[str, float | int])
    return {
        SearchTeacher.model_validate(row["teacher"]): metrics.validate_python(
            {key: value for key, value in row.items() if key != "teacher"}
        )
        for row in RowTable.model_validate_json(path.read_bytes()).rows
    }


def timing_finalists(
    quality: ProbeQuality, incumbent: SearchTeacher
) -> list[SearchTeacher]:
    # The held table uses acting temperature for scoring. Use its matched
    # temperature slice to shortlist configurations for timing.
    by_gate: dict[str, list[tuple[SearchTeacher, float, float]]] = defaultdict(list)
    for teacher, row in quality.items():
        gain = row.get("end_of_turn_paired_q_gain", 0.0)
        se = row.get("end_of_turn_paired_q_gain_se")
        if (
            teacher != incumbent
            and teacher.beta == incumbent.beta
            and se is not None
            and gain > 2 * se
        ):
            by_gate[teacher.gate].append((teacher, gain, se))

    finalists = []
    for qualifiers in by_gate.values():
        _, best_gain, best_se = max(qualifiers, key=lambda entry: entry[1])
        # The held table lacks offer counts. Prefer a total budget for its
        # predictable cost across roots, then minimize the budget in its unit.
        teacher, _, _ = min(
            (entry for entry in qualifiers if best_gain - entry[1] <= 2 * best_se),
            key=lambda entry: (
                entry[0].rollouts is None,
                entry[0].world_count(1),
                -entry[1],
            ),
        )
        finalists.append(teacher)
    return finalists


def phase_metrics(metrics: dict[str, float | int]) -> dict[str, float]:
    return {
        f"probe/phase_seconds/{phase}": sum(
            value
            for key, value in metrics.items()
            if key.startswith("time/") and key.rsplit("/", 1)[-1] == phase
        )
        for phase in PROBE_PHASES
    }


def time_probe_cell(
    run: TrainingRun,
    window: SearchExit,
    learner: Learner[ActorCritic],
    ema: ActorCritic | None,
    *,
    check: Callable[[], None],
) -> dict[str, float | int]:
    device = window.self_play.device
    runtime.synchronize(device)
    runtime.reset_peak_memory(device)
    counts = Counts()
    started = perf_counter()
    with sample_resources(device) as resources:
        metrics, _ = search_exit_step(
            window,
            learner,
            ema,
            counts,
            np.random.default_rng(run.seed + MINIBATCH_SEED),
            seed=run.seed + COLLECTION_SEED,
            check=check,
            game_errors=GameErrorState(),
            label_entropy_betas=PROBE_ENTROPY_BETAS,
        )
        wall = perf_counter() - started
    return (
        metrics
        | phase_metrics(metrics)
        | {
            **{f"probe/{key}": value for key, value in resources.items()},
            "probe/cell_wall_seconds": wall,
            "probe/retained_labels_per_wall_second": metrics["exit/roots"] / wall,
            "probe/reproducible_overrides_per_wall_second": (
                metrics.get("labels/reproducible_overrides", 0) / wall
            ),
        }
    )


def fixture_probe_quality(
    run: TrainingRun,
    fixed: SearchExit,
    learner: Learner[ActorCritic],
    check: Callable[[], None],
) -> ProbeQuality:
    """Score a small shared-root cohort for the offline timing fixture."""
    base, incumbent = fixed.self_play, fixed.teacher
    end_of_turn = SearchTeacher(
        worlds=2, depth=3, turn_horizon=1, gate="no_mana_payment", beta=incumbent.beta
    )
    fit_worlds, judge_worlds = 4, 2
    started = perf_counter()
    profiler = Profiler()
    runtime.reset_peak_memory(base.device)
    with sample_resources(base.device) as resources:
        roots, collection = probe_quality_roots(
            fixed.model_copy(
                update={
                    "teacher": end_of_turn.model_copy(update={"gate": "all"}),
                    "search_probability": 1.0,
                }
            ),
            incumbent,
            learner,
            seed=run.seed + COLLECTION_SEED,
            worlds=fit_worlds + judge_worlds,
            roots_per_game=2,
            profiler=profiler,
            check=check,
        )
        runtime.synchronize(base.device)
        quality = probe_quality(
            (incumbent, end_of_turn),
            incumbent,
            roots,
            fit_worlds,
            fixed.target_learning.target_beta,
        )
        elapsed = perf_counter() - started
    clocks = {
        "updates": 0,
        "training_seconds": 0.0,
        "learner_transitions": 0,
    }
    run.log(
        profiler.flame_seconds()
        | phase_metrics(profiler.flame_seconds())
        | resource_metrics(base.device)
        | {
            "probe/stage": "quality",
            "probe/cell_wall_seconds": elapsed,
            "probe/fit_worlds": fit_worlds,
            "probe/judge_worlds": judge_worlds,
            "probe/quality_fit_beta": fixed.target_learning.target_beta,
            "probe/roots": len(roots),
            "probe/games_with_roots": len({root.game_seed for root in roots}),
            "probe/depth_rollout_truncated_decisions": sum(
                root.rollout_overflows[0] for root in roots
            ),
            "probe/end_of_turn_rollout_truncated_decisions": sum(
                root.rollout_overflows[1] for root in roots
            ),
            **{
                f"probe/{key}": value for key, value in (collection | resources).items()
            },
        },
        **clocks,
    )
    run.log_table(
        "probe/quality",
        [
            {"teacher": teacher.model_dump(mode="json"), **row}
            for teacher, row in sorted(
                quality.items(),
                key=lambda item: item[1].get("end_of_turn_paired_q_gain", 0.0),
                reverse=True,
            )
        ],
        **clocks,
    )
    return quality


def probe(config: Config) -> None:
    """Time a shortlist from Stage A at a common acting temperature."""
    incumbent = config.teacher if config.fixture else PROBE_INCUMBENT
    probability = 1.0 if config.fixture else PROBE_INCUMBENT_PROBABILITY

    with track(clocks=CLOCKS, config=config, strict=True) as run:
        base = settings(config)
        if not config.fixture:
            base = base.model_copy(update={"pretrained": run.input(WARM.name)})

        def check() -> None:
            if run.should_stop:
                raise Stopped()

        with device_settings(base), admit_policies(base, out=run.out) as policies:
            learner, ema = create(policies.loading_settings(base), seed=run.seed)
            assert isinstance(learner.agent, ActorCritic)
            assert ema is None or isinstance(ema, ActorCritic)
            initial = {
                name: tensor.detach().to("cpu", copy=True)
                for name, tensor in learner.agent.state_dict().items()
            }
            fixed = SearchExit(
                self_play=base,
                teacher=incumbent,
                search_streams=config.search_streams,
                batch_roots=None,
                target_learning=SearchTargetLearning(target_beta=config.target_beta),
            )
            quality = (
                fixture_probe_quality(run, fixed, learner, check)
                if config.fixture
                else held_probe_quality(run.input(PROBE_QUALITY.name))
            )

            finalists = timing_finalists(quality, incumbent)
            warmup = finalists[0] if finalists else incumbent
            cells = [warmup, incumbent, *finalists]
            saturation = bool(finalists) and not config.fixture
            best: tuple[float, SearchTeacher] | None = None
            for update in run.steps("updates", to=len(cells) + saturation):
                streams = config.search_streams
                is_saturation = update > len(cells)
                if is_saturation:
                    assert best is not None
                    teacher = best[1]
                    streams = config.search_streams // 2
                else:
                    teacher = cells[update - 1]
                # Keep compiled handles and restore the warm weights and optimizer state.
                learner.agent.load_state_dict(initial)
                if ema is not None:
                    ema.load_state_dict(initial)
                learner.optimizer.state.clear()
                metrics = time_probe_cell(
                    run,
                    fixed.model_copy(
                        update={
                            "teacher": teacher,
                            "search_probability": probability,
                            "search_streams": streams,
                        }
                    ),
                    learner,
                    ema,
                    check=check,
                )
                judge = quality[teacher]
                if 2 < update <= len(cells):
                    rate = metrics["probe/reproducible_overrides_per_wall_second"]
                    if best is None or rate > best[0]:
                        best = rate, teacher
                seconds = (
                    run.at("training_seconds") + metrics["coordinates/training_seconds"]
                )
                transitions = (
                    run.at("learner_transitions")
                    + metrics["coordinates/learner_transitions"]
                )
                run.log(
                    metrics
                    | {
                        "probe/stage": "timing",
                        "probe/teacher": teacher.model_dump(
                            mode="json", exclude_none=True
                        ),
                        "probe/search_probability": probability,
                        "probe/games_started": streams,
                        "probe/warmup": int(update == 1),
                        "probe/saturation": int(is_saturation),
                        "probe/quality_fit_beta": config.target_beta
                        if config.fixture
                        else incumbent.beta,
                        **{
                            f"probe/{key}": value
                            for key, value in judge.items()
                            if "_paired_q_gain" in key or "_held_out_q_gain" in key
                        },
                        "coordinates/wall_seconds": 3600 * run.at(RUNNING_HOURS),
                        "coordinates/updates": update,
                        "coordinates/training_seconds": seconds,
                        "coordinates/learner_transitions": transitions,
                    },
                    training_seconds=seconds,
                    learner_transitions=transitions,
                )


def training_jobs(
    revision: str | None = None, fixture: bool = False, probe: bool = False
) -> list[TrainingJob[Config]]:
    """Select the held-quality timing probe or the matched arms."""
    # Etude evaluates this file with runpy. Name the callable by its module so
    # the local fixture can import directly without freezing or shipping Git.
    from experiments.search_exit import Config, probe as run_probe, train

    root = str(tla_trophy.ROOT)
    inputs = () if fixture else (tla_trophy.corpus_input(), WARM)
    if probe and not fixture:
        inputs += (PROBE_QUALITY,)
    local = (
        (
            Variable(name="UV_WORKING_DIR", value=root),
            Variable(name="UV_NO_SYNC", value="1"),
        )
        if fixture
        else ()
    )
    jobs = []
    for arm in ("exit-pure",) if probe else ARMS:
        smoke = tla_trophy.smoke_config(
            Config,
            arm=arm,
            fixture=True,
            updates=2 if arm == "exit-hybrid" else 1,
            max_training_seconds=None,
            teacher=SearchTeacher(rollouts=4, depth=2, beta=0.02, prior_floor=0.01),
            search_streams=2,
            batch_roots=6,
        )
        jobs.append(
            TrainingJob(
                name="throughput-finalists" if probe else arm,
                train=run_probe if probe else train,
                config=smoke if fixture else Config(arm=arm),
                smoke=smoke if fixture else None,
                repo=None if fixture else root,
                revision=revision,
                seeds=SEEDS[:1] if fixture or probe else SEEDS,
                inputs=inputs,
                setup=None if fixture else machine_setup(" --extra artifacts"),
                extras=() if fixture else ("artifacts",),
                environment=local
                + tuple(
                    Variable(name=name, value=str(smoke.threads if fixture else 2))
                    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                max_hours=2.0 if probe else 4.5,
                max_usd=PROBE_TIMING_MAX_USD if probe else TRAINING_MAX_USD,
                max_attempts=1 if fixture or probe else 2,
                resources=tla_trophy.DEFAULT_TRAINING_RESOURCES,
            )
        )
    return jobs


def checkpoint_at(line: Line, seconds: float) -> CheckpointRef | None:
    """Seat a trained save only after the line has ended and covered the target."""
    if not line.ended:
        return None
    timed = [
        (ref.at["training_seconds"], ref)
        for ref in line.checkpoints
        if ref.at.get("updates", 0) > 0 and "training_seconds" in ref.at
    ]
    if not any(elapsed >= seconds for elapsed, _ in timed):
        return None
    return min(timed, key=lambda item: (abs(item[0] - seconds), item[0]))[1]


def study_lines(state: ExperimentState) -> dict[tuple[str, int], Line]:
    """Keep continuation saves together and never mix distinct learner lines."""
    grid = {}
    for line in state.lines:
        if line.role != "policy" or line.launch not in ARMS or line.seed not in SEEDS:
            continue
        key = (line.launch, line.seed)
        if key in grid:
            raise ValueError(
                f"multiple ExIt lines for {line.launch}@{line.seed}; "
                "point --source at the matched training cohort"
            )
        grid[key] = line
    return grid


def raw_strength_job(
    refs: dict[Arm, CheckpointRef],
    *,
    pools: Input,
    environment: Environment,
    seed: int,
    seconds: float,
    warm_anchor: bool,
) -> EvalJob:
    """One shard holds all pairings for a seed at a shared time milestone."""
    name = f"raw-{seconds:g}s-s{seed}"
    warm = CheckpointPlayer(name="warm", checkpoint=WARM_CHECKPOINT)
    native = tla_trophy_deals.trophy_heuristic(HEURISTIC_VERSION)
    control, pure, hybrid = (
        CheckpointPlayer(name=arm, checkpoint=refs[arm]) for arm in ARMS
    )
    comparisons: list[tuple[CheckpointPlayer, CheckpointPlayer | Code]] = [
        (pure, control),
        (hybrid, control),
        (hybrid, pure),
        *(
            (player, opponent)
            for player in (control, pure, hybrid)
            for opponent in (warm, native)
        ),
    ]
    if warm_anchor:
        comparisons.append((warm, native))
    seatings = []
    for player, opponent in comparisons:
        label = f"{player.name}-vs-{opponent.name}"
        seatings.extend(
            Seating(
                name=f"{label}-deal-{index}",
                players=(player, opponent),
                config=tla_trophy_deals.held_out_deal(index, "bf16"),
                games=1,
                tags=(label,),
            )
            for index in RAW_DEALS
        )
    return EvalJob(
        play_batch=tla_trophy_deals.play_batch,
        workers=1,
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
            Variable(name="OMP_NUM_THREADS", value="1"),
            Variable(name="MKL_NUM_THREADS", value="1"),
            Variable(name="MANABOT_EXIT_RAW_SHARD", value=name),
        ),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=2.0,
        max_usd=RAW_SHARD_USD,
        max_attempts=1,
        resources=DEFAULT_EVAL_RESOURCES,
    )


class LensEndpoints(StrictModel):
    checkpoints: tuple[CheckpointPlayer, ...]


def play_value_lens(match: Match[LensCapture]) -> Result:
    """A single delivery holds one shared pack and every endpoint's score."""
    parent, candidates = map(restore, match.players)
    assert isinstance(parent, CheckpointPlayer) and isinstance(
        candidates, LensEndpoints
    )
    capture = LensCapture.model_validate(match.config)
    decks = tuple(map(tla_trophy.deck, tla_trophy.playable("held_out")))
    device = select_device()
    precision = "bf16" if device == "cuda" else "float32"

    def load(player: CheckpointPlayer) -> PolicyEvaluator[V11Policy]:
        return load_evaluator(
            player.checkpoint.path, precision, device=device, compiled=False
        )

    policy = load(parent)
    execution = policy.execution
    pack, failures = capture_root_pack(
        policy, checkpoint_digest(parent.checkpoint), (decks,), capture
    )
    if len(pack.roots) != capture.roots:
        raise ValueError(
            f"captured {len(pack.roots)}/{capture.roots} roots: {dict(failures)}"
        )
    body = pack.model_dump_json().encode()
    pack_sha = sha256(body).hexdigest()
    (warm,) = score_root_pack(
        policy, pack, streams=capture.streams, continuations=("parent",)
    ).values()
    del policy
    # For warm, the fixed halves already came from its own raw policy.
    reports = [
        (parent, {"parent": warm, "self": warm}),
        *(
            (
                player,
                score_root_pack(
                    load(player),
                    pack,
                    streams=capture.streams,
                    continuations=("parent", "self"),
                ),
            )
            for player in candidates.checkpoints
        ),
    ]
    rows: list[Row] = [
        {
            "seat": 0 if player is parent else 1,
            "arm": player.name,
            "seed": player.checkpoint.policy.seed,
            "update": player.checkpoint.at["updates"],
            "training_seconds": player.checkpoint.at.get("training_seconds", 0),
            "checkpoint_sha256": checkpoint_digest(player.checkpoint),
            "pack_sha256": pack_sha,
            "continuations": mode,
            "slice": name,
            "roots": report.roots,
            "critic_reads": report.critic_reads,
            "pilot_rollouts": report.pilot_rollouts,
            "scoring_rollouts": report.scoring_rollouts,
            "failed_pilot_rollouts": report.failed_pilot_rollouts,
            "failed_scoring_rollouts": report.failed_scoring_rollouts,
            "n": metrics.n,
            **{
                key: float(value) if isfinite(value) else None
                for key, value in asdict(metrics).items()
                if key != "n"
            },
        }
        for player, modes in reports
        for mode, report in modes.items()
        for name, metrics in report.slices.items()
    ]
    return Result(
        tables={"value_lens": rows},
        blobs=(body,),
        execution={"inference": asdict(execution), "capture_failures": dict(failures)},
    )


def value_lens_job(refs: dict[tuple[str, int], CheckpointRef], pools: Input) -> EvalJob:
    # An authored seat carries the six checkpoint leaves. Etude verifies and
    # relocates them together with the separately seated parent.
    from experiments.search_exit import LensEndpoints, play_value_lens

    eval_dir = Path(tla_trophy_deals.__file__).parent
    sources = [
        *tla_trophy_deals.scoring_sources(),
        Path(__file__).resolve(),
        eval_dir / "policy_games.py",
        eval_dir / "value_lens.py",
    ]
    return EvalJob(
        play=play_value_lens,
        workers=1,
        tournament=Benchmark(
            name=LENS,
            environment=Environment(
                name=LENS,
                files=source_bundle_sha256(sources),
                config={
                    "pools": pools.sha256,
                    "decklists": "closed",
                    "precision": "bf16",
                    "card_digest": managym.world_identity()["card_digest"],
                },
            ),
            seatings=(
                Seating(
                    name=LENS,
                    players=(
                        CheckpointPlayer(name="warm", checkpoint=WARM_CHECKPOINT),
                        LensEndpoints(
                            checkpoints=tuple(
                                CheckpointPlayer(name=arm, checkpoint=refs[arm, seed])
                                for arm in ARMS
                                for seed in SEEDS
                            )
                        ),
                    ),
                    config=LensCapture(games=160, roots=128, streams=32),
                    games=1,
                ),
            ),
        ),
        inputs=(pools,),
        environment=(
            Variable(name="MANABOT_EVAL_DEVICE", value="cuda"),
            Variable(name="RAYON_NUM_THREADS", value="1"),
            Variable(name="OMP_NUM_THREADS", value="1"),
            Variable(name="MKL_NUM_THREADS", value="1"),
            Variable(name="MANABOT_EXIT_LENS_SHARD", value=LENS),
        ),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=2.0,
        max_usd=LENS_USD,
        max_attempts=1,
        resources=DEFAULT_EVAL_RESOURCES,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Freeze same-seed raw comparisons and each endpoint's own search lift."""
    grid = study_lines(state)
    if len(grid) != len(ARMS) * len(SEEDS) or any(
        not line.ended for line in grid.values()
    ):
        return []
    pools = tla_trophy.corpus_input()
    raw_environment = tla_trophy_deals.trophy_environment(pools.sha256)
    teacher = Config(arm="exit-pure").teacher
    params: dict[str, JsonValue] = {
        "beta": teacher.beta,
        "depth": teacher.depth,
        "gate": teacher.gate,
    }
    if teacher.worlds is not None:
        params["worlds"] = teacher.worlds
    if teacher.turn_horizon is not None:
        params["turns"] = teacher.turn_horizon
    search_arm = search_benchmark.SearchArm(
        algorithm="flat_mirror", budget=teacher.rollouts, params=params
    )
    jobs: list[EvalJob] = []
    for seconds in (ACTIVE_SECONDS / 2, ACTIVE_SECONDS):
        selected = {
            key: ref
            for key, line in grid.items()
            if (ref := checkpoint_at(line, seconds)) is not None
        }
        if len(selected) != len(ARMS) * len(SEEDS):
            continue
        jobs.extend(
            raw_strength_job(
                {arm: selected[arm, seed] for arm in ARMS},
                pools=pools,
                environment=raw_environment,
                seed=seed,
                seconds=seconds,
                warm_anchor=seconds == ACTIVE_SECONDS and seed == SEEDS[0],
            )
            for seed in SEEDS
        )
        if seconds != ACTIVE_SECONDS:
            continue
        jobs.append(value_lens_job(selected, pools))
        environment = search_benchmark.search_environment()
        for arm, ref in (
            *((arm, selected[arm, SEEDS[0]]) for arm in ARMS),
            ("warm", WARM_CHECKPOINT),
        ):
            jobs.extend(
                search_benchmark.search_eval_jobs(
                    deployment=search_benchmark.SearchDeployment(
                        name=arm,
                        checkpoint=ref,
                        device="cuda",
                        precision="bf16",
                        search_execution=search_benchmark.SearchExecution(
                            placement="rp-l40s-s6", threads=1
                        ),
                    ),
                    environment=environment,
                    play=search_benchmark.play_search_match,
                    arms=(search_arm,),
                    panel="screen",
                    pass_id="exit",
                    max_hours=2.0,
                    max_usd=SEARCH_SHARD_USD,
                    resources=DEFAULT_EVAL_RESOURCES,
                )
            )
    return jobs


def report() -> Report:
    # The held-deal readout handles scores. Default Etude curves would draw
    # partial panels and would not pool the same deal index across seeds.
    return Report(
        title="Can search teach the warm policy faster than self-play?",
        summary=(
            "The 16-world end-of-turn cells kept 5.43 and 6.29 labels per wall "
            "second versus 4.49 for the incumbent. The override gate compared "
            "different acting temperatures (0.410 and 0.472 versus 0.558 "
            "overrides per wall second). The verdict is deferred pending "
            "matched timing at the label temperature and a choice of judge horizon."
        ),
        tier="experiment",
        verdict="deferred",
        tags=("search", "expert-iteration", "tla"),
        revisit=(
            "matched-temperature timing",
            "judge horizon",
            "rollout forward profile",
        ),
        body=markdown_file(
            "reports/search_exit.md",
            section="Can search teach the warm policy faster than self-play?",
            include_heading=False,
        ),
        clock="training_seconds",
        evals=(),
        perf=PERF,
        ml=ML,
        other_metrics=True,
    )


def strength_cell(scores: Sequence[dict[int, float]], deals: range) -> str:
    """Count and resample complete deal blocks, averaging seeds within a block."""
    complete = [
        fmean(row[deal] for row in scores)
        for deal in deals
        if all(deal in row for row in scores)
    ]
    if len(complete) != len(deals):
        return f"Pending ({len(complete)}/{len(deals)})"
    draws = np.random.default_rng(269660).integers(
        len(deals), size=(10_000, len(deals))
    )
    ci = bootstrap_mean_interval(complete, draws)
    return f"{ci.mean:.1%} [{ci.lower:.1%}, {ci.upper:.1%}]"


def _held_sources(
    source: str, folders: Sequence[str]
) -> Iterator[tuple[RunListing, list[tuple[str, TournamentRun]]]]:
    """Index sibling tournaments together and keep different launches isolated."""
    storage = storage_from_uri(source)
    members = defaultdict(list)
    for folder in folders:
        parent, _, member = folder.rstrip("/").rpartition("/")
        members[parent].append(member)

    names = set()
    for parent, siblings in members.items():
        scope = f"{parent}/" if parent else ""
        scoped = storage_from_uri(storage.uri(scope)) if scope else storage
        objects = {}
        tournaments = {}
        for member in siblings:
            folder = f"{member}/"
            versioned = scoped.versions(folder)
            manifest = folder + "tournament.json"
            if manifest not in versioned:
                raise ValueError(f"no held tournament in {scope}{folder}")
            tournament = TournamentRun.model_validate_json(scoped.get(manifest))
            name = tournament.tournament.name
            if name in names:
                raise ValueError(
                    f"choose only one physical delivery for {name} ({member})"
                )
            names.add(name)
            objects.update(versioned)
            tournaments[name] = (member, tournament)
        yield (
            RunListing(scoped, objects),
            [tournaments[name] for name in sorted(tournaments)],
        )


def _lens_readout(db: "DuckDBPyConnection", member: str, match_key: str) -> list[str]:
    columns = {
        name
        for (name,) in db.execute(
            "select column_name from information_schema.columns "
            "where table_schema = 'main' and table_name = 'value_lens'"
        ).fetchall()
    }
    if not columns:
        return []
    # Etude omits a column if every value in it is null.
    gap, se = (key if key in columns else "null" for key in ("gap_mse", "gap_mse_se"))
    rows = db.execute(
        f"""
        select arm, seed, training_seconds, continuations, n, {gap}, {se},
               critic_reads, roots, failed_pilot_rollouts, pilot_rollouts,
               failed_scoring_rollouts, scoring_rollouts, pack_sha256
        from value_lens lens join runs r using (run)
        where (lens.run = ? or r.name = ?) and lens.match = ? and slice = ? and exists (
            select 1 from matches m
            where m.run = lens.run and m.match = lens.match and m.state = 'done'
        )
        order by arm, seed, continuations
        """,
        [member, member, match_key, "contested midgame (T2-7)"],
    ).fetchall()
    lines = []
    for (
        arm,
        seed,
        active,
        mode,
        n,
        gap,
        se,
        reads,
        roots,
        failed_pilot,
        pilot,
        failed_score,
        scoring,
        _,
    ) in rows:
        mean, error = ("—" if value is None else f"{value:.5f}" for value in (gap, se))
        lines.append(
            f"| {arm} | {seed} | {active:.1f} | {mode} | {n} | {mean} | {error} | "
            f"{reads}/{roots} | {failed_pilot}/{pilot} | {failed_score}/{scoring} |"
        )
    if rows:
        (pack_sha,) = {row[-1] for row in rows}
        lines.extend(("", f"RootPack SHA-256 `{pack_sha}`."))
    return lines


def held_readout(*, source: str, folders: Sequence[str]) -> str:
    """Read only named physical deliveries, never a newer run of the same match."""
    from etude.eval.query import statsdb

    raw = defaultdict(dict)
    search = {}
    checkpoints = {}
    lens = []
    first_deal_seed = tla_trophy_deals.held_out_deal(0).seed
    for score_source, tournaments in _held_sources(source, folders):
        with statsdb("search_exit", score_source) as db:
            for member, tournament in tournaments:
                name = tournament.tournament.name
                schedule = assemble([tournament]).schedule()
                if name == LENS:
                    (call,) = schedule
                    lens = _lens_readout(db, member, call.match.key)
                    continue
                if not (name.startswith("raw-") or "-screen-exit-" in name):
                    raise ValueError(f"not an ExIt comparison: {name}")
                deliveries = read_endpoint_deals(
                    [call.match for call in schedule],
                    db=db,
                    run=member,
                    environment=tournament.tournament.environment,
                )
                if name.startswith("raw-"):
                    _, time, seed = name.split("-")
                for deal in deliveries:
                    first, second = deal.match.players
                    index = deal.match.config["seed"] - first_deal_seed
                    for player in (first, second):
                        if isinstance(player, CheckpointPlayer):
                            ref = player.checkpoint
                            checkpoints[
                                (ref.policy.job, ref.policy.seed, ref.at["updates"])
                            ] = ref
                    if name.startswith("raw-"):
                        panel = raw[time, first.name, second.name].setdefault(
                            int(seed[1:]), {}
                        )
                    else:
                        panel = search.setdefault(name, {})
                    if deal.score is not None:
                        panel[index] = deal.score

    lines = [
        "## Closed-deck raw strength",
        "",
        "Score of the first player, with 95% intervals over whole deals.",
        "",
        "| Target | First | Rival | Seed 79101 | Seed 79102 | Pooled |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (time, first, rival), seeds in sorted(raw.items()):
        a, b = (seeds.get(seed, {}) for seed in SEEDS)
        if first == "warm":
            lines.append(
                f"| {time} | {first} | {rival} | {strength_cell([a], RAW_DEALS)} | — | — |"
            )
        else:
            one = strength_cell([a], RAW_DEALS)
            two = strength_cell([b], RAW_DEALS)
            pooled = strength_cell([a, b], RAW_DEALS)
            if all(deal in a and deal in b for deal in RAW_DEALS) and (
                (fmean(a[deal] for deal in RAW_DEALS) - 0.5)
                * (fmean(b[deal] for deal in RAW_DEALS) - 0.5)
                < 0
            ):
                pooled += " (preliminary, seeds disagree)"
            lines.append(f"| {time} | {first} | {rival} | {one} | {two} | {pooled} |")
    if not raw:
        lines.append("\nNo raw tournaments selected.")

    lines.extend(
        (
            "",
            "## Open-deck search screen (preliminary)",
            "",
            "| Comparison | Score [95% interval] |",
            "| --- | --- |",
            *(
                f"| {name} | {strength_cell([scores], search_benchmark.SCREEN)} |"
                for name, scores in sorted(search.items())
            ),
        )
    )
    if not search:
        lines.append("\nNo search tournaments selected.")

    lines.extend(
        (
            "",
            "## Value Lens on contested turns 2–7",
            "",
            "| Arm | Seed | Active s | Continuations | n | GapMSE | SE | Critic reads | Censored pilot | Censored scoring |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    lines.extend(lens or ["\nNo Value Lens delivery selected."])

    lines.extend(
        (
            "",
            "## Seated strength checkpoints",
            "",
            "| Job | Seed | Update | Active s | Raw checkpoint SHA-256 |",
            "| --- | ---: | ---: | ---: | --- |",
            *(
                f"| {job} | {seed} | {update} | {ref.at.get('training_seconds', 0):.1f} | `{ref.artifact.sha256}` |"
                for (job, seed, update), ref in sorted(checkpoints.items())
            ),
        )
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=held_readout.__doc__)
    parser.add_argument("--source", required=True, help="Etude store root")
    parser.add_argument(
        "folders", nargs="+", help="physical tournament folders relative to the store"
    )
    args = parser.parse_args()
    print(held_readout(source=args.source, folders=args.folders))
