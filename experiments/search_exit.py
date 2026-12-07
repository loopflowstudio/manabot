"""Calibrate search distillation, then compare it with hot-LR self-play."""

from decimal import Decimal
from itertools import product
import resource
import sys
from time import perf_counter
from typing import Literal, get_args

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
from etude.records import RUNNING_HOURS, ArtifactRef
from etude.report import Report
from etude.spec import Input, Variable
from etude.stopping import Stopped
from etude.train.tracking import track
import numpy as np
from pydantic import Field

from manabot.backends.torch import runtime
from manabot.backends.torch.policy import ActorCritic
from manabot.eval import search_benchmark, tla_trophy_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.experiment.setup import machine_setup
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.search_exit import SearchExit, search_exit, search_exit_step
from manabot.training.loops.self_play import (
    CLOCKS,
    COLLECTION_SEED,
    MINIBATCH_SEED,
    Counts,
    SelfPlay,
    create,
    device_settings,
    self_play,
)
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy, GameErrorState
from manabot.training.state.policy_sources import admit_policies
from manabot.training.updates.search_target import SearchTargetLearning

Arm = Literal["pure-rl", "exit-pure", "exit-hybrid"]
ARMS: tuple[Arm, ...] = get_args(Arm)
SEEDS = (79101, 79102)
ACTIVE_SECONDS = 9000.0
RAW_DEALS = range(64)
RAW_SHARD_USD = Decimal("0.45")
SEARCH_SHARD_USD = Decimal("0.40")
PROBE_ENTROPY_BETAS = (0.02, 0.1, 0.3, 1.0)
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
    search: LocalSearchConfig = LocalSearchConfig(
        rollouts=64,
        depth=12,
        alpha=0.02,
        beta=0.02,
        prior_floor=0.01,
        full_probability=0.25,
    )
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
                    search=config.search,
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


def probe(config: Config) -> None:
    """Time one grid in one rental, rewinding to the same warm policy each cell."""
    budgets = (4, 6) if config.fixture else (32, 64, 128, 256)
    probabilities = (1.0,) if config.fixture else (0.1, 0.25, 0.5, 1.0)
    grid = tuple(product(budgets, probabilities))
    # One real collection/learn window to warm both compiled paths. Retain
    # its timings, but keep it out of operating-point comparisons.
    cells = ((grid[0] if config.fixture else (64, 0.25)), *grid)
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
            for update in run.steps("updates", to=len(cells)):
                budget, probability = cells[update - 1]
                search = config.search.model_copy(
                    update={
                        "rollouts": budget,
                        "worlds": None,
                        "full_probability": probability,
                    }
                )
                window = SearchExit(
                    self_play=base,
                    search=search,
                    search_streams=config.search_streams,
                    batch_roots=config.batch_roots,
                    target_learning=SearchTargetLearning(
                        target_beta=config.target_beta
                    ),
                )
                if update > 1:
                    # Preserve the compiled handles, not weights or momentum
                    # from a previous cell. Reuse the same seed for the deals.
                    learner.agent.load_state_dict(initial)
                    if ema is not None:
                        ema.load_state_dict(initial)
                    learner.optimizer.state.clear()
                runtime.synchronize(base.device)
                runtime.reset_peak_memory(base.device)
                counts = Counts()
                started = perf_counter()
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
                seconds = run.at("training_seconds") + counts.training_seconds
                transitions = run.at("learner_transitions") + counts.learner_transitions
                wall = perf_counter() - started
                run.log(
                    metrics
                    | {
                        "probe/rollouts": budget,
                        "probe/search_probability": probability,
                        "probe/warmup": int(update == 1),
                        "probe/cell_wall_seconds": wall,
                        "probe/peak_process_rss_bytes": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss
                        * (1 if sys.platform == "darwin" else 1024),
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
    """Select the calibration grid or the matched arms, with offline CPU fixtures."""
    # Etude evaluates this file with runpy. Name the callable by its module so
    # the local fixture can import directly without freezing or shipping Git.
    from experiments.search_exit import Config, probe as run_probe, train

    root = str(tla_trophy.ROOT)
    inputs = () if fixture else (tla_trophy.corpus_input(), WARM)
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
            search=LocalSearchConfig(rollouts=4, depth=2, beta=0.02, prior_floor=0.01),
            search_streams=2,
            batch_roots=6,
        )
        jobs.append(
            TrainingJob(
                name="throughput-probe" if probe else arm,
                train=run_probe if probe else train,
                config=smoke
                if fixture
                else Config(arm=arm, **({"batch_roots": 256} if probe else {})),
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
                max_hours=2.0 if probe else 3.0,
                max_usd=2.0 if probe else 1.8,
                max_attempts=1 if fixture or probe else 2,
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
                    arms=(
                        search_benchmark.SearchArm(
                            algorithm="flat_mirror",
                            budget=32,
                            params={"beta": 0.02, "depth": 12},
                        ),
                    ),
                    panel="screen",
                    pass_id="exit",
                    max_hours=2.0,
                    max_usd=SEARCH_SHARD_USD,
                )
            )
    return jobs


def report() -> Report:
    return Report(clock="training_seconds", perf=PERF, ml=ML, other_metrics=True)
