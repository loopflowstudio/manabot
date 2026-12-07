"""Calibrate search distillation, then compare it with hot-LR self-play."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
import resource
from statistics import fmean
import sys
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
from etude.report import Report
from etude.run import RunListing
from etude.spec import Input, Variable
from etude.stopping import Stopped
from etude.storage import storage_from_uri
from etude.train.tracking import track
import numpy as np
from pydantic import Field

from manabot.backends.inference import load_evaluator, select_device
from manabot.backends.torch import runtime
from manabot.backends.torch.policy import ActorCritic
from manabot.eval import search_benchmark, tla_trophy_deals
from manabot.eval.agents import checkpoint_digest
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.tla_control import read_endpoint_deals
from manabot.eval.value_lens import LensCapture, capture_root_pack, score_root_pack
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.inference import PolicyEvaluator, V11Policy
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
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
import managym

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
    teacher: SearchTeacher = SearchTeacher(
        rollouts=64,
        depth=12,
        alpha=0.02,
        beta=0.02,
        prior_floor=0.01,
    )
    search_probability: float = Field(default=0.25, gt=0, le=1)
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


def probe(config: Config) -> None:
    """Time one grid in one rental, rewinding to the same warm policy each cell."""
    budgets = (4, 6) if config.fixture else (32, 64, 128, 256)
    # Balance approximate label counts by reducing the number of whole games,
    # not by cutting off search partway through games in denser cells.
    cohorts = (
        ((1.0, config.search_streams),)
        if config.fixture
        else ((0.1, 64), (0.25, 32), (0.5, 16), (1.0, 8))
    )
    grid = tuple(product(budgets, cohorts))
    # One real collection/learn window to warm both compiled paths. Retain
    # its timings, but keep it out of operating-point comparisons.
    cells = ((grid[0] if config.fixture else (64, cohorts[1])), *grid)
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
                budget, (probability, games) = cells[update - 1]
                streams = min(games, config.search_streams)
                teacher = config.teacher.model_copy(
                    update={
                        "rollouts": budget,
                        "worlds": None,
                    }
                )
                window = SearchExit(
                    self_play=base,
                    teacher=teacher,
                    search_probability=probability,
                    search_streams=streams,
                    batch_roots=None,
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
                        "probe/games_started": streams,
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
            teacher=SearchTeacher(rollouts=4, depth=2, beta=0.02, prior_floor=0.01),
            search_streams=2,
            batch_roots=6,
        )
        jobs.append(
            TrainingJob(
                name="throughput-probe" if probe else arm,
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
    # The held-deal readout handles scores. Default Etude curves would draw
    # partial panels and would not pool the same deal index across seeds.
    return Report(
        clock="training_seconds", evals=(), perf=PERF, ml=ML, other_metrics=True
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
