"""Measure locked-teacher ExIt throughput and compare hourly raw strength on TLA."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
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
    TournamentRun,
    assemble,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.records import RUNNING_HOURS, ArtifactRef
from etude.report import Report, markdown_file
from etude.run import RunListing
from etude.spec import Input, Resources, Variable
from etude.stopping import Stopped
from etude.storage import storage_from_uri
from etude.train.tracking import TrainingRun, track
import numpy as np
from pydantic import Field
from torch._dynamo.utils import (
    clear_compilation_metrics,
    counters,
    get_compilation_metrics,
)

from manabot.backends.torch import runtime
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.policy import ActorCritic
from manabot.eval import tla_trophy_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.results import bootstrap_mean_interval
from manabot.eval.tla_control import DEFAULT_EVAL_RESOURCES, read_endpoint_deals
from manabot.experiment.setup import machine_setup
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
    sample_resources,
    self_play,
)
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy, GameErrorState
from manabot.training.state.policy_sources import admit_policies
from manabot.training.updates.search_target import SearchTargetLearning
import managym

Arm = Literal["pure-rl", "exit-pure", "exit-hybrid"]
Cohort = Literal["u400", "u1600"]
ARMS: tuple[Arm, ...] = get_args(Arm)
COHORTS: tuple[Cohort, ...] = get_args(Cohort)
PROBE_SEED = 79101
CONTROL_SEED = 79102
SEED = 79103
HOUR = 3600
ACTIVE_SECONDS = 6 * HOUR
RAW_DEALS = range(64)
# 14 hourly shards fund one grouped rental when scoring on hosted GPU; local M4
# Max MLX scoring is used when remaining hosted budget is tight.
RAW_SHARD_USD = Decimal("0.30")
PROBE_MAX_USD = Decimal("6.10")
# Dollar-only packed cap (max_hours=None): 4 ExIt arms x 1.15 = 4.60 pools into
# ~4.22h on one rp-l40s-s6 ($1.09/h), staying strictly under the $25.00 cap
# alongside the completed pure-rl@79102 baselines (~$20.10 committed).
TRAINING_MAX_USD = Decimal("1.15")
TRAINING_RESOURCES = Resources(vram_gb=10, ram_gb=9, vcpus=2)  # probe peak 5.1 GiB RSS, 8.9 GiB VRAM
TEACHER = SearchTeacher(
    worlds=16,
    depth=48,
    turn_horizon=1,
    gate="no_mana_payment",
    beta=0.05,
    rollout_mana_payment="manual",
)


def arm_seed(arm: Arm) -> int:
    return CONTROL_SEED if arm == "pure-rl" else SEED


@dataclass(frozen=True)
class ProbeCell:
    search_streams: int
    forward_rows: int
    rollout_mana_payment: managym.ManaPayment


PROBE_CELLS = (
    ProbeCell(64, 512, "manual"),
    ProbeCell(64, 512, "auto"),
    ProbeCell(64, 1024, "auto"),
    ProbeCell(128, 1024, "auto"),
    ProbeCell(256, 2048, "auto"),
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


def anchor(
    experiment: str, job: str, seed: int, update: int, sha256: str, size: int
) -> CheckpointRef:
    name = f"out/policies/{update:08d}-raw.safetensors"
    return CheckpointRef(
        experiment=experiment,
        job=job,
        seed=seed,
        name=name,
        at={"updates": update},
        artifact=ArtifactRef(
            uri=f"r2://manabot/jobs/{experiment}/{job}@{seed}/{name}",
            sha256=sha256,
            size_bytes=size,
        ),
    )


ANCHORS: dict[Cohort, CheckpointRef] = {
    "u400": anchor(
        "tla_w384l8_promotion",
        "w384l8-qk",
        40902,
        400,
        "6eea03deb735348435628c6739cb8029d751e2e3df5d5d74dae221964c248394",
        106_311_770,
    ),
    "u1600": anchor(
        "g4_champion_credit",
        "champion-u4000",
        65501,
        1600,
        "71c317f6796c133c38cc3b9107aa528200661f24fd9af5060ba53478ae9cdbba",
        121_280_178,
    ),
}


def anchor_input(cohort: Cohort) -> Input:
    artifact = ANCHORS[cohort].artifact
    assert artifact.sha256 is not None and artifact.size_bytes is not None
    return Input(
        name=f"anchor-{cohort}.safetensors",
        key=f"sha256/{artifact.sha256}",
        sha256=artifact.sha256,
        size_bytes=artifact.size_bytes,
        uri=artifact.uri,
    )


class Config(tla_trophy.Config):
    arm: Arm
    cohort: Cohort = "u1600"
    fixture: bool = False
    updates: int = Field(default=10_000, ge=1)
    checkpoint_every: int | None = Field(default=None, ge=1)
    checkpoint_every_seconds: float | None = Field(
        default=HOUR, gt=0, allow_inf_nan=False
    )
    rows: int = Field(default=256, ge=1)
    workers: int = Field(default=TRAINING_RESOURCES.vcpus, ge=1)
    max_training_seconds: float | None = Field(
        default=ACTIVE_SECONDS, gt=0, allow_inf_nan=False
    )
    teacher: SearchTeacher = TEACHER
    search_probability: float = Field(default=0.50, gt=0, le=1)
    search_streams: int = Field(default=128, ge=1)
    forward_rows: int = Field(default=1024, ge=1)
    batch_roots: int | None = Field(default=2048, ge=1)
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
            "checkpoint_every_seconds": config.checkpoint_every_seconds,
            "checkpoint_learner": False,
            "run_settings": config.run_settings,
        }
    )


def exit_settings(config: Config, base: SelfPlay) -> SearchExit:
    return SearchExit(
        self_play=base,
        teacher=config.teacher,
        search_probability=config.search_probability,
        search_streams=config.search_streams,
        forward_rows=config.forward_rows,
        batch_roots=config.batch_roots,
        target_learning=SearchTargetLearning(target_beta=config.target_beta),
        hybrid_rl_steps=config.hybrid_rl_steps if config.arm == "exit-hybrid" else 0,
    )


def train(config: Config) -> None:
    with track(clocks=CLOCKS, config=config, strict=True) as run:
        base = settings(config)
        if not config.fixture:
            base = base.model_copy(
                update={"pretrained": run.input(anchor_input(config.cohort).name)}
            )
        time_cap = config.max_training_seconds
        if config.arm == "pure-rl":
            self_play(base, run, updates=config.updates, max_training_seconds=time_cap)
        else:
            search_exit(
                exit_settings(config, base),
                run,
                updates=config.updates,
                max_training_seconds=time_cap,
            )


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
    frames = counters["frames"]["total"]
    clear_compilation_metrics()
    with sample_resources(device) as resources:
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
        )
        wall = perf_counter() - started
    return (
        metrics
        | phase_metrics(metrics)
        | {
            **{f"probe/{key}": value for key, value in resources.items()},
            "probe/cell_wall_seconds": wall,
            "probe/labels_per_update": metrics["exit/roots"],
            "probe/updates_per_hour": HOUR / wall,
            "probe/dynamo_frames": counters["frames"]["total"] - frames,
            "probe/dynamo_recompiles": sum(
                item.recompile_reason is not None for item in get_compilation_metrics()
            ),
            "probe/nonfinite_steps": 0,
            "probe/retained_labels_per_wall_second": metrics["exit/roots"] / wall,
            "probe/reproducible_overrides_per_wall_second": (
                metrics.get("labels/reproducible_overrides", 0) / wall
            ),
        }
    )


def probe(config: Config) -> None:
    """Warm the compiled learner, then time matched single-cohort updates."""
    if config.fixture:
        cells = tuple(
            ProbeCell(config.search_streams, config.forward_rows, mode)
            for mode in ("manual", "auto")
        )
    else:
        cells = PROBE_CELLS
    with track(clocks=CLOCKS, config=config, strict=True) as run:
        base = settings(config)
        if not config.fixture:
            base = base.model_copy(
                update={"pretrained": run.input(anchor_input(config.cohort).name)}
            )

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
            optimizer = deepcopy(learner.optimizer.state_dict())
            # create() starts EMA at the learner weights.
            fixed = exit_settings(config, base).model_copy(update={"batch_roots": None})
            timed = (cells[0], *cells)
            for update in run.steps("updates", to=len(timed)):
                cell = timed[update - 1]
                learner.agent.load_state_dict(initial)
                if ema is not None:
                    ema.load_state_dict(initial)
                learner.optimizer.load_state_dict(optimizer)
                teacher = fixed.teacher.model_copy(
                    update={"rollout_mana_payment": cell.rollout_mana_payment}
                )
                window = fixed.model_copy(
                    update={
                        "teacher": teacher,
                        "search_streams": cell.search_streams,
                        "forward_rows": cell.forward_rows,
                    }
                )
                metrics = time_probe_cell(run, window, learner, ema, check=check)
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
                        "probe/teacher": teacher.model_dump(
                            mode="json", exclude_none=True
                        ),
                        "probe/search_probability": window.search_probability,
                        "probe/games_started": cell.search_streams,
                        "probe/forward_rows": cell.forward_rows,
                        "probe/rollout_mana_payment": cell.rollout_mana_payment,
                        "probe/warmup": int(update == 1),
                        "coordinates/wall_seconds": HOUR * run.at(RUNNING_HOURS),
                        "coordinates/updates": update,
                        "coordinates/training_seconds": seconds,
                        "coordinates/learner_transitions": transitions,
                    },
                    training_seconds=seconds,
                    learner_transitions=transitions,
                )


def training_jobs(
    revision: str | None = None,
    fixture: bool = False,
    probe: bool = False,
    cohort: Literal["u400", "u1600", "all"] = "u1600",
    arms: Literal["all", "exit"] = "all",
) -> list[TrainingJob[Config]]:
    """Select the warm throughput probe or the requested arms of each cohort."""
    # Etude evaluates this file with runpy. Name the callable by its module so
    # local fixtures can import it without freezing or shipping Git.
    from experiments.search_exit import Config, probe as run_probe, train

    root = str(tla_trophy.ROOT)
    selected_arms: tuple[Arm, ...] = (
        ("exit-pure", "exit-hybrid") if arms == "exit" else ARMS
    )
    targets = (
        (("u1600", "exit-pure"),)
        if probe
        else (
            (group, arm)
            for group in (COHORTS if cohort == "all" else (cohort,))
            for arm in selected_arms
        )
    )
    jobs = []
    for group, arm in targets:
        smoke = tla_trophy.smoke_config(
            Config,
            arm=arm,
            cohort=group,
            fixture=True,
            updates=2 if arm == "exit-hybrid" else 1,
            max_training_seconds=None,
            checkpoint_every_seconds=None,
            teacher=SearchTeacher(worlds=2, depth=2),
            search_probability=1.0,
            search_streams=2,
            forward_rows=16,
            batch_roots=6,
        )
        jobs.append(
            TrainingJob(
                name="throughput-opt" if probe else f"{group}-{arm}",
                train=run_probe if probe else train,
                config=smoke if fixture else Config(arm=arm, cohort=group),
                smoke=smoke if fixture else None,
                repo=None if fixture else root,
                revision=revision,
                seeds=(PROBE_SEED if probe else arm_seed(arm),),
                inputs=()
                if fixture
                else (tla_trophy.corpus_input(), anchor_input(group)),
                setup=None if fixture else machine_setup(" --extra artifacts"),
                extras=() if fixture else ("artifacts",),
                environment=(
                    (
                        Variable(name="UV_WORKING_DIR", value=root),
                        Variable(name="UV_NO_SYNC", value="1"),
                    )
                    if fixture
                    else (Variable(name="TORCHINDUCTOR_COMPILE_THREADS", value="2"),)
                )
                + tuple(
                    Variable(name=name, value=str(smoke.threads if fixture else 2))
                    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                max_hours=2.0 if probe else None,
                max_usd=PROBE_MAX_USD if probe else TRAINING_MAX_USD,
                max_attempts=1,
                resources=None if probe else TRAINING_RESOURCES,
            )
        )
    return jobs


def checkpoint_at(line: Line, hour: int) -> CheckpointRef | None:
    """Seat the first save to cross the hour, never a save from another hour."""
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


def study_lines(state: ExperimentState) -> dict[str, Line]:
    """Keep continuations together and never mix distinct learner lines."""
    expected_seed = {
        f"{cohort}-{arm}": arm_seed(arm) for cohort in COHORTS for arm in ARMS
    }
    grid = {}
    for line in state.lines:
        if (
            line.role != "policy"
            or line.launch not in expected_seed
            or line.seed != expected_seed[line.launch]
        ):
            continue
        if line.launch in grid:
            raise ValueError(
                f"multiple ExIt lines for {line.launch}@{line.seed}; "
                "point --source at the matched training cohort"
            )
        grid[line.launch] = line
    return grid


def raw_strength_job(
    cohort: Cohort,
    hour: int,
    refs: dict[Arm, CheckpointRef],
    *,
    pools: Input,
    environment: Environment,
) -> EvalJob:
    name = f"raw-{cohort}-{hour}h-s{SEED}"
    warm = CheckpointPlayer(name="warm", checkpoint=ANCHORS[cohort])
    native = tla_trophy_deals.trophy_heuristic(HEURISTIC_VERSION)
    comparisons: list[tuple[CheckpointPlayer, CheckpointPlayer | Code]] = []
    if hour == 0:
        comparisons.append((warm, native))
    else:
        control, pure, hybrid = (
            CheckpointPlayer(name=arm, checkpoint=refs[arm]) for arm in ARMS
        )
        comparisons.extend(((pure, control), (hybrid, control), (hybrid, pure)))
        comparisons.extend((player, native) for player in (control, pure, hybrid))
        if hour * HOUR == ACTIVE_SECONDS:
            comparisons.extend((player, warm) for player in (control, pure, hybrid))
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
        ),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        # Etude combines compatible hours as well as dollars. Fund the shared
        # GPU by the aggregate dollar cap rather than 2h for every tournament.
        max_usd=RAW_SHARD_USD,
        max_attempts=1,
        resources=DEFAULT_EVAL_RESOURCES,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Seat each completed cohort independently on the same held-out deals."""
    grid = study_lines(state)
    jobs: list[EvalJob] = []
    for cohort in COHORTS:
        lines = {
            arm: grid[f"{cohort}-{arm}"] for arm in ARMS if f"{cohort}-{arm}" in grid
        }
        if len(lines) != len(ARMS) or not all(line.ended for line in lines.values()):
            continue
        pools = tla_trophy.corpus_input()
        environment = tla_trophy_deals.trophy_environment(pools.sha256)
        jobs.append(
            raw_strength_job(cohort, 0, {}, pools=pools, environment=environment)
        )
        for hour in range(1, ACTIVE_SECONDS // HOUR + 1):
            selected = {
                arm: ref
                for arm, line in lines.items()
                if (ref := checkpoint_at(line, hour)) is not None
            }
            if len(selected) == len(ARMS):
                jobs.append(
                    raw_strength_job(
                        cohort, hour, selected, pools=pools, environment=environment
                    )
                )
    return jobs


def report() -> Report:
    # The held-deal readout reports an interval only for complete panels.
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


def strength_cell(scores: dict[int, float], deals: range) -> str:
    """Count and resample only complete crossed deal blocks."""
    complete = [scores[deal] for deal in deals if deal in scores]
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


def held_readout(*, source: str, folders: Sequence[str]) -> str:
    """Read only named physical deliveries, never a newer run of the same match."""
    from etude.eval.query import statsdb

    raw: dict[tuple[str, int, str, str], dict[int, float]] = defaultdict(dict)
    checkpoints = {}
    first_deal_seed = tla_trophy_deals.held_out_deal(0).seed
    for score_source, tournaments in _held_sources(source, folders):
        with statsdb("search_exit", score_source) as db:
            for member, tournament in tournaments:
                name = tournament.tournament.name
                prefix, _, rest = name.partition("-")
                cohort, _, milestone = rest.partition("-")
                time, _, seed = milestone.partition("-")
                if (
                    prefix != "raw"
                    or cohort not in COHORTS
                    or time
                    not in {f"{hour}h" for hour in range(ACTIVE_SECONDS // HOUR + 1)}
                    or seed != f"s{SEED}"
                ):
                    raise ValueError(f"not an hourly ExIt comparison: {name}")
                hour = int(time.removesuffix("h"))
                deliveries = read_endpoint_deals(
                    [call.match for call in assemble([tournament]).schedule()],
                    db=db,
                    run=member,
                    environment=tournament.tournament.environment,
                )
                for deal in deliveries:
                    first, second = deal.match.players
                    index = deal.match.config["seed"] - first_deal_seed
                    for player in (first, second):
                        if isinstance(player, CheckpointPlayer):
                            ref = player.checkpoint
                            checkpoints[
                                (
                                    cohort,
                                    ref.policy.job,
                                    ref.policy.seed,
                                    ref.at["updates"],
                                )
                            ] = ref
                    panel = raw[cohort, hour, first.name, second.name]
                    if deal.score is not None:
                        panel[index] = deal.score

    lines = ["Score of the first player, with 95% intervals over whole deals."]
    for cohort in COHORTS:
        lines.extend(
            (
                "",
                f"## {cohort} closed-deck raw strength",
                "",
                "| Target | First | Rival | Score [95% interval] |",
                "| --- | --- | --- | --- |",
            )
        )
        for (group, hour, first, rival), scores in sorted(raw.items()):
            if group == cohort:
                lines.append(
                    f"| {hour}h | {first} | {rival} | {strength_cell(scores, RAW_DEALS)} |"
                )
        missing = sorted(
            set(range(ACTIVE_SECONDS // HOUR + 1))
            - {hour for group, hour, _, _ in raw if group == cohort}
        )
        if missing:
            lines.extend(
                (
                    "",
                    "No selected delivery for "
                    + ", ".join(f"{hour}h" for hour in missing)
                    + ".",
                )
            )

    lines.extend(
        (
            "",
            "## Seated strength checkpoints",
            "",
            "| Cohort | Job | Seed | Update | Active s | Raw checkpoint SHA-256 |",
            "| --- | --- | ---: | ---: | ---: | --- |",
            *(
                f"| {cohort} | {job} | {seed} | {update} | {ref.at.get('training_seconds', 0):.1f} | `{ref.artifact.sha256}` |"
                for (cohort, job, seed, update), ref in sorted(checkpoints.items())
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
