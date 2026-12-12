"""Compare actor credit clocks, selection, and critic trace on Scene warm-Adam forks.

Runs a 9-arm warm-Adam credit-clock screen on compact Scene `w160l8-p4`
(RMSNorm + SwiGLU, modernized Transformer program encoder, `card_frames=False`,
`ema=0.99` with warmup, #1000 VRAM caps) over closed-deck TLA trophy pools on
Colab G4 (`colab-g4-s8`, `max_hours=11.9`; fallback `colab-l4-4x-s2`):

1. Parent anchor (`u400` learner milestone `00000400-learner.safetensors`):
   Reuse `small_exit/anchor-u400@81002` (or `@81001`) by pinning `PARENT_LEARNER`
   and `PARENT_POLICY` once delivered, or run `--stage anchor` to train an
   identical `parent-u400` anchor inside the same experiment.
2. Offline Scene calibration (`scripts/credit_assignment_probe.py`):
   Run `filter-replay` and `branch-probe` on the Scene `u400` parent checkpoint
   to measure Main 1 / Main 2 / opponent-turn cast timing and Scene
   `advantage_scale` constants before queuing fixed-selection forks.
3. Nine warm-Adam forks (`+400` updates, `u400 -> u800`, EMA export):
   Two unchanged controls (`w160-control-a`, `w160-control-b`), raw own-turn
   (`w160-round-raw`), fixed-selection own-turn (`0.50`, `0.00`, `0.10`),
   action-type stratification (`w160-strat`), longer critic trace (`w160-v095`),
   and fixed-selection phase-segment (`0.70`).
4. Local $0 scoring on M4 Max MLX (`ETUDE_EVAL_WORKERS=1`):
   Held-out TLA deals vs `native-v4` (64-deal curve, 128-deal endpoint) and
   head-to-head vs `w160-control-a` (64 deals at u200, 128 deals at u400), plus
   fixed-parent timing KL (`timing_drift.play`) in Main 1, Main 2, and
   opponent-turn priority windows.
"""

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

from etude import Resources
from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointSlot,
    Environment,
    Player,
    Seating,
    checkpoint_player,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import fdn_vs_fdn_tla as joint
from experiments.tla_turn_lambda import trained_checkpoints
from manabot.backends.torch.runtime import admit_execution
from manabot.env.decision_settings import DecisionSettings
from manabot.eval import timing_drift, tla_trophy_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.cast_timing import CAST_TIMING_BUCKETS
from manabot.policy.credit_clock import Clock, trace_name
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES, gray_ogre_self_play
from manabot.recipes.tla_trophy_cohort import LARGE
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    ROOT,
    corpus_input as tla_corpus_input,
    deck,
    read_playable_pools,
)
from manabot.scene.config import SceneConfig
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy
from manabot.training.state.policy_sources import policy_path

# Compact Scene architecture matching `small_exit/anchor-u400@81002`:
# 5.78M params, 5x32 BF16-aligned heads, Transformer program encoder,
# card_frames=False, RMSNorm + SwiGLU, ema=0.99 with warmup.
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

PARENT_JOB = "parent-u400"
PARENT_SEED = 81002
PARENT_UPDATE = 400
PARENT_CHECKPOINT_EVERY = 200

# Pinned Scene `w160l8-p4` warm-Adam parent anchor from `small_exit/anchor-u400@81002`
# (commit `e45f91b3e3ec`, 400 updates, 20.12M transitions, ema=0.99 with warmup).
# Leaving these None enables the self-contained `--stage anchor` fallback.
PARENT_LEARNER: Input | None = Input(
    name="pretrained",
    key="out/policies/00000400-learner.safetensors",
    sha256="5f99fed4a7f4868ff4f077fc3385bd6342e5cbdb57b63c567d6ee6a9c01451be",
    size_bytes=92_664_632,
    run="small_exit/anchor-u400@81002",
    uri=(
        "r2://manabot/jobs/small_exit/anchor-u400@81002/"
        "out/policies/00000400-learner.safetensors"
    ),
)
PARENT_POLICY: CheckpointRecord | None = CheckpointRecord(
    experiment="small_exit",
    run="anchor-u400@81002",
    ordinal=3,
    at={"updates": PARENT_UPDATE},
    file="out/policies/00000400-ema.safetensors",
    artifact=ArtifactRef(
        uri=(
            "r2://manabot/jobs/small_exit/anchor-u400@81002/"
            "out/policies/00000400-ema.safetensors"
        ),
        sha256="2b77aec0d6824727cc990be13288043add4449db645029c318d43b01a2625b0f",
        size_bytes=23_248_912,
    ),
)

CONTROL = "w160-control-a"
AA_CONTROL = "w160-control-b"
SEED = 67901
FORK_UPDATES = 400
FORK_CHECKPOINT_EVERY = 100
MILESTONES = (100, 200, 300, FORK_UPDATES)
H2H_MILESTONES = (200, FORK_UPDATES)
TIMING_MILESTONES = (200, FORK_UPDATES)

CURVE_DEALS = range(64)
EXTRA_DEALS = range(64, 128)
ENDPOINT_DEALS = range(128)
TIMING_DEALS = range(32)
HEURISTIC = "native-v4"
PRECISION = "bf16"

# Colab-only placement (`colab-g4-s8` preferred; `colab-l4-4x-s2` fallback).
# Keep `max_hours=11.9` so short runs never truncate a shared G4 lease.
# `8 GiB VRAM / 11 GiB RAM / 2 vCPUs` packs up to 8 concurrent `w160l8-p4`
# arms on one `colab-g4-s8` (80 GiB VRAM, 100 GiB RAM, 16 vCPUs).
COLAB_LEASE_HOURS = 11.9
ANCHOR_RESOURCES = Resources(vram_gb=8, ram_gb=12, vcpus=4)
FORK_RESOURCES = Resources(vram_gb=8, ram_gb=11, vcpus=2)
ANCHOR_MAX_USD = Decimal("2.00")
FORK_MAX_USD = Decimal("2.25")
COLAB_MAX_ATTEMPTS = 6

EVAL_EXTRAS = ("artifacts", "evaluation", "mlx")
EVAL_SETUP = machine_setup(" --extra artifacts --extra evaluation --extra mlx")

# Calibrated with `scripts/credit_assignment_probe.py filter-replay` on
# `small_exit/anchor-u400@81002` (`00000400-raw.safetensors`, TLA
# `complete-games`, 20,814 rows / 2,058 rounds, seed 67901).
ADVANTAGE_SCALES_CALIBRATED = True
ADVANTAGE_SCALES: dict[str, float] = {
    "own-turn-0.00": 0.5899,
    "own-turn-0.10": 0.5783,
    "own-turn-0.50": 0.4731,
    "phase-segment-0.70": 0.6196,
}

# Match the standing `tla-v4` / `small_exit` parent schedule at `PARENT_UPDATE + 1`
# (`u401` on the 4,000-update `IterationSchedule`: lr=1e-4, tau=0.01259...).
# Holding LR and tau constant preserves damping when forks start their own clock.
PARENT_LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    iteration_schedule=IterationSchedule(
        steps=LARGE.updates, reference_steps=REFERENCE_UPDATES
    ),
    tau_scale=0.1,
    advantage_quantile=0.75,
    min_advantage=0.01,
    minibatch_rows=256,
    epochs=1,
    logit_z_loss=1e-4,
)
PARENT_LR, PARENT_TAU = PARENT_LEARNING.rates(PARENT_UPDATE + 1)
BASE_LEARNING = PARENT_LEARNING.model_copy(
    update={
        "iteration_schedule": None,
        "learning_rate_min": PARENT_LR,
        "learning_rate_max": PARENT_LR,
        "tau_scale": PARENT_TAU,
        "tau_power": 0.0,
        "warmup_updates": 0,
        "filter_scope": "actor_critic",
    }
)


def scaled_trace(clock: Clock, lam: float) -> DampedPolicyLearning:
    return BASE_LEARNING.model_copy(
        update={
            "policy_lambda_clock": clock,
            "policy_lambda": lam,
            "selection_lambda_clock": "decision",
            "selection_lambda": 0.5,
            "advantage_scale": ADVANTAGE_SCALES[trace_name(clock, lam)],
        }
    )


SCALED_ARMS = frozenset(
    {"w160-round-fixed", "w160-round-000", "w160-round-010", "w160-segment-070"}
)


def waves() -> dict[str, dict[str, DampedPolicyLearning]]:
    """Build the 9-arm credit-clock screen using the current `ADVANTAGE_SCALES`."""
    return {
        "wave1": {
            CONTROL: BASE_LEARNING,
            AA_CONTROL: BASE_LEARNING,
            "w160-round-raw": BASE_LEARNING.model_copy(
                update={"policy_lambda_clock": "own-turn"}
            ),
        },
        "wave2": {
            "w160-round-fixed": scaled_trace("own-turn", 0.5),
            "w160-round-000": scaled_trace("own-turn", 0.0),
            "w160-round-010": scaled_trace("own-turn", 0.1),
            "w160-strat": BASE_LEARNING.model_copy(
                update={"filter_stratify": "action_type"}
            ),
            "w160-v095": BASE_LEARNING.model_copy(update={"value_lambda": 0.95}),
        },
        "wave3": {
            "w160-segment-070": scaled_trace("phase-segment", 0.7),
        },
    }


WAVES = waves()


class Config(tla_trophy.Config):
    updates: int = Field(default=FORK_UPDATES, ge=1)
    checkpoint_every: int = Field(default=FORK_CHECKPOINT_EVERY, ge=1)
    workers: int = Field(default=2, ge=1)
    threads: int = Field(default=2, ge=1)
    scene: SceneConfig = MODEL
    learning: DampedPolicyLearning = BASE_LEARNING
    use_pretrained: bool = True
    checkpoint_learner: bool = False
    fixture: bool = False


# Retained for `experiments/state_reinjection.py` (historical v11 study).
def training_decks() -> UniformDecks:
    groups = [
        read_playable_pools(
            joint.corpus_path(pop), joint.corpus_input(pop).sha256, "train"
        )
        for pop in joint.POPULATIONS
    ]
    return UniformDecks(
        decks=tuple(deck(pool) for group in groups for pool in group),
        entry_ids=tuple(
            f"{pop}:{pool.id}"
            for pop, group in zip(joint.POPULATIONS, groups, strict=True)
            for pool in group
        ),
        group_sizes=tuple(map(len, groups)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )


def settings(config: Config, *, pretrained: Path | None = None) -> SelfPlay:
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
                "learning": config.learning.model_copy(update={"minibatch_rows": 4}),
                "pretrained": pretrained,
                "transitions": 1,
                "streams": config.streams,
                "workers": config.workers,
                "threads": config.threads,
                "checkpoint_every": config.checkpoint_every,
                "checkpoint_weights": "ema",
                "checkpoint_learner": config.checkpoint_learner,
                "game_errors": GameErrorPolicy(recover_capacity=True),
                "run_settings": config.run_settings,
            }
        )

    base = tla_trophy.settings(config, scene=config.scene)
    return base.model_copy(
        update={
            "learning": config.learning,
            "pretrained": pretrained,
            "checkpoint_every": config.checkpoint_every,
            "checkpoint_weights": "ema",
            "checkpoint_learner": config.checkpoint_learner,
        }
    )


def train(config: Config) -> None:
    admit_execution(config.device)
    with track(clocks=CLOCKS, config=config) as run:
        pretrained = (
            run.input("pretrained")
            if config.use_pretrained and not config.fixture
            else None
        )
        self_play(
            settings(config, pretrained=pretrained),
            run,
            updates=config.updates,
        )


def _env_vars(threads: int) -> tuple[Variable, ...]:
    return (
        Variable(name="TORCHINDUCTOR_COMPILE_THREADS", value="2"),
        *(
            Variable(name=key, value=str(threads))
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
    )


def _parent_input(state: ExperimentState | None) -> Input | None:
    if PARENT_LEARNER is not None:
        return PARENT_LEARNER
    target = policy_path(PARENT_UPDATE, "learner")
    if state is not None:
        for run in state.runs:
            if (run.launch, run.seed, run.state) == (
                PARENT_JOB,
                PARENT_SEED,
                "finished",
            ):
                for member in run.out.matching(target):
                    return member.input("pretrained")
    return None


def _parent_policy(state: ExperimentState | None) -> CheckpointRecord | None:
    if PARENT_POLICY is not None:
        return PARENT_POLICY
    if state is not None:
        for run in state.runs:
            if (run.launch, run.seed, run.state) == (
                PARENT_JOB,
                PARENT_SEED,
                "finished",
            ):
                for checkpoint in run.checkpoints:
                    if (
                        checkpoint.role == "policy"
                        and checkpoint.at.get("updates") == PARENT_UPDATE
                    ):
                        return checkpoint
    return None


def _anchor_job(revision: str | None) -> TrainingJob[Config]:
    config = Config(
        updates=PARENT_UPDATE,
        checkpoint_every=PARENT_CHECKPOINT_EVERY,
        workers=4,
        threads=2,
        learning=PARENT_LEARNING,
        use_pretrained=False,
        checkpoint_learner=True,
    )
    return TrainingJob(
        name=PARENT_JOB,
        train=train,
        config=config,
        smoke=tla_trophy.smoke_config(
            Config,
            learning=PARENT_LEARNING,
            use_pretrained=False,
            checkpoint_learner=True,
            fixture=True,
        ),
        seeds=(PARENT_SEED,),
        inputs=(tla_corpus_input(),),
        environment=_env_vars(config.threads),
        resources=ANCHOR_RESOURCES,
        repo=str(ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts"),
        extras=("artifacts",),
        max_hours=COLAB_LEASE_HOURS,
        max_usd=ANCHOR_MAX_USD,
        max_attempts=COLAB_MAX_ATTEMPTS,
    )


def training_jobs(
    state: ExperimentState | None = None,
    revision: str | None = None,
    wave: Literal["all", "wave1", "wave2", "wave3"] = "all",
    stage: Literal["all", "anchor", "train", "evaluate"] = "all",
    require_calibrated: bool = True,
) -> list[TrainingJob[Config]]:
    """Declare the optional `parent-u400` anchor and the 9 warm-Adam Colab forks."""
    if stage == "evaluate":
        return []
    if stage == "anchor":
        return [_anchor_job(revision)]

    parent = _parent_input(state)
    if parent is None:
        if stage == "train":
            raise ValueError(
                "No Scene u400 learner milestone is available. Pin PARENT_LEARNER "
                "(e.g. small_exit/anchor-u400@81002) or finish --stage anchor first."
            )
        return [_anchor_job(revision)]

    corpus = tla_corpus_input()
    inputs = (corpus, parent)
    current_waves = waves()
    jobs: list[TrainingJob[Config]] = []
    for group, arms in current_waves.items():
        if wave not in ("all", group):
            continue
        for name, learning in arms.items():
            if (
                require_calibrated
                and not ADVANTAGE_SCALES_CALIBRATED
                and name in SCALED_ARMS
            ):
                raise ValueError(
                    f"{name} requires Scene-calibrated ADVANTAGE_SCALES. Run "
                    "`scripts/credit_assignment_probe.py filter-replay` on the Scene "
                    "u400 parent, update ADVANTAGE_SCALES, and set "
                    "ADVANTAGE_SCALES_CALIBRATED = True before queuing wave2/wave3."
                )
            config = Config(learning=learning)
            jobs.append(
                TrainingJob(
                    name=name,
                    train=train,
                    config=config,
                    smoke=tla_trophy.smoke_config(
                        Config,
                        learning=learning,
                        use_pretrained=False,
                        fixture=True,
                    ),
                    seeds=(SEED + 1 if name == AA_CONTROL else SEED,),
                    inputs=inputs,
                    environment=_env_vars(config.threads),
                    resources=FORK_RESOURCES,
                    repo=str(ROOT),
                    revision=revision,
                    setup=machine_setup(" --extra artifacts"),
                    extras=("artifacts",),
                    max_hours=COLAB_LEASE_HOURS,
                    max_usd=FORK_MAX_USD,
                    max_attempts=COLAB_MAX_ATTEMPTS,
                )
            )
    return jobs


def seating_name(opponent: str, index: int) -> str:
    return f"tla-w160-{opponent}-deal-{index + 1}"


def battle_job(
    name: str,
    environment: Environment,
    corpus: Input,
    checkpoints: Sequence[CheckpointRecord],
    opponent: Player,
    label: str,
    deals: range,
) -> EvalJob:
    return EvalJob(
        play_batch=tla_trophy_deals.play_batch,
        checkpoints=tuple(checkpoints),
        tournament=Benchmark(
            name=name,
            environment=environment,
            rollups=CARD_ROLLUPS,
            seatings=tuple(
                Seating(
                    name=seating_name(label, index),
                    players=(CheckpointSlot(), opponent),
                    config=tla_trophy_deals.held_out_deal(index, PRECISION),
                    games=1,
                    seeds="one",
                    tags=(f"tla-w160-{label}",),
                )
                for index in deals
            ),
        ),
        inputs=(corpus,),
        setup=EVAL_SETUP,
        extras=EVAL_EXTRAS,
        max_hours=10,
        max_attempts=3,
    )


def timing_job(
    environment: Environment,
    corpus: Input,
    checkpoints: Sequence[CheckpointRecord],
    parent_policy: CheckpointRecord,
) -> EvalJob:
    parent = checkpoint_player(parent_policy.ref.model_copy(update={"at": {}}))
    seatings = []
    for index in TIMING_DEALS:
        deal = tla_trophy_deals.held_out_deal(index, PRECISION)
        seatings.append(
            Seating(
                name=seating_name("parent-kl", index),
                players=(CheckpointSlot(), parent),
                config=timing_drift.TimingDeal(
                    corpus=TLA_POOLS,
                    corpus_sha256=corpus.sha256,
                    input_name=corpus.name,
                    first=deal.first,
                    second=deal.second,
                    seed=deal.seed,
                    precision=deal.precision,
                ),
                games=1,
                seeds="one",
            )
        )
    return EvalJob(
        play=timing_drift.play,
        checkpoints=tuple(checkpoints),
        tournament=Benchmark(
            name="tla-w160-parent-kl",
            environment=environment,
            seatings=tuple(seatings),
        ),
        inputs=(corpus,),
        setup=EVAL_SETUP,
        extras=EVAL_EXTRAS,
        max_hours=10,
        max_attempts=3,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    arms = {name for group in waves().values() for name in group}
    curve_checkpoints: list[CheckpointRecord] = []
    endpoint_checkpoints: list[CheckpointRecord] = []
    timing_checkpoints: list[CheckpointRecord] = []
    controls: dict[int, CheckpointRecord] = {}
    challengers: dict[int, list[CheckpointRecord]] = defaultdict(list)

    for run in state.runs:
        if run.launch not in arms:
            continue
        policies = [c for c in trained_checkpoints(run) if c.role == "policy"]
        for checkpoint in policies:
            update = int(checkpoint.at["updates"])
            if run.launch == CONTROL:
                controls.setdefault(update, checkpoint)
            is_final = run.state == "finished" and checkpoint is policies[-1]
            if update in MILESTONES or is_final:
                curve_checkpoints.append(checkpoint)
            if update == FORK_UPDATES or is_final:
                endpoint_checkpoints.append(checkpoint)
            if update in TIMING_MILESTONES or is_final:
                timing_checkpoints.append(checkpoint)
            if run.launch != CONTROL and (update in H2H_MILESTONES or is_final):
                challengers[update].append(checkpoint)
    if not curve_checkpoints:
        return []

    eval_dir = ROOT / "manabot/eval"
    battle_sources = [*scoring_sources(), Path(__file__)]
    battle_digest = source_bundle_sha256(battle_sources)
    timing_digest = source_bundle_sha256(
        [*battle_sources, eval_dir / "timing_drift.py", eval_dir / "policy_games.py"]
    )
    corpus = tla_corpus_input()
    battle_env = Environment(
        name="credit-assignment-scene-tla",
        files=battle_digest,
        config={
            "pools": corpus.sha256,
            "precision": PRECISION,
            "heuristic_version": HEURISTIC,
        },
    )
    jobs: list[EvalJob] = [
        battle_job(
            f"tla-w160-{HEURISTIC}-curve",
            battle_env,
            corpus,
            curve_checkpoints,
            trophy_heuristic(HEURISTIC),
            HEURISTIC,
            CURVE_DEALS,
        ),
    ]
    if endpoint_checkpoints:
        jobs.append(
            battle_job(
                f"tla-w160-{HEURISTIC}-endpoint-extra",
                battle_env,
                corpus,
                endpoint_checkpoints,
                trophy_heuristic(HEURISTIC),
                HEURISTIC,
                EXTRA_DEALS,
            )
        )
    for update in sorted(controls.keys() & challengers.keys()):
        deals = ENDPOINT_DEALS if update >= FORK_UPDATES else CURVE_DEALS
        jobs.append(
            battle_job(
                f"tla-{CONTROL}-u{update}",
                battle_env,
                corpus,
                challengers[update],
                checkpoint_player(controls[update].ref),
                CONTROL,
                deals,
            )
        )
    parent_policy = _parent_policy(state)
    if parent_policy is not None and timing_checkpoints:
        jobs.append(
            timing_job(
                Environment(
                    name="credit-assignment-scene-timing-tla",
                    files=timing_digest,
                    config={"pools": corpus.sha256, "precision": PRECISION},
                ),
                corpus,
                timing_checkpoints,
                parent_policy,
            )
        )
    return jobs


def report() -> Report:
    heuristic = Matches(tag=f"tla-w160-{HEURISTIC}")
    control = tuple(
        Matches(seating=seating_name(CONTROL, index)) for index in ENDPOINT_DEALS
    )
    timing = tuple(
        Matches(seating=seating_name("parent-kl", index)) for index in TIMING_DEALS
    )
    phases = {
        "main1": "Main 1",
        "main2": "Main 2",
        "opponent_turn": "Opponent turn",
    }
    curves: list[Curve] = [
        Curve(
            title=f"TLA held-out score against {HEURISTIC}",
            matches=heuristic,
        ),
        Curve(
            title=f"TLA head-to-head against {CONTROL}",
            matches=control,
        ),
    ]
    for bucket in CAST_TIMING_BUCKETS:
        phase = phases[bucket]
        curves.extend(
            (
                Curve(
                    title=f"TLA cast when able in {phase}",
                    matches=heuristic,
                    score=Score(
                        table="behaviour",
                        value=f"{bucket}_casts",
                        per=f"{bucket}_offers",
                        range=(0.0, 1.0),
                    ),
                ),
                Curve(
                    title=f"TLA fork-to-parent KL in {phase}",
                    matches=timing,
                    score=Score(
                        table="timing_kl",
                        value=f"{bucket}_kl_sum",
                        per=f"{bucket}_rows",
                        reference=0.0,
                    ),
                ),
                Curve(
                    title=f"TLA cast-probability delta vs parent in {phase}",
                    matches=timing,
                    score=Score(
                        table="timing_kl",
                        value=f"{bucket}_cast_delta_sum",
                        per=f"{bucket}_rows",
                        reference=0.0,
                    ),
                ),
            )
        )
    return Report(
        title="Scene credit-assignment clocks and row selection",
        summary=(
            "Nine warm-Adam Scene (w160l8-p4 RMSNorm+SwiGLU) forks from a u400 "
            "parent on TLA (~$2.94 on Colab G4, $0 local MLX eval): keep the "
            "standing decision-0.50 / value_lambda=0.80 default. Phase-segment-0.70 "
            "and action-type stratification tied control H2H (50.00% ± 1.59 pp), "
            "while uncoupled own-turn-0.50 regressed to 45.12% (Main 2 casting "
            "collapsed to 11.2%) and value_lambda=0.95 regressed to 46.88%."
        ),
        tier="experiment",
        verdict="rejected",
        tags=("tla", "scene", "credit-assignment", "training"),
        revisit=(
            "Revisit if a wider Scene backbone (w384l12-p6) or multi-set mix "
            "changes round length or critic accuracy enough to shift trace bias.",
        ),
        clock="updates",
        baseline=CONTROL,
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(curves),
        ml=ML,
        perf=PERF,
        body=markdown_file("reports/credit_assignment_forks.md"),
    )
