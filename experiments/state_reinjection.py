"""Compare late-game and midgame restarts from one TLA/FDN learner."""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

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
from etude.report import Curve, Matches, Report, Score, Series, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track

from experiments import fdn_vs_fdn_tla as joint
from experiments.credit_assignment_forks import training_decks
from manabot.backends.torch.runtime import admit_execution
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.recipes.tla_trophy_cohort import LARGE
from manabot.sim.registration import EvalPrecision
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    recommended_training_precision,
)
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, MODULE_NORMS, PERF
from manabot.training.report import head_to_head
from manabot.training.rollout.snapshots import (
    BoardFilter,
    CapturePolicy,
    SnapshotConfig,
)
from manabot.training.state.game_errors import GameErrorPolicy
from manabot.training.state.policy_sources import policy_path

type Arm = Literal[
    "parent-u400", "control-a", "control-b", "late-restarts", "midgame-restarts"
]
PARENT = "parent-u400"
PARENT_UPDATE = 400
FORK_UPDATES = 200
ENDPOINTS = (100, 150, FORK_UPDATES)
SEEDS: dict[Arm, int] = {
    PARENT: 78801,
    "control-a": 78811,
    "control-b": 78812,
    "late-restarts": 78811,
    "midgame-restarts": 78811,
}
CONTROLS = ("control-a", "control-b")
FILTERS = {
    "late-restarts": BoardFilter(min_full_turn=6, max_life_diff=10),
    "midgame-restarts": BoardFilter(
        min_full_turn=2, max_full_turn=7, min_lowest_life=6, max_life_diff=10
    ),
}
PARENT_LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    iteration_schedule=IterationSchedule(
        steps=LARGE.updates, reference_steps=REFERENCE_UPDATES
    ),
    tau_scale=0.1,
    minibatch_rows=256,
)
FORK_LR, FORK_TAU = PARENT_LEARNING.rates(PARENT_UPDATE + 1)
FORK_LEARNING = PARENT_LEARNING.model_copy(
    update={
        "iteration_schedule": None,
        "learning_rate_min": FORK_LR,
        "learning_rate_max": FORK_LR,
        "tau_scale": FORK_TAU,
        "tau_power": 0.0,
    }
)

HEURISTIC = "native-v4"
H2H_DEALS = range(64)
HEURISTIC_DEALS = range(32)
EVAL_PRECISION: EvalPrecision = "bf16"


class Config(tla_trophy.Config):
    arm: Arm
    fixture: bool = False


def settings(config: Config, *, pretrained: Path | None = None) -> SelfPlay:
    learning = PARENT_LEARNING if config.arm == PARENT else FORK_LEARNING
    board = FILTERS.get(config.arm)
    snapshot = None
    if board is not None:
        snapshot = SnapshotConfig(
            capacity=512,
            replay_fraction=0.20,
            fresh_floor=0.80,
            signal="uniform",
            shuffle_libraries=True,
            capture=CapturePolicy(
                probability=1.0 if config.fixture else 0.05,
                min_legal_actions=3,
                max_captures_per_batch=32,
                board_filter=board,
            ),
        )
        learning = learning.model_copy(
            update={"snapshot_value_lambda": 1.0, "snapshot_critic_scope": "all"}
        )
    model = (
        ModelConfig(hidden_dim=16, num_attention_heads=2)
        if config.fixture
        else tla_trophy.stabilized_w384l8()
    )
    ogres = {"Mountain": 8, "Gray Ogre": 8}
    return SelfPlay(
        match=MatchConfig(hero_deck=ogres, villain_deck=ogres, decklists="closed")
        if config.fixture
        else None,
        deck_source=None if config.fixture else training_decks(),
        observation=ObservationConfig(
            policy_input_version=11,
            max_facts=128 if config.fixture else 2048,
            max_cards_per_player=24 if config.fixture else 128,
            max_permanents_per_player=24 if config.fixture else 96,
            max_actions=64,
            action_overflow="first-legal",
            max_focus_objects=2,
            max_events=32,
        ),
        model=model,
        learning=learning,
        snapshot=snapshot,
        pretrained=pretrained,
        batch_closure="complete-games",
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        workers=config.workers,
        transitions=1 if config.fixture else 64,
        precision=recommended_training_precision(config.device, model),
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="raw",
        checkpoint_learner=True,
        run_settings=config.run_settings,
        game_errors=None
        if config.fixture
        else GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40_000,
            recover_capacity=True,
        ),
    )


def train(config: Config) -> None:
    admit_execution(config.device)
    with track(clocks=CLOCKS, config=config) as run:
        start = (
            run.input("start") if config.arm != PARENT and not config.fixture else None
        )
        self_play(settings(config, pretrained=start), run, updates=config.updates)


def _parent_input(state: ExperimentState | None) -> Input | None:
    target = policy_path(PARENT_UPDATE, "learner")
    if state is not None:
        for run in state.runs:
            if (run.launch, run.seed, run.state) == (PARENT, SEEDS[PARENT], "finished"):
                for member in run.out.matching(target):
                    # Learner milestones are stored out members, not the policy
                    # checkpoints Etude registers for evaluation.
                    return member.input("start")
    return None


def training_jobs(
    state: ExperimentState | None = None, revision: str | None = None
) -> list[TrainingJob[Config]]:
    start = _parent_input(state)
    corpora = tuple(joint.corpus_input(pop) for pop in joint.POPULATIONS)
    jobs = []
    for arm, seed in SEEDS.items():
        is_parent = arm == PARENT
        if not is_parent and start is None:
            continue
        config = Config(
            arm=arm,
            updates=PARENT_UPDATE if is_parent else FORK_UPDATES,
            checkpoint_every=100 if is_parent else 50,
        )
        jobs.append(
            TrainingJob(
                name=arm,
                train=train,
                config=config,
                smoke=tla_trophy.smoke_config(
                    Config,
                    arm=arm,
                    fixture=True,
                    updates=2,
                    checkpoint_every=2,
                    streams=6,
                ),
                environment=tuple(
                    Variable(name=key, value=str(config.threads))
                    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                seeds=(seed,),
                inputs=corpora if start is None or is_parent else (*corpora, start),
                repo=str(joint.ROOT),
                revision=revision,
                setup=machine_setup(" --extra artifacts"),
                extras=("artifacts",),
                max_hours=8 if is_parent else 4,
                max_usd=Decimal("1.50") if is_parent else Decimal("1.25"),
                max_attempts=1,
            )
        )
    return jobs


def _seat_name(opponent: str, population: joint.Population, index: int) -> str:
    return f"{opponent}-{population}-deal-{index + 1}"


def _evaluation(
    name: str,
    environment: Environment,
    corpora: tuple[Input, ...],
    candidates: Sequence[CheckpointRecord],
    opponent: Player,
    label: str,
    deals: range,
) -> EvalJob:
    return EvalJob(
        play_batch=joint.play_batch,
        checkpoints=tuple(candidates),
        tournament=Benchmark(
            name=name,
            environment=environment,
            rollups=CARD_ROLLUPS,
            seatings=tuple(
                Seating(
                    name=_seat_name(label, pop, index),
                    tags=(label,),
                    players=(CheckpointSlot(), opponent),
                    config=joint.held_out_deal(pop, index, EVAL_PRECISION),
                    games=1,  # One indexed Etude match plays all four native legs.
                    seeds="one",
                )
                for pop in joint.POPULATIONS
                for index in deals
            ),
        ),
        inputs=corpora,
        setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
        extras=("artifacts", "evaluation", "mlx"),
        max_hours=4,
        max_attempts=1,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    raw = {
        (run.launch, update): checkpoint
        for run in state.runs
        if run.launch in SEEDS
        and run.launch != PARENT
        and run.seed == SEEDS[run.launch]
        for checkpoint in run.checkpoints
        for update in ENDPOINTS
        if checkpoint.role == "policy"
        and checkpoint.at.get("updates") == update
        and checkpoint.file == f"out/{policy_path(update, 'raw')}"
    }
    if not raw:
        return []

    corpora = tuple(joint.corpus_input(pop) for pop in joint.POPULATIONS)
    environment = Environment(
        name="state-reinjection-held-out",
        files=source_bundle_sha256(
            [*scoring_sources(), Path(joint.__file__), Path(__file__)]
        ),
        config={
            "corpora": {source.name: source.sha256 for source in corpora},
            "precision": EVAL_PRECISION,
            "heuristic_version": HEURISTIC,
        },
    )
    jobs = []
    for label in CONTROLS:
        for update in ENDPOINTS:
            control = raw.get((label, update))
            if control is None:
                continue
            # Play the A/A comparison once, with B in the first seat.
            arms = (*FILTERS, "control-b") if label == "control-a" else tuple(FILTERS)
            candidates = [raw[arm, update] for arm in arms if (arm, update) in raw]
            if candidates:
                jobs.append(
                    _evaluation(
                        f"against-{label}-u{update}",
                        environment,
                        corpora,
                        candidates,
                        checkpoint_player(control.ref),
                        label,
                        H2H_DEALS,
                    )
                )
    jobs.append(
        _evaluation(
            HEURISTIC,
            environment,
            corpora,
            tuple(raw.values()),
            trophy_heuristic(HEURISTIC),
            HEURISTIC,
            HEURISTIC_DEALS,
        )
    )
    return jobs


def report() -> Report:
    brier = tuple(
        Series(
            title=f"Fresh critic Brier ({label})",
            keys=tuple(f"fresh_critic_brier/{key}" for key in keys),
        )
        for label, keys in (
            ("overall", ("overall",)),
            ("early", tuple(f"decile_{index}" for index in range(3))),
            ("mid", tuple(f"decile_{index}" for index in range(3, 7))),
            ("late", tuple(f"decile_{index}" for index in range(7, 10))),
        )
    )
    accounting = Series(
        title="Snapshot accounting",
        keys=(
            "snapshot/captures",
            "snapshot/starts",
            "snapshot/terminals",
            *(
                f"source_selection/{source}/{field}"
                for source in ("fresh", "snapshot")
                for field in ("eligible", "retained", "critic_rows")
            ),
        ),
        unit="count",
    )
    return Report(
        title="Restarting self-play from contested boards",
        summary=(
            "A local smoke showed that a restarted game supplies critic and actor rows, "
            "but no production run has tested calibration or full-game play."
        ),
        tier="experiment",
        verdict="open",
        tags=("tla", "fdn", "curriculum", "state-reinjection", "critic-calibration"),
        revisit=(
            "Score contested-board calibration and full-game play against both fresh-only controls.",
            "Confirm any promising restart arm on another training seed.",
        ),
        lead=accounting.model_copy(
            update={
                "caption": "Snapshot accounting shows how many captures turn into training rows."
            }
        ),
        body=markdown_file("reports/state_reinjection.md"),
        clock="updates",
        baseline="control-a",
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0.0, 1.0)
        ),
        evals=(
            *(
                head_to_head(
                    f"Held-out head-to-head vs {opponent}",
                    tuple(
                        _seat_name(opponent, pop, index)
                        for pop in joint.POPULATIONS
                        for index in H2H_DEALS
                    ),
                )
                for opponent in CONTROLS
            ),
            Curve(
                title=f"Held-out score vs {HEURISTIC}", matches=Matches(tag=HEURISTIC)
            ),
        ),
        ml=(*ML[: -len(MODULE_NORMS)], *brier, accounting, *MODULE_NORMS),
        perf=PERF,
    )
