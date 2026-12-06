"""Compare actor credit and selection on warm starts from the TLA/FDN champion."""

from collections import defaultdict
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
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import fdn_vs_fdn_tla as joint
from experiments.mana_taps import OBSERVATION
from experiments.tla_turn_lambda import trained_checkpoints
from manabot.eval import timing_drift
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.credit_clock import Clock, trace_name
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.recipes.tla_trophy_pools import deck, read_playable_pools
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy

PARENT_UPDATE = 400
PARENT_FILE = "out/policies/00000400-raw.safetensors"
PARENT = CheckpointRecord(
    experiment="tla_fdn_champion",
    run="w384l8@65501",
    ordinal=5,
    at={"updates": PARENT_UPDATE},
    file=PARENT_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/tla_fdn_champion/w384l8@65501/{PARENT_FILE}",
        sha256="d6aabafe99dfdd8410be39e33b27e4e0bfe2039846c53ea3b2f96a50a7de853f",
        size_bytes=106_746_778,
    ),
)
CONTROL = "fork-control-a"
AA_CONTROL = "fork-control-b"
SEED = 67901
MILESTONES = (50, 100, 200)
DEALS = range(128)
TIMING_DEALS = range(16)
HEURISTIC = "native-v4"
PRECISION = "bf16"
EVAL_EXTRAS = ("artifacts", "evaluation", "mlx")
EVAL_SETUP = machine_setup(" --extra artifacts --extra evaluation --extra mlx")

# Phase 0d ratios specified in the 2026-12-03 fork direction. See "Advantage
# scales" in experiments/reports/credit_assignment_forks.md for the comparison
# with the recorded replay.
ADVANTAGE_SCALES = {
    "own-turn-0.00": 0.7478,
    "own-turn-0.10": 0.7291,
    "own-turn-0.30": 0.6808,
    "own-turn-0.50": 0.6122,
    "phase-segment-0.70": 0.7166,
}

# Match the frozen champion recipe at the last parent update. Keeping the
# rates constant preserves damping when the fork starts its own update clock.
PARENT_LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    iteration_schedule=IterationSchedule(
        steps=2_000, reference_steps=REFERENCE_UPDATES
    ),
    tau_scale=0.1,
)
PARENT_LR, PARENT_TAU = PARENT_LEARNING.rates(PARENT_UPDATE)
BASE_LEARNING = DampedPolicyLearning(
    gradient="damped_policy",
    learning_rate_scale=PARENT_LR,
    learning_rate_power=0.0,
    tau_scale=PARENT_TAU,
    tau_power=0.0,
    filter_scope="actor_critic",
    logit_z_loss=1e-4,
    epochs=1,
    minibatch_rows=256,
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


WAVES = {
    "wave1": {
        CONTROL: BASE_LEARNING,
        AA_CONTROL: BASE_LEARNING,
        "fork-round-raw": BASE_LEARNING.model_copy(
            update={"policy_lambda_clock": "own-turn"}
        ),
    },
    "wave2": {
        "fork-round-fixed": scaled_trace("own-turn", 0.5),
        "fork-round-000": scaled_trace("own-turn", 0.0),
        "fork-round-010": scaled_trace("own-turn", 0.1),
        "fork-strat": BASE_LEARNING.model_copy(
            update={"filter_stratify": "action_type"}
        ),
        "fork-v095": BASE_LEARNING.model_copy(update={"value_lambda": 0.95}),
    },
    "wave3": {
        "fork-segment-070": scaled_trace("phase-segment", 0.7),
    },
}


class Config(tla_trophy.Config):
    updates: int = Field(default=100, ge=1)
    checkpoint_every: int = Field(default=25, ge=1)
    learning: DampedPolicyLearning = BASE_LEARNING
    use_pretrained: bool = True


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
    local = config.device == "cpu"
    return SelfPlay(
        deck_source=training_decks(),
        observation=OBSERVATION.model_copy(update={"max_facts": 2048}),
        model=tla_trophy.stabilized_w384l8(),
        learning=config.learning,
        pretrained=pretrained,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        workers=config.workers,
        transitions=1 if local else 64,
        precision="float32" if local else PRECISION,
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="raw",
        run_settings=config.run_settings,
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            recover_capacity=True,
            max_game_actions=40_000,
        ),
    )


def train(config: Config) -> None:
    with track(clocks=CLOCKS, config=config) as run:
        pretrained = run.input("pretrained") if config.use_pretrained else None
        self_play(
            settings(config, pretrained=pretrained),
            run,
            updates=config.updates,
        )


def training_jobs(
    revision: str | None = None,
    wave: Literal["all", "wave1", "wave2", "wave3"] = "all",
    stage: Literal["train", "evaluate"] = "train",
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    inputs = (
        *(joint.corpus_input(pop) for pop in joint.POPULATIONS),
        *checkpoint_inputs_for(PARENT, "pretrained"),
    )
    jobs = []
    for group, arms in WAVES.items():
        if wave not in ("all", group):
            continue
        for name, learning in arms.items():
            config = Config(learning=learning)
            jobs.append(
                TrainingJob(
                    name=name,
                    train=train,
                    config=config,
                    smoke=tla_trophy.smoke_config(
                        Config, learning=learning, use_pretrained=False
                    ),
                    seeds=(SEED + 1 if name == AA_CONTROL else SEED,),
                    inputs=inputs,
                    environment=tuple(
                        Variable(name=key, value=str(config.threads))
                        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                    ),
                    repo=str(joint.ROOT),
                    revision=revision,
                    setup=machine_setup(" --extra artifacts"),
                    extras=("artifacts",),
                    max_hours=10,
                    max_usd=Decimal("1.80"),
                    max_attempts=3,
                )
            )
    return jobs


def seating_name(pop: joint.Population, opponent: str, index: int) -> str:
    return f"{pop}-{opponent}-deal-{index + 1}"


def battle_job(
    name: str,
    pop: joint.Population,
    environment: Environment,
    corpus: Input,
    checkpoints: list[CheckpointRecord],
    opponent: Player,
    label: str,
) -> EvalJob:
    return EvalJob(
        play_batch=joint.play_batch,
        checkpoints=checkpoints,
        tournament=Benchmark(
            name=name,
            environment=environment,
            rollups=CARD_ROLLUPS,
            seatings=tuple(
                Seating(
                    name=seating_name(pop, label, index),
                    players=(CheckpointSlot(), opponent),
                    config=joint.held_out_deal(pop, index, PRECISION),
                    games=1,
                    seeds="one",
                    tags=(f"{pop}-{label}",),
                )
                for index in DEALS
            ),
        ),
        inputs=(corpus,),
        setup=EVAL_SETUP,
        extras=EVAL_EXTRAS,
        max_hours=10,
        max_attempts=3,
    )


def timing_job(
    pop: joint.Population,
    environment: Environment,
    corpus: Input,
    checkpoints: list[CheckpointRecord],
) -> EvalJob:
    parent = checkpoint_player(PARENT.ref.model_copy(update={"at": {}}))
    path = joint.FDN_POOLS if pop == "fdn" else joint.TLA_POOLS
    seatings = []
    for index in TIMING_DEALS:
        deal = joint.held_out_deal(pop, index, PRECISION)
        seatings.append(
            Seating(
                name=seating_name(pop, "parent-kl", index),
                players=(CheckpointSlot(), parent),
                config=timing_drift.TimingDeal(
                    corpus=path,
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
        checkpoints=checkpoints,
        tournament=Benchmark(
            name=f"{pop}-parent-kl", environment=environment, seatings=tuple(seatings)
        ),
        inputs=(corpus,),
        setup=EVAL_SETUP,
        extras=EVAL_EXTRAS,
        max_hours=10,
        max_attempts=3,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    arms = {name for wave in WAVES.values() for name in wave}
    checkpoints = []
    controls = {}
    challengers: dict[int, list[CheckpointRecord]] = defaultdict(list)
    for run in state.runs:
        if run.launch not in arms:
            continue
        policies = [c for c in trained_checkpoints(run) if c.role == "policy"]
        for checkpoint in policies:
            update = int(checkpoint.at["updates"])
            if run.launch == CONTROL:
                controls.setdefault(update, checkpoint)
            if update in MILESTONES or (
                run.state == "finished" and checkpoint is policies[-1]
            ):
                checkpoints.append(checkpoint)
                if run.launch != CONTROL:
                    challengers[update].append(checkpoint)
    if not checkpoints:
        return []

    eval_dir = joint.ROOT / "manabot/eval"
    battle_sources = [*scoring_sources(), Path(joint.__file__)]
    battle_digest = source_bundle_sha256(battle_sources)
    timing_digest = source_bundle_sha256(
        [*battle_sources, eval_dir / "timing_drift.py", eval_dir / "policy_games.py"]
    )
    jobs = []
    for pop in joint.POPULATIONS:
        corpus = joint.corpus_input(pop)
        environment = Environment(
            name=f"credit-assignment-{pop}",
            files=battle_digest,
            config={
                "pools": corpus.sha256,
                "precision": PRECISION,
                "heuristic_version": HEURISTIC,
            },
        )
        jobs.append(
            battle_job(
                f"{pop}-{HEURISTIC}",
                pop,
                environment,
                corpus,
                checkpoints,
                trophy_heuristic(HEURISTIC),
                HEURISTIC,
            )
        )
        for update in sorted(controls.keys() & challengers.keys()):
            jobs.append(
                battle_job(
                    f"{pop}-{CONTROL}-u{update}",
                    pop,
                    environment,
                    corpus,
                    challengers[update],
                    checkpoint_player(controls[update].ref),
                    CONTROL,
                )
            )
        jobs.append(
            timing_job(
                pop,
                Environment(
                    name=f"credit-assignment-timing-{pop}",
                    files=timing_digest,
                    config={"pools": corpus.sha256, "precision": PRECISION},
                ),
                corpus,
                checkpoints,
            )
        )
    return jobs


def report() -> Report:
    curves = []
    phases = {"main1": "Main 1", "main2": "Main 2", "opponent_turn": "Opponent turn"}
    for pop in joint.POPULATIONS:
        heuristic = Matches(tag=f"{pop}-{HEURISTIC}")
        control = tuple(
            Matches(seating=seating_name(pop, CONTROL, index)) for index in DEALS
        )
        timing = tuple(
            Matches(seating=seating_name(pop, "parent-kl", index))
            for index in TIMING_DEALS
        )
        curves.extend(
            (
                Curve(
                    title=f"{pop.upper()} held-out score against {HEURISTIC}",
                    matches=heuristic,
                ),
                Curve(
                    title=f"{pop.upper()} head-to-head against {CONTROL}",
                    matches=control,
                ),
            )
        )
        for bucket, phase in phases.items():
            curves.extend(
                (
                    Curve(
                        title=f"{pop.upper()} cast when able in {phase}",
                        matches=heuristic,
                        score=Score(
                            table="behaviour",
                            value=f"{bucket}_casts",
                            per=f"{bucket}_offers",
                            range=(0.0, 1.0),
                        ),
                    ),
                    Curve(
                        title=f"{pop.upper()} fork-to-parent KL in {phase}",
                        matches=timing,
                        score=Score(
                            table="timing_kl",
                            value=f"{bucket}_kl_sum",
                            per=f"{bucket}_rows",
                            reference=0.0,
                        ),
                    ),
                )
            )
    return Report(
        title="Credit assignment when both casting and passing are legal",
        summary=(
            "Forced casts lost ground on the opponent's turn in the offline probe, "
            "and the trace clock changed row selection; trained forks are still unscored."
        ),
        tier="experiment",
        verdict="open",
        tags=("tla", "fdn", "credit-assignment", "cast-timing", "advantage-filter"),
        revisit=(
            "Compare fixed-selection forks and unchanged controls on held-out play and cast timing.",
            "Pin the parent learner milestone before running a warm-Adam comparison.",
        ),
        lead=Curve(
            title="TLA held-out casts when passing was legal on the opponent's turn",
            matches=Matches(tag=f"tla-{HEURISTIC}"),
            score=Score(
                table="behaviour",
                value="opponent_turn_casts",
                per="opponent_turn_offers",
                range=(0.0, 1.0),
            ),
            caption="The fork comparison will show whether the policy passes more often when it can cast.",
        ),
        body=markdown_file("reports/credit_assignment_forks.md"),
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(curves),
        ml=ML,
        perf=PERF,
    )
