"""G4 8-slot batch: continue MTG-655 to u4000 + warm-Adam credit-assignment forks.

Starts from MTG-655's packaged u1668 warm-Adam learner milestone
(`77,871` Adam steps) on `main`, avoiding the deterministic `0625cde56f22`
engine hang at u1668->u1669 while preserving optimizer moments via
`restore_pretrained_learner` additive catalog projection.
"""

from decimal import Decimal
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointSlot,
    Seating,
    checkpoint_player,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import fdn_vs_fdn_tla as joint
from experiments.credit_assignment_forks import ADVANTAGE_SCALES
from experiments.mana_taps import OBSERVATION
from manabot.eval.tla_trophy_deals import trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.policy.credit_clock import Clock, trace_name
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.recipes.tla_trophy_pools import deck, read_playable_pools
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy

PARENT_UPDATE = 1668
PARENT_FILE = "out/policies/00001668-learner.safetensors"
PARENT = CheckpointRecord(
    experiment="tla_fdn_champion",
    run="w384l8@65501",
    ordinal=18,
    at={"updates": PARENT_UPDATE},
    file=PARENT_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/tla_fdn_champion/w384l8@65501/{PARENT_FILE}",
        sha256="7214715b0ef48709636a510771951b78bd77cfdfb20b84e568eecdf480e65942",
        size_bytes=403_071_882,
    ),
)

CHAMPION_JOB = "champion-u4000"
CHAMPION_SEED = 65501
CHAMPION_UPDATES = 2332  # u1668 + 2332 = u4000 total updates
FORK_SEED = 67901
FORK_UPDATES = 200
CONTROL = "fork-control-a"
AA_CONTROL = "fork-control-b"
DEALS = range(64)
HEURISTIC = "native-v4"
PRECISION = "bf16"
EVAL_EXTRAS = ("artifacts", "evaluation", "mlx")
EVAL_SETUP = machine_setup(" --extra artifacts --extra evaluation --extra mlx")

# Hold MTG-655's exact u1668 LR (~2.37e-5) and tau (~0.0067) smoothly.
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


FORK_ARMS: dict[str, DampedPolicyLearning] = {
    CONTROL: BASE_LEARNING,
    AA_CONTROL: BASE_LEARNING,
    "fork-round-raw": BASE_LEARNING.model_copy(
        update={"policy_lambda_clock": "own-turn"}
    ),
    "fork-round-fixed": scaled_trace("own-turn", 0.5),
    "fork-round-000": scaled_trace("own-turn", 0.0),
    "fork-round-010": scaled_trace("own-turn", 0.1),
    "fork-segment-070": scaled_trace("phase-segment", 0.7),
    "fork-strat": BASE_LEARNING.model_copy(
        update={"filter_stratify": "action_type"}
    ),
    "fork-v095": BASE_LEARNING.model_copy(update={"value_lambda": 0.95}),
}


class Config(tla_trophy.Config):
    updates: int = Field(default=FORK_UPDATES, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    learning: DampedPolicyLearning = BASE_LEARNING
    use_pretrained: bool = True
    workers: int = Field(default=1, ge=1)
    threads: int = Field(default=1, ge=1)


def settings(config: Config, *, pretrained: Path | None = None) -> SelfPlay:
    groups = [
        read_playable_pools(
            joint.corpus_path(pop), joint.corpus_input(pop).sha256, "train"
        )
        for pop in joint.POPULATIONS
    ]
    source = UniformDecks(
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
    local = config.device == "cpu"
    return SelfPlay(
        deck_source=source,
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
        checkpoint_learner=True,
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
    stage: Literal["train", "evaluate"] = "train",
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    inputs = (
        *(joint.corpus_input(pop) for pop in joint.POPULATIONS),
        *checkpoint_inputs_for(PARENT, "pretrained"),
    )
    champ_cfg = Config(
        updates=CHAMPION_UPDATES,
        checkpoint_every=100,
        learning=BASE_LEARNING,
    )
    jobs: list[TrainingJob[Config]] = [
        TrainingJob(
            name=CHAMPION_JOB,
            train=train,
            config=champ_cfg,
            smoke=tla_trophy.smoke_config(
                Config, learning=BASE_LEARNING, use_pretrained=False
            ),
            seeds=(CHAMPION_SEED,),
            inputs=inputs,
            environment=tuple(
                Variable(name=key, value=str(champ_cfg.threads))
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            repo=str(joint.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            max_hours=24,
            max_usd=Decimal("10.00"),
            max_attempts=6,
        )
    ]
    for name, learning in FORK_ARMS.items():
        cfg = Config(updates=FORK_UPDATES, checkpoint_every=50, learning=learning)
        jobs.append(
            TrainingJob(
                name=name,
                train=train,
                config=cfg,
                smoke=tla_trophy.smoke_config(
                    Config, learning=learning, use_pretrained=False
                ),
                seeds=(FORK_SEED + 1 if name == AA_CONTROL else FORK_SEED,),
                inputs=inputs,
                environment=tuple(
                    Variable(name=key, value=str(cfg.threads))
                    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                repo=str(joint.ROOT),
                revision=revision,
                setup=machine_setup(" --extra artifacts"),
                extras=("artifacts",),
                max_hours=10,
                max_usd=Decimal("2.00"),
                max_attempts=4,
            )
        )
    return jobs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    policies: dict[str, dict[int, CheckpointRecord]] = {}
    for run in state.runs:
        arm_cps = {
            int(cp.at["updates"]): cp
            for cp in run.checkpoints
            if cp.role == "policy"
            and int(cp.at.get("updates", -1))
            in {200, 300, 600, 1000, 1500, 2000, 2332}
        }
        if arm_cps:
            policies[run.launch] = arm_cps
    if not policies:
        return []
    heuristic = trophy_heuristic(HEURISTIC)
    control_u200 = policies.get(AA_CONTROL, {}).get(200)
    jobs: list[EvalJob] = []
    for arm, arm_cps in policies.items():
        for update, cp in arm_cps.items():
            for pop in joint.POPULATIONS:
                corpus: Input = joint.corpus_input(pop)
                env = joint._environment(pop)
                jobs.append(
                    EvalJob(
                        play_batch=joint.play_batch,
                        checkpoints=(cp,),
                        tournament=Benchmark(
                            name=f"g4-{pop}-{arm}-u{update}-vs-v4",
                            environment=env,
                            seatings=tuple(
                                Seating(
                                    name=f"{pop}-v4-deal-{index + 1}",
                                    players=(CheckpointSlot(), heuristic),
                                    config=joint.held_out_deal(pop, index, PRECISION),
                                    games=1,
                                    seeds="one",
                                    tags=(f"{pop}-v4",),
                                )
                                for index in DEALS
                            ),
                        ),
                        inputs=(corpus,),
                        setup=EVAL_SETUP,
                        extras=EVAL_EXTRAS,
                        max_hours=4,
                        max_attempts=2,
                    )
                )
                if control_u200 is not None and arm != AA_CONTROL and update == 200:
                    jobs.append(
                        EvalJob(
                            play_batch=joint.play_batch,
                            checkpoints=(cp,),
                            tournament=Benchmark(
                                name=f"g4-{pop}-{arm}-u200-vs-control-b",
                                environment=env,
                                seatings=tuple(
                                    Seating(
                                        name=f"{pop}-h2h-deal-{index + 1}",
                                        players=(
                                            CheckpointSlot(),
                                            checkpoint_player(control_u200.ref),
                                        ),
                                        config=joint.held_out_deal(
                                            pop, index, PRECISION
                                        ),
                                        games=1,
                                        seeds="one",
                                        tags=(f"{pop}-h2h",),
                                    )
                                    for index in DEALS
                                ),
                            ),
                            inputs=(corpus,),
                            setup=EVAL_SETUP,
                            extras=EVAL_EXTRAS,
                            max_hours=4,
                            max_attempts=2,
                        )
                    )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(
            Curve(
                title=f"{pop.upper()} held-out score against {HEURISTIC}",
                matches=Matches(tag=f"{pop}-v4"),
            )
            for pop in joint.POPULATIONS
        ),
        ml=ML,
        perf=PERF,
    )
