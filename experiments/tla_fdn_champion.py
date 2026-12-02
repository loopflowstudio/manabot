"""Train one set-balanced TLA/FDN policy and score it on each set's held-out deals."""

from decimal import Decimal
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Fraction, checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Report, Score
from etude.spec import Variable
from etude.train.tracking import track

from experiments import fdn_vs_fdn_tla as joint
from experiments.mana_taps import OBSERVATION
from experiments.tla_frontier import model
from manabot.backends import resolve
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES, move_learning
from manabot.recipes.tla_trophy_pools import deck
from manabot.training.decks import UniformDecks
from manabot.training.learning import IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head
from manabot.training.state.game_errors import GameErrorPolicy

JOB = "w384l8"
SEED = 65501
UPDATES = 2000
MILESTONES = (400, 1000)
TEACHER_FILE = "out/policies/00000800-raw.safetensors"
TEACHER = CheckpointRecord(
    experiment="fdn_vs_fdn_tla",
    run="fdn-tla@40902",
    ordinal=9,
    at={"updates": 800},
    file=TEACHER_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/fdn_vs_fdn_tla/fdn-tla@40902/{TEACHER_FILE}",
        sha256="3a8d8221a500f9232875de9c60bfeb88478a3ca19f7a938e7c9a24eb4001e177",
        size_bytes=33_978_802,
    ),
)
OPPONENTS = {
    "native-v4": None,
    "fdn-tla u800": checkpoint_player(TEACHER.ref),
    "w160l8 u2000": joint.TEACHER_PLAYER,
    "half-training": Fraction(clock="updates", value=0.5, trained=True),
}


def settings(config: tla_trophy.Config, teacher: Path) -> SelfPlay:
    groups = [joint.playable(population, "train") for population in joint.POPULATIONS]
    source = UniformDecks(
        decks=tuple(deck(pool) for group in groups for pool in group),
        entry_ids=tuple(
            f"{population}:{pool.id}"
            for population, group in zip(joint.POPULATIONS, groups, strict=True)
            for pool in group
        ),
        group_sizes=tuple(map(len, groups)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    student = validate_training_model(
        model("w64").model_copy(
            update={
                "hidden_dim": 384,
                "attention_layers": 8,
                "num_attention_heads": 6,
                "attention_feedforward_dim": 1536,
                "attention_qk_norm": True,
                "focus_film": True,
                "stream_norm": True,
            }
        )
    )
    learning = move_learning(
        IterationSchedule(steps=UPDATES, reference_steps=REFERENCE_UPDATES)
    ).model_copy(
        update={
            "tau_scale": 0.1,
            "advantage_quantile": 0.75,
            "min_advantage": 0.01,
            "epochs": 1,
            "minibatch_rows": 256,
            "logit_z_loss": 1e-4,
            "kickstart": tla_trophy.kickstart(
                400, policy_weight=0.2, value_weight=0.0, schedule="linear"
            ),
        }
    )
    return SelfPlay(
        deck_source=source,
        observation=OBSERVATION.model_copy(update={"max_facts": 2048}),
        model=student,
        teacher=teacher,
        learning=learning,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        workers=config.workers,
        transitions=1 if config.device == "cpu" else 64,
        precision="float32" if config.device == "cpu" else "bf16",
        bucketed_shapes=True,
        live_tokens=config.device == "cuda",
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


def train(config: tla_trophy.Config) -> None:
    with track(clocks=CLOCKS, config=config) as run:
        self_play(
            settings(config, run.input("teacher")),
            run,
            updates=config.updates,
            backend=resolve(config.backend),
        )


def training_jobs(
    revision: str | None = None,
    stage: Literal["train", "evaluate"] = "train",
    hours: float = 20.0,
) -> list[TrainingJob[tla_trophy.Config]]:
    if stage == "evaluate":
        return []
    config = tla_trophy.Config(updates=UPDATES, checkpoint_every=100)
    return [
        TrainingJob(
            name=JOB,
            train=train,
            config=config,
            smoke=tla_trophy.smoke_config(),
            seeds=(SEED,),
            inputs=(
                *(joint.corpus_input(pop) for pop in joint.POPULATIONS),
                *checkpoint_inputs_for(TEACHER, "teacher"),
            ),
            environment=tuple(
                Variable(name=key, value=str(config.threads))
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            repo=str(joint.ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            extras=("artifacts",),
            max_hours=hours,
            max_usd=Decimal("25"),
            max_attempts=6,
        )
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    checkpoints = [
        checkpoint
        for run in state.runs
        if run.launch == JOB and run.seed == SEED
        for checkpoint in run.checkpoints
        if checkpoint.role == "policy"
    ]
    jobs = []
    for name, updates, deals in (
        ("milestones", MILESTONES, 32),
        ("endpoint", (UPDATES,), 160),
    ):
        selected = [c for c in checkpoints if c.at.get("updates") in updates]
        if not selected:
            continue
        for pop in joint.POPULATIONS:
            seats = tuple(
                seat
                for label, opponent in OPPONENTS.items()
                for seat in joint._seatings(
                    pop, range(deals), f"{pop.upper()} vs {label}", opponent
                )
            )
            jobs.append(
                joint._eval_job(
                    f"champion-{pop}-{name}", pop, selected, seats, max_hours=20
                )
            )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(
            head_to_head(
                f"{pop.upper()} held out against {label}",
                tuple(f"{pop.upper()} vs {label} deal {i + 1}" for i in range(160)),
            )
            for pop in joint.POPULATIONS
            for label in OPPONENTS
        ),
        ml=ML,
        perf=PERF,
    )
