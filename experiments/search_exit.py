"""Compare two search-distillation schedules with a hot-LR self-play control."""

from typing import Literal, get_args

from etude.jobs import TrainingJob
from etude.report import Report
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from manabot.experiment.setup import machine_setup
from manabot.recipes import tla_trophy
from manabot.recipes.builders import gray_ogre_self_play
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.search_exit import SearchExit, search_exit
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy
from manabot.training.updates.search_target import SearchTargetLearning

Arm = Literal["pure-rl", "exit-pure", "exit-hybrid"]
SEEDS = (79101, 79102)
ACTIVE_SECONDS = 9000.0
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


def training_jobs(
    revision: str | None = None, fixture: bool = False
) -> list[TrainingJob[Config]]:
    """Declare the matched arms, or CPU fixtures without any artifact inputs."""
    # Etude evaluates this file with runpy. Name the callable by its module so
    # the local fixture can import directly without freezing or shipping Git.
    from experiments.search_exit import Config, train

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
    for arm in get_args(Arm):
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
                name=arm,
                train=train,
                config=smoke if fixture else Config(arm=arm),
                smoke=smoke if fixture else None,
                repo=None if fixture else root,
                revision=revision,
                seeds=SEEDS[:1] if fixture else SEEDS,
                inputs=inputs,
                setup=None if fixture else machine_setup(" --extra artifacts"),
                extras=() if fixture else ("artifacts",),
                environment=local
                + tuple(
                    Variable(name=name, value=str(smoke.threads if fixture else 2))
                    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                max_hours=3.0,
                max_usd=1.8,
                max_attempts=1 if fixture else 2,
            )
        )
    return jobs


def report() -> Report:
    return Report(clock="training_seconds", perf=PERF, ml=ML, other_metrics=True)
