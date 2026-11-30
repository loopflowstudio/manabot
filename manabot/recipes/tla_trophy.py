"""The standing TLA trophy self-play recipe and its Etude training job.

A trial derives its settings from this baseline and calls train_settings.
"""

from collections.abc import Callable
from typing import Literal

from etude.jobs import TrainingJob
from etude.report import Report
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import Field

from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.recipes.builders import REFERENCE_UPDATES, SelfPlayRecipe, move_learning
from manabot.recipes.tla_trophy_cohort import MEDIUM, Preset
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, deck, playable
from manabot.training.decks import UniformDecks
from manabot.training.learning import IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import self_play_report
from manabot.training.state.game_errors import GameErrorPolicy
import managym


class Config(SelfPlayRecipe):
    device: Literal["cpu", "mps", "cuda"] = "cuda"
    updates: int = Field(default=MEDIUM.updates, ge=1)
    checkpoint_every: int = Field(default=MEDIUM.checkpoint_every, ge=1)
    streams: int = Field(default=256, ge=2)
    workers: int = Field(default=4, ge=1)
    threads: int = Field(default=2, ge=1)
    rows: int = Field(default=512, ge=1)


def settings(config: Config) -> SelfPlay:
    pools = playable("train")
    local = config.device == "cpu"
    learning = move_learning(
        IterationSchedule(steps=2000, reference_steps=REFERENCE_UPDATES)
    ).model_copy(
        update={"tau_scale": 0.1, "advantage_quantile": 0.75, "min_advantage": 0.01}
    )
    return SelfPlay(
        deck_source=UniformDecks(
            decks=tuple(map(deck, pools)),
            entry_ids=tuple(pool.id for pool in pools),
            sampling="uniform-independent-v1",
            decklists="closed",
        ),
        observation=ObservationConfig(
            policy_input_version=11,
            max_facts=512,
            max_cards_per_player=128,
            max_permanents_per_player=96,
            max_actions=64,
            action_overflow="first-legal",
            max_focus_objects=2,
            max_events=32,
        ),
        # Keep the eight width-20 heads of the float32 Colab controls.
        model=ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=160,
            attention_layers=8,
            num_attention_heads=8,
            value_aggregation="masked_mean",
            focus_film=True,
            stream_norm=True,
        ),
        learning=learning,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        transitions=1 if local else 64,
        workers=config.workers,
        precision="float32",
        bucketed_shapes=True,
        live_tokens=not local,
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="raw",
        run_settings=config.run_settings,
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40_000,
            recover_capacity=True,
        ),
    )


def train_settings(settings: SelfPlay, config: Config) -> None:
    from manabot.backends import resolve

    backend = resolve(config.backend)
    backend.runtime.admit_execution(settings.device, live_tokens=settings.live_tokens)
    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings, run, updates=config.updates, backend=backend)


def train(config: Config) -> None:
    train_settings(settings(config), config)


def preset_config[C: Config](
    preset: Preset, config_type: type[C] = Config, **overrides: object
) -> C:
    values: dict[str, object] = {
        "updates": preset.updates,
        "checkpoint_every": preset.checkpoint_every,
        **overrides,
    }
    return config_type.model_validate(values)


def smoke_config[C: Config](config_type: type[C] = Config, **overrides: object) -> C:
    values: dict[str, object] = {
        "device": "cpu",
        "updates": 1,
        "checkpoint_every": 1,
        "streams": 2,
        "workers": 1,
        "threads": 1,
        "rows": 64,
        **overrides,
    }
    return config_type.model_validate(values)


def training_job[C: Config](
    name: str,
    *,
    preset: Preset,
    train: Callable[[C], None],
    config: C,
    smoke: C,
    revision: str | None = None,
    seeds: tuple[int, ...] | None = None,
    budget: Preset | None = None,
) -> TrainingJob[C]:
    """Declare a preset job with optional cumulative caps for a resumed run."""
    if (config.updates, config.checkpoint_every) != (
        preset.updates,
        preset.checkpoint_every,
    ):
        raise ValueError(
            f"{preset.name} requires updates={preset.updates}, "
            f"checkpoint_every={preset.checkpoint_every}"
        )
    caps = budget or preset
    return TrainingJob(
        name=name,
        train=train,
        config=config,
        smoke=smoke,
        environment=tuple(
            Variable(name=variable, value=str(config.threads))
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        seeds=preset.seeds if seeds is None else seeds,
        repo=str(ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts"),
        inputs=(corpus_input(),),
        extras=("artifacts",),
        max_hours=caps.max_hours,
        max_usd=caps.max_usd,
        max_attempts=caps.max_attempts,
    )


def report() -> Report:
    return self_play_report()
