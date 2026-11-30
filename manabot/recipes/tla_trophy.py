"""The standing TLA trophy self-play recipe, launch presets and shared pools.

A trial changes its own settings and calls train_settings. The presets share
one learning rate schedule, so their update limits select prefixes of it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
import os
from pathlib import Path
from typing import Literal

from etude.jobs import TrainingJob
from etude.report import Report
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from manabot.data import load_manifest
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.pools import Pool, PoolCorpus, PoolSplit
from manabot.recipes.builders import REFERENCE_UPDATES, SelfPlayRecipe, move_learning
from manabot.training.decks import UniformDecks
from manabot.training.learning import IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import self_play_report
from manabot.training.state.game_errors import GameErrorPolicy
import managym

RECIPE_VERSION = "tla-v1"
ROOT = Path(__file__).resolve().parents[2]
POOLS = "experiments/data/mtg409/pools-v2/corpus.json"


def corpus_input() -> Input:
    entry = load_manifest().files[POOLS]
    return Input(
        name="pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / POOLS).as_uri(),
    )


def corpus_path() -> Path:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    return Path(directory) / "pools.json" if directory else ROOT / POOLS


@cache
def playable(split: PoolSplit) -> tuple[Pool, ...]:
    return tuple(
        p
        for p in PoolCorpus.read(corpus_path()).pools
        if p.split == split
        and not managym.unsupported_cards([*p.cards, *p.human_build])
    )


def deck(pool: Pool) -> managym.Deck:
    side = {
        name: n - pool.human_build.get(name, 0)
        for name, n in pool.cards.items()
        if n > pool.human_build.get(name, 0)
    }
    return managym.Deck(pool.human_build, side)


@dataclass(frozen=True)
class Preset:
    name: Literal["small", "medium", "large"]
    updates: int
    checkpoint_every: int
    seeds: tuple[int, ...]
    max_hours: float
    max_usd: Decimal
    max_attempts: int


SMALL = Preset("small", 10, 10, (40902,), 1, Decimal("0.50"), 1)
MEDIUM = Preset("medium", 400, 50, (40901, 40902), 22, Decimal("3.00"), 4)
LARGE = Preset("large", 2000, 100, (40902,), 80, Decimal("10.00"), 12)


class Config(SelfPlayRecipe):
    device: Literal["cpu", "mps", "cuda"] = "cuda"
    updates: int = Field(ge=1)
    checkpoint_every: int = Field(ge=1)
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
) -> TrainingJob[C]:
    if (config.updates, config.checkpoint_every) != (
        preset.updates,
        preset.checkpoint_every,
    ):
        raise ValueError(
            f"{preset.name} requires updates={preset.updates}, "
            f"checkpoint_every={preset.checkpoint_every}"
        )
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
        max_hours=preset.max_hours,
        max_usd=preset.max_usd,
        max_attempts=preset.max_attempts,
    )


def report() -> Report:
    return self_play_report()
