"""The standing TLA trophy self-play recipe and its Etude training job.

A trial derives its settings from this baseline and calls train_settings.
"""

from collections.abc import Callable, Sequence
from typing import Literal
import warnings

from etude import Resources
from etude.jobs import TrainingJob
from etude.report import Report
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field
from typing_extensions import deprecated

from manabot.env.decision_settings import DecisionSettings
from manabot.experiment.setup import machine_setup
from manabot.infra.config import (
    V11_REMOVAL,
    ModelConfig,
    ObservationConfig,
    validate_training_head_width,
    validate_training_model,
)
from manabot.recipes.builders import REFERENCE_UPDATES, SelfPlayRecipe
from manabot.recipes.tla_trophy_cohort import LARGE, LARGE_40902, MEDIUM, Preset
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, deck, playable
from manabot.scene.config import SceneConfig
from manabot.training.deck_schedule import DeckSchedule
from manabot.training.decks import UniformDecks
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    Kickstart,
    recommended_training_precision,
)
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import self_play_report
from manabot.training.state.game_errors import GameErrorPolicy
import managym

RECIPE_VERSION = "tla-v4"
TEACHER = LARGE_40902.player(2000)
DEFAULT_TRAINING_RESOURCES = Resources(vram_gb=10, ram_gb=9, vcpus=2)
W384L12_P6 = SceneConfig(
    width=384,
    heads=6,
    depth=12,
    encoder="transformer",
    card_frames=False,
    program_depth=6,
    mlp_mult=4,
    backbone="rmsnorm_swiglu",
)
W256L12_P6 = SceneConfig(
    width=256,
    heads=4,
    depth=12,
    encoder="transformer",
    card_frames=False,
    program_depth=6,
    mlp_mult=4,
    backbone="rmsnorm_swiglu",
)


def training_resources(scene: SceneConfig | None) -> Resources:
    """One run's share of a GPU; `None` is the v11 path."""
    # w384l12 peaks at 14.4 GiB of CUDA allocation and w256l12 at 8.5 GiB.
    if scene is not None and scene.width >= W384L12_P6.width:
        return DEFAULT_TRAINING_RESOURCES.model_copy(update={"vram_gb": 16})
    return DEFAULT_TRAINING_RESOURCES


class Config(SelfPlayRecipe):
    device: Literal["cpu", "mps", "cuda"] = "cuda"
    updates: int = Field(default=MEDIUM.updates, ge=1)
    checkpoint_every: int = Field(default=MEDIUM.checkpoint_every, ge=1)
    streams: int = Field(default=256, ge=2)
    workers: int = Field(default=4, ge=1)
    threads: int = Field(default=2, ge=1)
    rows: int = Field(default=512, ge=1)


def kickstart(
    fade_updates: int,
    *,
    policy_weight: float = 0.2,
    value_weight: float = 0.0,
    schedule: Literal["linear", "cosine"] = "linear",
) -> Kickstart:
    """Default cross-architecture kickstarting schedule (weight 0.2, linear fade)."""
    return Kickstart(
        policy_weight=policy_weight,
        value_weight=value_weight,
        schedule=schedule,
        fade_updates=fade_updates,
    )


def teacher_input(*, name: str = "teacher") -> Input:
    """Etude input binding for the standing recipe's kickstart teacher.

    Swap to `TrainingJob(..., parents={name: ...})` once the next Etude release
    ships parent checkpoint bindings.
    """
    artifact = TEACHER.checkpoint.artifact
    if artifact.sha256 is None or artifact.size_bytes is None:
        raise ValueError(
            f"standing teacher {TEACHER.name} is missing digest or byte size"
        )
    return Input(
        name=name,
        key=f"sha256/{artifact.sha256}",
        sha256=artifact.sha256,
        size_bytes=artifact.size_bytes,
        uri=artifact.uri,
    )


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def stabilized_w384l8() -> ModelConfig:
    return validate_training_model(
        ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=384,
            attention_layers=8,
            num_attention_heads=6,
            attention_feedforward_dim=1536,
            value_aggregation="masked_mean",
            focus_film=True,
            stream_norm=True,
            attention_qk_norm=True,
        )
    )


def settings(
    config: Config,
    *,
    scene: SceneConfig | None = W384L12_P6,
    schedule_steps: int = LARGE.updates,
    deck_source: UniformDecks | None = None,
    deck_schedule: DeckSchedule | None = None,
) -> SelfPlay:
    """The standing run; `scene=None` is the recorded v11 recipe."""
    if deck_source is None:
        pools = playable("train")
        deck_source = UniformDecks(
            decks=tuple(map(deck, pools)),
            entry_ids=tuple(pool.id for pool in pools),
            sampling="uniform-independent-v1",
            decklists="closed",
        )
    local = config.device == "cpu"
    model = observation = decisions = None
    run_settings = config.run_settings
    checkpoint_weights: Literal["ema", "raw"] = "ema"
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    if scene is None:
        warnings.warn(
            f"tla_trophy.settings(scene=None) is {V11_REMOVAL}",
            DeprecationWarning,
            stacklevel=2,
        )
        model = stabilized_w384l8()
        observation = ObservationConfig(
            policy_input_version=11,
            max_facts=2048,
            max_cards_per_player=128,
            max_permanents_per_player=96,
            max_actions=64,
            action_overflow="first-legal",
            max_focus_objects=2,
            max_events=32,
        )
        checkpoint_weights = "raw"
    else:
        validate_training_head_width(scene.width, scene.heads)
        decisions = DecisionSettings(max_actions=64, action_overflow="first-legal")
        # Combat probes edit v11 observation columns.
        run_settings = run_settings.model_copy(update={"combat_probe_every": 0})
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        iteration_schedule=IterationSchedule(
            steps=schedule_steps, reference_steps=REFERENCE_UPDATES
        ),
        tau_scale=0.1,
        advantage_quantile=0.75,
        min_advantage=0.01,
        minibatch_rows=256,
        epochs=1,
        logit_z_loss=1e-4,
    )
    architecture = scene or model
    assert architecture is not None
    precision = recommended_training_precision(config.device, architecture)
    return SelfPlay(
        deck_source=deck_source,
        deck_schedule=deck_schedule,
        observation=observation,
        decisions=decisions,
        model=model,
        scene=scene,
        learning=learning,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        transitions=1 if local else 64,
        workers=config.workers,
        precision=precision,
        collection_rows=config.rows if scene is not None else None,
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights=checkpoint_weights,
        run_settings=run_settings,
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40_000,
            recover_capacity=True,
            unreadable_threshold=0.01 if scene is not None else 0,
        ),
    )


def train_settings(settings: SelfPlay, config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution

    admit_execution(settings.device)
    with track(clocks=CLOCKS, config=config) as run:
        resolved = settings
        if resolved.learning.kickstart is not None and resolved.teacher is None:
            resolved = resolved.model_copy(update={"teacher": run.input("teacher")})
        self_play(resolved, run, updates=config.updates)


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
    inputs: Sequence[Input] = (),
    resources: Resources | None = training_resources(W384L12_P6),
) -> TrainingJob[C]:
    """Declare a training job with its preset's checkpoint grid, caps and machine share."""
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
        inputs=(corpus_input(), *inputs),
        extras=("artifacts",),
        resources=resources,
        max_hours=preset.max_hours,
        max_usd=preset.max_usd,
        max_attempts=preset.max_attempts,
    )


def report() -> Report:
    return self_play_report()
