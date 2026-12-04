"""Train matched Scene encoders on the TLA trophy population."""

from decimal import Decimal
from functools import cache
from typing import Literal

from etude.jobs import TrainingJob
from etude.report import Report, Series
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import Field

from experiments.tla_scene_object_stats import PANEL
from manabot.eval.tla_trophy_deals import Deal, held_out_deal
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, ObservationConfig, validate_training_model
from manabot.infra.run_settings import RunSettings
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import (
    corpus_path,
    read_pools,
    unsupported_pool_cards,
)
from manabot.scene.config import Encoder, SceneConfig
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy
import managym

SEEDS = (73701, 73702)
ENDPOINT = 400
SMOKE_UPDATES = 10
ARMS: tuple[tuple[str, Encoder, bool], ...] = (
    ("gru-base", "gru", False),
    ("gru-frames", "gru", True),
    ("tf-base", "transformer", False),
    ("tf-frames", "transformer", True),
)
WIDTH, HEADS, DEPTH = 160, 5, 8

CUDA_GATE = """\
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); assert torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_name()'
uv run --no-sync --with pytest==9.0.2 python -m pytest -qs tests/training/test_scene_self_play.py -k 'train_mode_collection_and_learner_agree and cuda'
"""


class Config(RunSettings):
    encoder: Encoder = "gru"
    card_frames: bool = False
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = Field(default=ENDPOINT, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    streams: int = Field(default=32, ge=2)
    workers: int = Field(default=2, ge=1)
    combat_probe_every: int = 0


@cache
def training_decks() -> UniformDecks:
    pools = tla_trophy.playable("train")
    return UniformDecks(
        decks=tuple(tla_trophy.deck(pool) for pool in pools),
        entry_ids=tuple(pool.id for pool in pools),
        sampling="uniform-independent-v1",
        decklists="closed",
    )


def model() -> ModelConfig:
    return validate_training_model(
        ModelConfig(
            world=managym.WORLD_SETUP,
            hidden_dim=WIDTH,
            num_attention_heads=HEADS,
            attention_layers=DEPTH,
            attention_feedforward_dim=4 * WIDTH,
            value_aggregation="masked_mean",
            focus_film=True,
            stream_norm=True,
            attention_qk_norm=True,
        )
    )


def settings(config: Config) -> SelfPlay:
    network = model()
    return SelfPlay(
        deck_source=training_decks(),
        model=network,
        scene=SceneConfig(
            network.hidden_dim,
            network.num_attention_heads,
            network.attention_layers,
            encoder=config.encoder,
            card_frames=config.card_frames,
        ),
        observation=ObservationConfig(
            policy_input_version=11,
            max_facts=2048,
            max_cards_per_player=128,
            max_permanents_per_player=96,
            max_actions=64,
            action_overflow="first-legal",
            max_focus_objects=2,
            max_events=32,
        ),
        learning=DampedPolicyLearning(
            gradient="damped_policy",
            iteration_schedule=IterationSchedule(steps=2000, reference_steps=10_000),
            tau_scale=0.1,
            advantage_quantile=0.75,
            min_advantage=0.01,
            minibatch_rows=64,
            epochs=1,
            logit_z_loss=1e-4,
            ema=0.999,
        ),
        device=config.device,
        streams=config.streams,
        transitions=1 if config.device == "cpu" else 64,
        workers=config.workers,
        threads=1,
        precision="bf16" if config.device == "cuda" else "float32",
        batch_closure="complete-games",
        collection_rows=32,
        learner_rows=64,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="raw",
        run_settings=config.run_settings,
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40_000,
            recover_capacity=True,
            unreadable_threshold=0.01,
        ),
    )


def train(config: Config) -> None:
    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings(config), run, updates=config.updates)


def training_jobs(revision: str = "HEAD") -> list[TrainingJob[Config]]:
    model()
    setup = machine_setup(" --extra artifacts")
    jobs = []
    for name, encoder, frames in ARMS:
        config = Config(encoder=encoder, card_frames=frames)
        local = config.model_copy(
            update={
                "device": "cpu",
                "updates": 1,
                "checkpoint_every": 1,
                "streams": 2,
                "workers": 1,
            }
        )
        job = TrainingJob(
            name=name,
            train=train,
            config=config,
            smoke=local,
            seeds=SEEDS,
            repo=str(tla_trophy.ROOT),
            revision=revision,
            setup=setup,
            inputs=(tla_trophy.corpus_input(),),
            extras=("artifacts",),
            environment=tuple(
                Variable(name=variable, value="1")
                for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            max_hours=6,
            max_usd=Decimal("16.50"),
            max_attempts=1,
        )
        jobs.append(job)
        if frames:
            # Time both encoder families with the more expensive frame layout.
            jobs.append(
                job.model_copy(
                    update={
                        "name": f"{name}-smoke",
                        "config": config.model_copy(
                            update={
                                "updates": SMOKE_UPDATES,
                                "checkpoint_every": SMOKE_UPDATES,
                            }
                        ),
                        "seeds": SEEDS[:1],
                        "setup": setup + CUDA_GATE
                        if encoder == "transformer"
                        else setup,
                        "max_hours": 0.75,
                        "max_usd": Decimal("2.10"),
                    }
                )
            )
    return jobs


@cache
def held_out_panel() -> tuple[Deal, ...]:
    """Keep the frozen deal positions and certify against the full training roster."""
    training = {entry.identity for entry in training_decks().decks}
    pools = read_pools(corpus_path(), tla_trophy.corpus_input().sha256, "held_out")
    deals = tuple(held_out_deal(index) for index in PANEL)
    for deal in deals:
        for index in (deal.first, deal.second):
            pool = pools[index]
            if (
                unsupported_pool_cards(pool)
                or tla_trophy.deck(pool).identity in training
            ):
                raise ValueError(
                    f"held-out TLA deal {deal.seed} cannot admit pool {pool.id}"
                )
    return deals


def report() -> Report:
    return Report(
        clock="updates",
        ml=(
            *ML,
            *(
                Series(
                    title=f"Scene module {measure} norms",
                    keys=tuple(
                        f"numerical/module_{measure}_norm/{module}"
                        for module in (
                            "gru",
                            "transformer",
                            "program_norm",
                            "blocks",
                            "words",
                            "score",
                            "value",
                        )
                    ),
                    scale="log",
                    unit="L2",
                )
                for measure in ("parameter", "gradient")
            ),
        ),
        perf=PERF,
    )
