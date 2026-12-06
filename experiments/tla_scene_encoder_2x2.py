"""Train matched Scene encoders on the TLA trophy population.

See reports/tla_scene_encoder_2x2.md for complete-deal strength results.
"""

from collections.abc import Sequence
from decimal import Decimal
from functools import cache
from itertools import combinations
import os
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, Environment, Match, Seating, checkpoint_player
from etude.eval.result import Emit
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingJob
from etude.report import Report, Series, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import tla_scene_object_stats
from experiments.tla_scene_object_stats import (
    FDN_CORPUS,
    FDN_CORPUS_SHA256,
    FDN_DEALS,
    PANEL,
    checkpoint_at_time,
    deal_seatings,
    fdn_pools,
)
from manabot.data import load_manifest
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    ARENA as TLA_ARENA,
    Deal,
    filtered_pool_pairing,
    held_out_deal,
    scoring_sources,
    trophy_heuristic,
    trophy_pairings,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, ObservationConfig, validate_training_model
from manabot.infra.provenance import source_bundle_sha256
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
ENDPOINT = 300
SMOKE_UPDATES = 10
ARMS: tuple[tuple[str, Encoder, bool], ...] = (
    ("gru-base", "gru", False),
    ("gru-frames", "gru", True),
    ("tf-base", "transformer", False),
    ("tf-frames", "transformer", True),
)
WIDTH, HEADS, DEPTH = 160, 5, 8
NATIVE = "native-v4"
STUDY = "tla-scene-encoder-2x2"
FDN_ARENA = f"{STUDY}-fdn"
FDN_INPUT_NAME = "fdn-pools.json"
TLA_DEALS = tuple(held_out_deal(index) for index in PANEL)
ARM_NAMES = tuple(name for name, _, _ in ARMS)
COHORT = "cast-pricing"
COHORT_JOBS = {f"{arm}-{COHORT}": arm for arm in ARM_NAMES}
# Each raw checkpoint identifies the reviewed timing and parity run for its encoder.
GRID_SMOKE_CHECKPOINTS = {
    "gru-frames-cast-pricing-smoke": "d258a741d7d91cbb18a17b8bdb7d4103d951ed7c836d300c9ee9d145624a8a28",
    "tf-frames-cast-pricing-smoke": "0f3a91dc4f02d52c07c0105c3166c22da29ab1a6fa72c1e17ab4e931f5164b6d",
}
PRIMARY_EDGES = (
    ("tf-base", "gru-base"),
    ("tf-frames", "gru-frames"),
    ("gru-frames", "gru-base"),
    ("tf-frames", "tf-base"),
)
ALL_PAIRS = tuple(combinations(reversed(ARM_NAMES), 2))
NATIVE_PAIRS = tuple((arm, NATIVE) for arm in ARM_NAMES)
COMPARISONS = {
    "equal-time": ALL_PAIRS + NATIVE_PAIRS,
    "early": PRIMARY_EDGES + NATIVE_PAIRS,
    "equal-update": ALL_PAIRS + NATIVE_PAIRS,
    "own-u50": tuple((arm, arm) for arm in ARM_NAMES),
    "fdn": PRIMARY_EDGES + (("tf-frames", "gru-base"),) + NATIVE_PAIRS,
}

CUDA_GATE = """\
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); assert torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_name()'
uv run --no-sync --with pytest==9.0.2 python -m pytest -qs tests/training/test_scene_self_play.py -k blackwell_scene_study_parity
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


def grid_admitted(state: ExperimentState) -> bool:
    receipts = {
        (run.launch, receipt.artifact.sha256)
        for run in state.runs
        if run.seed == SEEDS[0]
        and (receipt := run.final) is not None
        and receipt.at.get("updates") == SMOKE_UPDATES
        and receipt.at.get("training_seconds", 0) > 0
    }
    return GRID_SMOKE_CHECKPOINTS.items() <= receipts


def training_jobs(
    state: ExperimentState, revision: str = "HEAD"
) -> list[TrainingJob[Config]]:
    model()
    setup = machine_setup(" --extra artifacts")
    grid = grid_admitted(state)
    jobs = []
    for arm, encoder, frames in ARMS:
        if not frames and not grid:
            continue
        name = f"{arm}-{COHORT}"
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
            max_hours=5,
            max_usd=Decimal("1.95"),
            max_attempts=1,
        )
        if not grid:
            # Time both encoder families with the more expensive frame layout.
            job = job.model_copy(
                update={
                    "name": f"{name}-smoke",
                    "config": config.model_copy(
                        update={
                            "updates": SMOKE_UPDATES,
                            "checkpoint_every": SMOKE_UPDATES,
                        }
                    ),
                    "seeds": SEEDS[:1],
                    "setup": setup + CUDA_GATE,
                    "max_hours": 0.75,
                    "max_usd": Decimal("2.10"),
                }
            )
        jobs.append(job)
    return jobs


@cache
def held_out_panel() -> tuple[Deal, ...]:
    """Keep the frozen deal positions and certify against the full training roster."""
    training = {entry.identity for entry in training_decks().decks}
    pools = read_pools(corpus_path(), tla_trophy.corpus_input().sha256, "held_out")
    for deal in TLA_DEALS:
        for index in (deal.first, deal.second):
            pool = pools[index]
            if (
                unsupported_pool_cards(pool)
                or tla_trophy.deck(pool).identity in training
            ):
                raise ValueError(
                    f"held-out TLA deal {deal.seed} cannot admit pool {pool.id}"
                )
    return TLA_DEALS


def seed_checkpoints(state: ExperimentState, seed: int) -> dict[str, Checkpoints]:
    checkpoints = {}
    for run in state.runs:
        arm = COHORT_JOBS.get(run.launch)
        if arm is None or run.seed != seed:
            continue
        if arm in checkpoints:
            raise ValueError(f"multiple runs for {run.launch}@{seed}")
        checkpoints[arm] = run.checkpoints
    return checkpoints


def at_update(
    checkpoints: dict[str, Checkpoints], update: int
) -> dict[str, CheckpointRecord]:
    return {
        arm: record
        for arm, line in checkpoints.items()
        if (record := line.at("updates", update).last) is not None
    }


def equal_time(
    checkpoints: dict[str, Checkpoints], endpoints: dict[str, CheckpointRecord]
) -> dict[str, CheckpointRecord]:
    if len(endpoints) != len(ARMS):
        return {}
    budget = min(record.at["training_seconds"] for record in endpoints.values())
    return {arm: checkpoint_at_time(line, budget) for arm, line in checkpoints.items()}


def comparison_tag(stage: str, first: str, second: str, seed: int) -> str:
    return f"{stage}-{first}-vs-{second}-{seed}"


def stage_deals(stage: str, tla_panel: tuple[Deal, ...]) -> tuple[Deal, ...]:
    if stage == "fdn":
        return FDN_DEALS
    return tla_panel[:16] if stage == "own-u50" else tla_panel


def comparison_seatings(
    state: ExperimentState, stage: str
) -> tuple[Seating[Deal], ...]:
    seats = []
    native = trophy_heuristic(NATIVE)
    for seed in SEEDS:
        checkpoints = seed_checkpoints(state, seed)
        endpoints = at_update(checkpoints, ENDPOINT)
        match stage:
            case "equal-time":
                candidates = equal_time(checkpoints, endpoints)
            case "early":
                candidates = at_update(checkpoints, 200)
            case _:
                candidates = endpoints
        controls = at_update(checkpoints, 50) if stage == "own-u50" else candidates
        if len(candidates) != len(ARMS) or len(controls) != len(ARMS):
            continue
        deals = stage_deals(stage, () if stage == "fdn" else held_out_panel())
        for first, second in COMPARISONS[stage]:
            seats.extend(
                deal_seatings(
                    comparison_tag(stage, first, second, seed),
                    checkpoint_player(candidates[first].ref),
                    native
                    if second == NATIVE
                    else checkpoint_player(controls[second].ref),
                    deals,
                )
            )
    return tuple(seats)


def fdn_input() -> Input:
    entry = load_manifest().files[FDN_CORPUS.relative_to(tla_trophy.ROOT).as_posix()]
    if entry.sha256 != FDN_CORPUS_SHA256:
        raise ValueError("FDN manifest no longer identifies the frozen pools")
    return Input(
        name=FDN_INPUT_NAME,
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=FDN_CORPUS.as_uri(),
    )


def fdn_pairing(match: Match[Deal]) -> PairingSpec:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    path = Path(directory) / FDN_INPUT_NAME if directory else FDN_CORPUS
    return filtered_pool_pairing(
        Deal.model_validate(match.config),
        fdn_pools(path),
        FDN_CORPUS_SHA256,
        arena=FDN_ARENA,
    )


def play_tla(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, trophy_pairings(), device="cpu", replay_workers=2)


def play_fdn(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, fdn_pairing, device="cpu", replay_workers=2)


def eval_jobs(
    state: ExperimentState, *, scoring_files: str | None = None
) -> list[EvalJob]:
    from experiments.tla_scene_encoder_2x2 import play_fdn, play_tla

    schedules = {stage: comparison_seatings(state, stage) for stage in COMPARISONS}
    if not any(schedules.values()):
        return []
    files = scoring_files or source_bundle_sha256(
        [
            *scoring_sources(),
            Path(__file__).resolve(),
            Path(tla_scene_object_stats.__file__).resolve(),
        ]
    )
    jobs = []
    for stage, seats in schedules.items():
        if not seats:
            continue
        fdn = stage == "fdn"
        arena = FDN_ARENA if fdn else TLA_ARENA
        source = fdn_input() if fdn else tla_trophy.corpus_input()
        environment = Environment(
            name=arena,
            files=files,
            config={
                "pools": source.sha256,
                "deals": [
                    deal.seed for deal in (FDN_DEALS if fdn else held_out_panel())
                ],
                "heuristic_version": NATIVE,
                "card_digest": managym.world_identity()["card_digest"],
            },
        )
        jobs.append(
            EvalJob(
                play_batch=play_fdn if fdn else play_tla,
                workers=1,
                tournament=Benchmark(
                    name=f"{STUDY}-{stage}", environment=environment, seatings=seats
                ),
                inputs=(source,),
                environment=(Variable(name="MANABOT_EVAL_DEVICE", value="cpu"),),
                setup=machine_setup(" --extra artifacts --extra evaluation"),
                extras=("artifacts", "evaluation"),
                max_hours=24,
                max_attempts=1,
            )
        )
    return jobs


def report() -> Report:
    return Report(
        title="Scene program encoders and card frames on Blackwell",
        summary=(
            "The frames-off Transformer played the GRU nearly even at equal time "
            "and scored better against the common heuristic in both seeds."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("scene", "architecture", "tla", "fdn", "blackwell"),
        revisit=(
            "Repeat the encoder comparison at fixed GPU occupancy with more seeds.",
            "Retest card frames where their added fields affect play.",
        ),
        lead=Series(
            title="Reserved VRAM in the corrected cohort",
            keys=("coordinates/vram_peak_bytes",),
            unit="bytes",
            jobs=tuple(COHORT_JOBS),
            caption="Both encoders fit the packed Blackwell run, with the Transformer reserving more memory.",
        ),
        body=markdown_file("reports/tla_scene_encoder_2x2.md"),
        clock="updates",
        evals=(),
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
