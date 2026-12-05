"""Exploratory 400-update FRA+VOW bug-hunt and 4-set expanding curriculum probe.

Trains two exploratory `tla-v3` (`w384l8`, `6x64`, QK-RMSNorm, `logit_z_loss=1e-4`,
`epochs=1`, `minibatch_rows=256`, `bf16` CUDA, `IterationSchedule(steps=4000,
reference_steps=10000)`) arms from scratch on seed `40902` (400 updates each, raw
checkpoints every 100 updates, closed decklists, 90% train / 10% holdout splits):

- `fra-vow`: 400 updates on 50% FRA / 50% VOW (`UniformDecks.group_sizes`).
- `uniform-4set`: 400 updates on 25% FDN / 25% VOW / 25% FRA / 25% TLA from `u0`
  (simultaneous 4-set control, added as a follow-up arm).
- `curriculum`: four chained 100-update stages via warm-Adam learner milestones
  (`policies/00000100-learner.safetensors`), expanding evenly across active sets:
  1. `curriculum-s1-fdn` (u0..100): 100% FDN
  2. `curriculum-s2-vow` (u100..200): 50% FDN / 50% VOW
  3. `curriculum-s3-fra` (u200..300): 33% FDN / 33% VOW / 33% FRA
  4. `curriculum-s4-tla` (u300..400): 25% FDN / 25% VOW / 25% FRA / 25% TLA

Evaluations score checkpoints against the `native-v4` heuristic on all four
held-out sets (FRA, VOW, TLA, FDN) over 32 crossed deals per checkpoint (+128
extra deals at the u400 endpoints), plus 32-deal endpoint head-to-head per set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Emit
from etude.jobs import (
    EvalJob,
    ExperimentState,
    TrainingJob,
    TrainingRunSummary,
)
from etude.report import Curve, Matches, Report, Score
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from manabot.data import load_manifest
from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal as TrophyDeal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import (
    ModelConfig,
    ObservationConfig,
    validate_training_model,
)
from manabot.infra.identity import StrictModel
from manabot.infra.provenance import source_bundle_sha256
from manabot.pools import Pool, PoolSplit
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.recipes.tla_trophy_cohort import LARGE
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    deck,
    read_playable_pools,
    read_pools,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
from manabot.training.decks import UniformDecks
from manabot.training.learning import (
    DampedPolicyLearning,
    IterationSchedule,
    recommended_training_precision,
)
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves, head_to_head
from manabot.training.state.game_errors import GameErrorPolicy
import managym

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


ROOT = Path(__file__).resolve().parents[1]

type Population = Literal["fra", "vow", "tla", "fdn"]
POPULATIONS: tuple[Population, ...] = ("fra", "vow", "tla", "fdn")

POOL_MANIFEST_PATHS: dict[Population, str] = {
    "fra": "experiments/data/fra/pools-v1/corpus.json",
    "vow": "experiments/data/vow/pools-v1/corpus.json",
    "tla": TLA_POOLS,
    "fdn": "experiments/data/mtg540/pools-v1/corpus.json",
}

BASE_SEEDS: dict[Population, int] = {
    "fra": 71600,
    "vow": 58200,
    "tla": 40900,
    "fdn": 54000,
}

SEED = 40902
TOTAL_UPDATES = 400
STAGE_UPDATES = 100
CHECKPOINT_EVERY = 100

BASE_DEALS = range(32)
EXTRA_DEALS = range(32, 160)

type ArmName = Literal[
    "fra-vow",
    "uniform-4set",
    "curriculum-s1-fdn",
    "curriculum-s2-vow",
    "curriculum-s3-fra",
    "curriculum-s4-tla",
]


@dataclass(frozen=True)
class Arm:
    name: ArmName
    label: str
    populations: tuple[Population, ...]
    updates: int
    seed: int = SEED
    stage_offset: int = 0
    parent: ArmName | None = None
    max_hours: float = 8.0
    max_usd: Decimal = Decimal("1.75")
    max_attempts: int = 4


ARMS: tuple[Arm, ...] = (
    Arm(
        name="fra-vow",
        label="FRA + VOW 50/50 (u0-400)",
        populations=("fra", "vow"),
        updates=TOTAL_UPDATES,
        seed=40903,
        stage_offset=0,
        parent=None,
        max_hours=24.0,
        max_usd=Decimal("4.50"),
        max_attempts=6,
    ),
    Arm(
        name="uniform-4set",
        label="Uniform 4-set 25/25/25/25 (u0-400)",
        populations=("fdn", "vow", "fra", "tla"),
        updates=TOTAL_UPDATES,
        seed=SEED,
        stage_offset=0,
        parent=None,
        max_hours=24.0,
        max_usd=Decimal("4.50"),
        max_attempts=6,
    ),
    Arm(
        name="curriculum-s1-fdn",
        label="Curriculum S1: FDN (u0-100)",
        populations=("fdn",),
        updates=STAGE_UPDATES,
        stage_offset=0,
        parent=None,
    ),
    Arm(
        name="curriculum-s2-vow",
        label="Curriculum S2: FDN+VOW (u100-200)",
        populations=("fdn", "vow"),
        updates=STAGE_UPDATES,
        stage_offset=STAGE_UPDATES,
        parent="curriculum-s1-fdn",
    ),
    Arm(
        name="curriculum-s3-fra",
        label="Curriculum S3: FDN+VOW+FRA (u200-300)",
        populations=("fdn", "vow", "fra"),
        updates=STAGE_UPDATES,
        stage_offset=STAGE_UPDATES * 2,
        parent="curriculum-s2-vow",
    ),
    Arm(
        name="curriculum-s4-tla",
        label="Curriculum S4: FDN+VOW+FRA+TLA (u300-400)",
        populations=("fdn", "vow", "fra", "tla"),
        updates=STAGE_UPDATES,
        stage_offset=STAGE_UPDATES * 3,
        parent="curriculum-s3-fra",
    ),
)
ARMS_BY_NAME: dict[ArmName, Arm] = {arm.name: arm for arm in ARMS}


# -- Frozen pool corpora ------------------------------------------------------


def corpus_input(population: Population) -> Input:
    manifest_path = POOL_MANIFEST_PATHS[population]
    entry = load_manifest().files[manifest_path]
    return Input(
        name=f"{population}_pools.json",
        key=f"sha256/{entry.sha256}",
        sha256=entry.sha256,
        size_bytes=entry.bytes,
        uri=(ROOT / manifest_path).as_uri(),
    )


def corpus_path(population: Population) -> Path:
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    if directory:
        return Path(directory) / f"{population}_pools.json"
    return ROOT / POOL_MANIFEST_PATHS[population]


@cache
def playable(population: Population, split: PoolSplit) -> tuple[Pool, ...]:
    return read_playable_pools(
        corpus_path(population), corpus_input(population).sha256, split
    )


def training_deck_source(populations: Sequence[Population]) -> UniformDecks:
    """Uniformly sample an active set per seat, then a training deck from that set."""
    decks: list[managym.Deck] = []
    entry_ids: list[str] = []
    group_sizes: list[int] = []
    for population in populations:
        pools = playable(population, "train")
        for pool in pools:
            decks.append(deck(pool))
            entry_ids.append(f"{population}:{pool.id}")
        group_sizes.append(len(pools))
    return UniformDecks(
        decks=tuple(decks),
        entry_ids=tuple(entry_ids),
        sampling="uniform-independent-v1",
        decklists="closed",
        group_sizes=tuple(group_sizes) if len(group_sizes) > 1 else (),
    )


# -- Training -----------------------------------------------------------------


class Config(tla_trophy.Config):
    arm: ArmName = "fra-vow"
    stage_offset: int = Field(default=0, ge=0)


def settings(config: Config) -> SelfPlay:
    from manabot.training.loops.self_play import SelfPlay

    arm = ARMS_BY_NAME[config.arm]
    local = config.device == "cpu"
    model = validate_training_model(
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
    learning = DampedPolicyLearning(
        gradient="damped_policy",
        iteration_schedule=IterationSchedule(
            steps=LARGE.updates, reference_steps=REFERENCE_UPDATES
        ),
        tau_scale=0.1,
        advantage_quantile=0.75,
        min_advantage=0.01,
        minibatch_rows=256,
        epochs=1,
        logit_z_loss=1e-4,
    )
    if config.stage_offset > 0:
        lr, tau = learning.rates(config.stage_offset + 1)
        learning = learning.model_copy(
            update={
                "learning_rate_min": lr,
                "learning_rate_max": lr,
                "warmup_updates": 0,
                "tau_scale": tau,
                "tau_power": 0.0,
            }
        )
    precision = recommended_training_precision(config.device, model)
    return SelfPlay(
        deck_source=training_deck_source(arm.populations),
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
        model=model,
        learning=learning,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        transitions=1 if local else 64,
        workers=config.workers,
        precision=precision,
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


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution
    from manabot.training.loops.self_play import CLOCKS, self_play

    resolved = settings(config)
    admit_execution(resolved.device)
    with track(clocks=CLOCKS, config=config) as run:
        if config.stage_offset > 0:
            resolved = resolved.model_copy(update={"pretrained": run.input("start")})
        self_play(resolved, run, updates=config.updates)


def _finished_stage_milestone(
    state: ExperimentState | None, stage_name: ArmName, updates: int
) -> Input | None:
    if state is None:
        return None
    target = f"policies/{updates:08d}-learner.safetensors"
    for run in state.runs:
        if run.launch == stage_name and run.state == "finished":
            for member in run.out:
                if member.path == target:
                    return member.input("start")
    return None


def _training_job(
    arm: Arm,
    *,
    revision: str | None = None,
    start_input: Input | None = None,
) -> TrainingJob[Config]:
    config = Config(
        arm=arm.name,
        stage_offset=arm.stage_offset,
        updates=arm.updates,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    smoke = tla_trophy.smoke_config(
        Config,
        arm=arm.name,
        stage_offset=arm.stage_offset,
    )
    corpus_inputs = tuple(corpus_input(pop) for pop in arm.populations)
    extra_inputs = (start_input,) if start_input is not None else ()
    return TrainingJob(
        name=arm.name,
        train=train,
        config=config,
        smoke=smoke,
        environment=tuple(
            Variable(name=variable, value=str(config.threads))
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        seeds=(arm.seed,),
        repo=str(ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts"),
        inputs=(*corpus_inputs, *extra_inputs),
        extras=("artifacts",),
        max_hours=arm.max_hours,
        max_usd=arm.max_usd,
        max_attempts=arm.max_attempts,
    )


def training_jobs(
    state: ExperimentState | None = None,
    revision: str | None = None,
) -> list[TrainingJob[Config]]:
    """Declare FRA+VOW and every curriculum stage whose parent learner finished."""
    jobs: list[TrainingJob[Config]] = []
    for arm in ARMS:
        if arm.parent is None:
            jobs.append(_training_job(arm, revision=revision))
            continue
        parent = ARMS_BY_NAME[arm.parent]
        milestone = _finished_stage_milestone(state, parent.name, parent.updates)
        if milestone is not None:
            jobs.append(_training_job(arm, revision=revision, start_input=milestone))
    return jobs


# -- Evaluation ---------------------------------------------------------------


class Deal(StrictModel):
    population: Population
    first: int
    second: int
    seed: int
    precision: EvalPrecision = Field(
        default="float32", exclude_if=lambda value: value == "float32"
    )


def held_out_deal(
    population: Population, index: int, precision: EvalPrecision = "float32"
) -> Deal:
    return Deal(
        population=population,
        first=index * 2,
        second=index * 2 + 1,
        seed=BASE_SEEDS[population] + index,
        precision=precision,
    )


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    deal = Deal.model_validate(match.config)
    path = corpus_path(deal.population)
    sha = corpus_input(deal.population).sha256
    return held_out_pairing(
        TrophyDeal(
            first=deal.first,
            second=deal.second,
            seed=deal.seed,
            precision=deal.precision,
        ),
        path,
        sha,
        arena=f"fra-vow-curriculum-{deal.population}",
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    populations = {Deal.model_validate(match.config).population for match in matches}
    for population in sorted(populations):
        read_pools(corpus_path(population), corpus_input(population).sha256, "held_out")
    play_deals(matches, emit, pairing_spec)


def _environment(population: Population) -> Environment:
    source = corpus_input(population)
    return Environment(
        name=f"fra-vow-curriculum-{population}",
        files=source_bundle_sha256(scoring_sources()),
        config={
            "population": population,
            "pools": source.sha256,
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
        },
    )


def _seatings(
    population: Population,
    deal_indices: range,
    label_prefix: str,
    opponent: CheckpointPlayer | None = None,
    *,
    first_seat: CheckpointSlot | CheckpointPlayer = CheckpointSlot(),
    tags: tuple[str, ...] = (),
) -> tuple[Seating, ...]:
    second_seat = trophy_heuristic(HEURISTIC_VERSION) if opponent is None else opponent
    return tuple(
        Seating(
            name=f"{label_prefix} deal {i + 1}",
            players=(first_seat, second_seat),
            config=held_out_deal(population, i),
            games=1,
            seeds="one",
            tags=tags,
        )
        for i in deal_indices
    )


def _eval_job(
    name: str,
    population: Population,
    checkpoints: Sequence[CheckpointRecord],
    seatings: tuple[Seating, ...],
    *,
    max_hours: float = 1.5,
) -> EvalJob:
    from experiments.fra_vow_curriculum import play_batch as batch_runner

    return EvalJob(
        play_batch=batch_runner,
        checkpoints=tuple(checkpoints),
        tournament=Benchmark(
            name=name,
            environment=_environment(population),
            seatings=seatings,
            rollups=CARD_ROLLUPS,
        ),
        inputs=(corpus_input(population),),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=max_hours,
        max_usd=Decimal("1.30"),
        max_attempts=1,
    )


def _h2h_seating_names(
    population: Population,
    deals: range,
    pair: str = "fra-vow vs curriculum",
) -> tuple[str, ...]:
    prefix = f"{population.upper()} {pair}"
    return tuple(f"{prefix} deal {i + 1}" for i in deals)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    runs_by_arm: dict[ArmName, list[TrainingRunSummary]] = {
        arm.name: [
            run
            for run in state.runs
            if run.launch == arm.name
            and (
                run.state != "failed"
                or any(c.at.get("updates", 0) > 0 for c in run.checkpoints)
            )
        ]
        for arm in ARMS
    }
    base_jobs: list[EvalJob] = []
    extra_jobs: list[EvalJob] = []

    fra_vow_u400 = [
        c
        for run in runs_by_arm["fra-vow"]
        for c in run.checkpoints
        if c.at.get("updates") == TOTAL_UPDATES
    ]
    uniform_u400 = [
        c
        for run in runs_by_arm["uniform-4set"]
        for c in run.checkpoints
        if c.at.get("updates") == TOTAL_UPDATES
    ]
    curr_final = [
        c
        for run in runs_by_arm["curriculum-s4-tla"]
        for c in run.checkpoints
        if c.at.get("updates") == STAGE_UPDATES
    ]

    for population in POPULATIONS:
        for arm in ARMS:
            all_ckpts = [c for run in runs_by_arm[arm.name] for c in run.checkpoints]
            # Chained stages inherit update 0 from their parent's final checkpoint.
            ckpts = (
                [c for c in all_ckpts if c.at.get("updates", 0) > 0]
                if arm.parent is not None
                else all_ckpts
            )
            if not ckpts:
                continue
            prefix = "fvc3" if arm.name == "uniform-4set" else "fvc2"
            tag = f"{population}-v2-heur-{arm.name}"
            base_jobs.append(
                _eval_job(
                    f"{prefix}-{population}-heur-32-{arm.name}",
                    population,
                    ckpts,
                    _seatings(
                        population,
                        BASE_DEALS,
                        f"{population.upper()} held-out",
                        tags=(tag,),
                    ),
                )
            )
            if arm.name in ("fra-vow", "uniform-4set", "curriculum-s4-tla"):
                endpoint = [c for c in ckpts if c.at.get("updates") == arm.updates]
                if endpoint:
                    extra_jobs.append(
                        _eval_job(
                            f"{prefix}-{population}-heur-extra-128-{arm.name}",
                            population,
                            endpoint,
                            _seatings(
                                population,
                                EXTRA_DEALS,
                                f"{population.upper()} held-out",
                                tags=(tag,),
                            ),
                            max_hours=2.5,
                        )
                    )

        if fra_vow_u400 and curr_final:
            opponent = checkpoint_player(curr_final[-1].ref)
            extra_jobs.append(
                _eval_job(
                    f"fvc2-{population}-h2h-32-u400",
                    population,
                    (fra_vow_u400[-1],),
                    _seatings(
                        population,
                        BASE_DEALS,
                        f"{population.upper()} fra-vow vs curriculum",
                        opponent,
                        tags=(f"{population}-v2-h2h-u400",),
                    ),
                )
            )

        if uniform_u400 and curr_final:
            opponent = checkpoint_player(curr_final[-1].ref)
            extra_jobs.append(
                _eval_job(
                    f"fvc3-{population}-h2h-32-uniform-vs-curriculum-u400",
                    population,
                    (uniform_u400[-1],),
                    _seatings(
                        population,
                        BASE_DEALS,
                        f"{population.upper()} uniform-4set vs curriculum",
                        opponent,
                        tags=(f"{population}-v3-h2h-uniform-vs-curriculum-u400",),
                    ),
                )
            )

        if uniform_u400 and fra_vow_u400:
            opponent = checkpoint_player(fra_vow_u400[-1].ref)
            extra_jobs.append(
                _eval_job(
                    f"fvc3-{population}-h2h-32-uniform-vs-fra-vow-u400",
                    population,
                    (uniform_u400[-1],),
                    _seatings(
                        population,
                        BASE_DEALS,
                        f"{population.upper()} uniform-4set vs fra-vow",
                        opponent,
                        tags=(f"{population}-v3-h2h-uniform-vs-fra-vow-u400",),
                    ),
                )
            )

    return [*base_jobs, *extra_jobs]


# -- Report -------------------------------------------------------------------


def report() -> Report:
    heuristic_curves = tuple(
        Curve(
            title=f"{population.upper()} held-out: score against native-v4 heuristic",
            matches=tuple(
                Matches(tag=f"{population}-v2-heur-{arm.name}") for arm in ARMS
            ),
        )
        for population in POPULATIONS
    )
    h2h_curves = (
        *(
            head_to_head(
                f"{population.upper()} held-out: FRA+VOW vs Curriculum (u400)",
                _h2h_seating_names(population, BASE_DEALS),
            )
            for population in POPULATIONS
        ),
        *(
            head_to_head(
                f"{population.upper()} held-out: Uniform 4-set vs Curriculum (u400)",
                _h2h_seating_names(
                    population, BASE_DEALS, "uniform-4set vs curriculum"
                ),
            )
            for population in POPULATIONS
        ),
        *(
            head_to_head(
                f"{population.upper()} held-out: Uniform 4-set vs FRA+VOW (u400)",
                _h2h_seating_names(population, BASE_DEALS, "uniform-4set vs fra-vow"),
            )
            for population in POPULATIONS
        ),
    )
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            *heuristic_curves,
            *h2h_curves,
            *behaviour_curves(
                matches=(
                    Matches(tag="fra-v2-heur-fra-vow"),
                    Matches(tag="vow-v2-heur-fra-vow"),
                )
            ),
        ),
        labels={arm.name: arm.label for arm in ARMS},
        perf=PERF,
        ml=ML,
    )
