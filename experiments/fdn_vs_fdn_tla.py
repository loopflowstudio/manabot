"""Exploratory FDN vs FDN+TLA kickstarted self-play (800 updates on L4) and FDN bug-hunting.

Trains two paired `w160l8` arms (seed 40902, 800 updates, ~206k games each)
packed onto a single two-slot L4 GPU, both kickstarted with a linearly decaying
forward-KL teacher loss (`policy_weight=0.2`, `fade_updates=400`, exact zero on
updates 401..800) from the standing TLA champion (`tla_trophies_colab_500k_v2/
w160l8@40902` update 2000):

- `fdn-only`: playable FDN 17Lands PremierDraft trophy training pools only.
- `fdn-tla`: playable FDN + TLA 17Lands PremierDraft trophy training pools.

Both arms use the standing TLA trophy stack (`OBSERVATION` v11, closed decklists
with full sideboards, `w160l8` with `focus_film=True` and `stream_norm=True`,
`tau_scale=0.1`, `IterationSchedule(steps=2000, reference_steps=10000)`,
`streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32
CUDA, bucketed shapes, live tokens, raw checkpoints every 100 updates).

Evaluations score checkpoints on both FDN held-out and TLA held-out trophy deals
(paired crossed seats and decks, `native-v4` heuristic, `fdn-tla` vs `fdn-only`
head-to-head, both arms vs the frozen TLA teacher anchor, self half-training on
FDN, and 160-deal / 640-game endpoint density at update 800).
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
    Aligned,
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Environment,
    Fraction,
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
    checkpoint_inputs_for,
)
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score, markdown_file
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import tla_trophies as trophies
from experiments.mana_taps import OBSERVATION
from experiments.tla_frontier import learning, model
from manabot.data import load_manifest
from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.pairing import PairingSpec
from manabot.experiment.setup import machine_setup
from manabot.infra.identity import StrictModel, canonical_sha256
from manabot.pools import Pool, PoolCorpus, PoolSplit
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
from manabot.training.decks import UniformDecks
from manabot.training.learning import IterationSchedule, Kickstart
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves, head_to_head
from manabot.training.state.game_errors import GameErrorPolicy
import managym

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


ROOT = Path(__file__).resolve().parents[1]
FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"
TLA_POOLS = trophies.POOLS

type Population = Literal["fdn", "tla"]
POPULATIONS: tuple[Population, Population] = ("fdn", "tla")

SEED = 40902
UPDATES = 800
SCHEDULE_STEPS = 2_000
CHECKPOINT_EVERY = 100
TAU_SCALE = 0.1
KICKSTART_POLICY_WEIGHT = 0.2
KICKSTART_FADE_UPDATES = 400

BASE_DEALS = range(32)
EXTRA_DEALS = range(32, 160)
H2H_UPDATES: tuple[int, ...] = tuple(range(100, UPDATES + 1, 100))
TEACHER_UPDATES: tuple[int, ...] = (200, 400, 600, 800)

# Standing TLA champion: `tla_trophies_colab_500k_v2/w160l8@40902` update 2000
# (89.0% vs native-v3 heuristic; 66.1% vs native-v4 heuristic on 160 TLA deals).
TEACHER_FILE = "out/policies/00002000-raw.safetensors"
TEACHER = CheckpointRecord(
    experiment="tla_trophies_colab_500k_v2",
    run="w160l8@40902",
    ordinal=21,
    at={"updates": 2000},
    file=TEACHER_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/tla_trophies_colab_500k_v2/w160l8@40902/{TEACHER_FILE}",
        sha256="26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37",
        size_bytes=27_688_498,
    ),
)
TEACHER_PLAYER: CheckpointPlayer = checkpoint_player(TEACHER.ref)


@dataclass(frozen=True)
class Arm:
    name: str
    label: str
    populations: tuple[Population, ...]


ARMS: tuple[Arm, ...] = (
    Arm("fdn-only", "FDN only (w160l8, kickstarted)", ("fdn",)),
    Arm("fdn-tla", "FDN + TLA (w160l8, kickstarted)", ("fdn", "tla")),
)
ARMS_BY_NAME: dict[str, Arm] = {arm.name: arm for arm in ARMS}


# -- Frozen pool corpora ------------------------------------------------------


def corpus_input(population: Population) -> Input:
    manifest_path = FDN_POOLS if population == "fdn" else TLA_POOLS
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
    manifest_path = FDN_POOLS if population == "fdn" else TLA_POOLS
    return ROOT / manifest_path


@cache
def playable(population: Population, split: PoolSplit) -> tuple[Pool, ...]:
    return tuple(
        p
        for p in PoolCorpus.read(corpus_path(population)).pools
        if p.split == split
        and not managym.unsupported_cards([*p.cards, *p.human_build])
    )


def training_deck_source(populations: Sequence[Population]) -> UniformDecks:
    decks: list[managym.Deck] = []
    entry_ids: list[str] = []
    for population in populations:
        for pool in playable(population, "train"):
            decks.append(trophies.deck(pool))
            entry_ids.append(f"{population}:{pool.id}")
    return UniformDecks(
        decks=tuple(decks),
        entry_ids=tuple(entry_ids),
        sampling="uniform-independent-v1",
        decklists="closed",
    )


# -- Training -----------------------------------------------------------------


class Config(StrictModel):
    arm: Literal["fdn-only", "fdn-tla"]
    updates: int
    schedule_steps: int = SCHEDULE_STEPS
    tau_scale: float = TAU_SCALE
    teacher_policy_weight: float = KICKSTART_POLICY_WEIGHT
    teacher_value_weight: float = Field(
        default=0.0, exclude_if=lambda value: value == 0.0
    )
    fade_updates: int = KICKSTART_FADE_UPDATES
    kickstart_schedule: Literal["linear", "cosine"] = Field(
        default="linear", exclude_if=lambda value: value == "linear"
    )
    threads: int = 2
    workers: Literal[1, 2, 4] = 4
    streams: int = 256
    rows: int = 512
    checkpoint_every: int = CHECKPOINT_EVERY
    device: Literal["cuda", "cpu"] = "cuda"


def settings(config: Config, *, teacher: Path | None = None) -> SelfPlay:
    from manabot.training.loops.self_play import SelfPlay

    arm = ARMS_BY_NAME[config.arm]
    local = config.device == "cpu"
    return SelfPlay(
        deck_source=training_deck_source(arm.populations),
        observation=OBSERVATION,
        model=model("w160l8").model_copy(
            update={"focus_film": True, "stream_norm": True}
        ),
        learning=learning("w64").model_copy(
            update={
                "tau_scale": config.tau_scale,
                "iteration_schedule": IterationSchedule(
                    steps=config.schedule_steps,
                    reference_steps=REFERENCE_UPDATES,
                ),
                "kickstart": Kickstart(
                    policy_weight=config.teacher_policy_weight,
                    value_weight=config.teacher_value_weight,
                    schedule=config.kickstart_schedule,
                    fade_updates=config.fade_updates,
                ),
            }
        ),
        behavior="current-self",
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        transitions=1 if local else 64,
        workers=config.workers,
        precision="float32",
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        teacher=teacher,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="raw",
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40_000,
            recover_capacity=True,
        ),
    )


def train(config: Config) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    with track(clocks=CLOCKS, config=config) as run:
        self_play(
            settings(config, teacher=run.input("teacher")), run, updates=config.updates
        )


def training_jobs(
    revision: str | None = None,
    updates: int = UPDATES,
    schedule_steps: int = SCHEDULE_STEPS,
    fade_updates: int = KICKSTART_FADE_UPDATES,
    hours: float = 36.0,
    usd_per_run: float = 10.50,
    attempts: int = 6,
    threads: int = 2,
    workers: Literal[1, 2, 4] = 4,
    streams: int = 256,
    rows: int = 512,
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> list[TrainingJob]:
    """Two paired kickstarted w160l8 runs (`fdn-only` and `fdn-tla`) for one 2-slot L4."""
    env = tuple(
        Variable(name=name, value=str(threads))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    )
    teacher_inputs = checkpoint_inputs_for(TEACHER, "teacher")
    jobs: list[TrainingJob] = []
    for arm in ARMS:
        corpus_inputs = tuple(corpus_input(pop) for pop in arm.populations)
        jobs.append(
            TrainingJob(
                name=arm.name,
                train=train,
                config=Config(
                    arm=arm.name,  # type: ignore[arg-type]
                    updates=updates,
                    schedule_steps=schedule_steps,
                    fade_updates=fade_updates,
                    threads=threads,
                    workers=workers,
                    streams=streams,
                    rows=rows,
                    checkpoint_every=checkpoint_every,
                ),
                smoke=Config(
                    arm=arm.name,  # type: ignore[arg-type]
                    updates=2,
                    schedule_steps=schedule_steps,
                    fade_updates=1,
                    device="cpu",
                    threads=1,
                    workers=1,
                    streams=2,
                    rows=64,
                    checkpoint_every=1,
                ),
                environment=env,
                seeds=(SEED,),
                repo=str(ROOT),
                revision=revision,
                setup=machine_setup(" --extra artifacts"),
                inputs=(*corpus_inputs, *teacher_inputs),
                extras=("artifacts",),
                max_hours=hours,
                max_usd=Decimal(str(usd_per_run)),
                max_attempts=attempts,
            )
        )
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
    base_seed = 54000 if population == "fdn" else 40900
    return Deal(
        population=population,
        first=index * 2,
        second=index * 2 + 1,
        seed=base_seed + index,
        precision=precision,
    )


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    deal = Deal.model_validate(match.config)
    pools = playable(deal.population, "held_out")
    source = corpus_input(deal.population)
    return trophies.filtered_pool_pairing(
        trophies.Deal(
            first=deal.first,
            second=deal.second,
            seed=deal.seed,
            precision=deal.precision,
        ),
        pools,
        source.sha256,
        arena=f"fdn-vs-fdn-tla-{deal.population}",
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)


def _environment(population: Population) -> Environment:
    source = corpus_input(population)
    config = {
        "population": population,
        "pools": source.sha256,
        "heuristic_version": HEURISTIC_VERSION,
        "cards": True,
    }
    return Environment(
        name=f"fdn-vs-fdn-tla-{population}",
        files=canonical_sha256({"arena": f"fdn-vs-fdn-tla-{population}-v1", **config}),
        config=config,
    )


def _seating_prefix(kind: str, population: Population) -> str:
    return f"{population.upper()} {kind}"


def _seatings(
    population: Population,
    deal_indices: range,
    label_prefix: str,
    opponent: CheckpointPlayer | Fraction | Aligned | None = None,
    *,
    first_seat: CheckpointSlot | CheckpointPlayer = CheckpointSlot(),
    tags: tuple[str, ...] = (),
) -> tuple[Seating, ...]:
    heuristic = trophies.trophy_heuristic(HEURISTIC_VERSION)
    second_seat = heuristic if opponent is None else opponent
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
    max_hours: float = 2.0,
) -> EvalJob:
    from experiments.fdn_vs_fdn_tla import play_batch as batch_runner

    return EvalJob(
        name=name,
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


def _heuristic_tournament(population: Population, arm: str, extra: bool = False) -> str:
    suffix = "extra-128" if extra else "32"
    return f"mtg540-{population}-heur-{suffix}-{arm}"


def _h2h_seatings(population: Population, deals: range) -> tuple[str, ...]:
    prefix = _seating_prefix("fdn-tla vs fdn-only", population)
    return tuple(f"{prefix} deal {i + 1}" for i in deals)


def _teacher_tournament(population: Population, arm: str, extra: bool = False) -> str:
    suffix = "extra-128" if extra else "32"
    return f"mtg540-{population}-vs-teacher-{suffix}-{arm}"


def _half_seatings(population: Population) -> tuple[str, ...]:
    prefix = _seating_prefix("half-training", population)
    return tuple(f"{prefix} deal {i + 1}" for i in BASE_DEALS)


def _teacher_anchor_tournament(population: Population) -> str:
    return f"mtg540-{population}-teacher-vs-heur-160"


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    runs_by_arm: dict[str, list[TrainingRunSummary]] = {
        arm.name: [run for run in state.runs if run.launch == arm.name] for arm in ARMS
    }
    fdn_only_updates = {
        int(c.at["updates"])
        for run in runs_by_arm["fdn-only"]
        for c in run.checkpoints
        if "updates" in c.at
    }
    has_real_checkpoints = any(
        c.at.get("updates", 0) >= 100 for run in state.runs for c in run.checkpoints
    )

    base_jobs: list[EvalJob] = []
    extra_jobs: list[EvalJob] = []

    for population in POPULATIONS:
        # 1. Both arms vs native-v4 heuristic (all checkpoints on 32 deals; u800 +128 extra).
        for arm in ARMS:
            ckpts = [c for run in runs_by_arm[arm.name] for c in run.checkpoints]
            if not ckpts:
                continue
            base_jobs.append(
                _eval_job(
                    _heuristic_tournament(population, arm.name),
                    population,
                    ckpts,
                    _seatings(
                        population,
                        BASE_DEALS,
                        _seating_prefix("held-out", population),
                        tags=(f"{population}-heur-{arm.name}",),
                    ),
                )
            )
            endpoint = [c for c in ckpts if c.at.get("updates") == UPDATES]
            if endpoint:
                extra_jobs.append(
                    _eval_job(
                        _heuristic_tournament(population, arm.name, extra=True),
                        population,
                        endpoint,
                        _seatings(
                            population,
                            EXTRA_DEALS,
                            _seating_prefix("held-out", population),
                            tags=(f"{population}-heur-{arm.name}",),
                        ),
                        max_hours=3.0,
                    )
                )

            # 2. Both arms vs frozen TLA teacher anchor (u200, u400, u600, u800; u800 +128 extra).
            teacher_ckpts = [c for c in ckpts if c.at.get("updates") in TEACHER_UPDATES]
            if teacher_ckpts:
                base_jobs.append(
                    _eval_job(
                        _teacher_tournament(population, arm.name),
                        population,
                        teacher_ckpts,
                        _seatings(
                            population,
                            BASE_DEALS,
                            _seating_prefix("vs teacher", population),
                            TEACHER_PLAYER,
                            tags=(f"{population}-vs-teacher-{arm.name}",),
                        ),
                    )
                )
            if endpoint:
                extra_jobs.append(
                    _eval_job(
                        _teacher_tournament(population, arm.name, extra=True),
                        population,
                        endpoint,
                        _seatings(
                            population,
                            EXTRA_DEALS,
                            _seating_prefix("vs teacher", population),
                            TEACHER_PLAYER,
                            tags=(f"{population}-vs-teacher-{arm.name}",),
                        ),
                        max_hours=3.0,
                    )
                )

            # 3. Half-training self-improvement on FDN held-out (u200..u800 vs u/2).
            if population == "fdn":
                trained_u = {
                    int(c.at["updates"]) for c in ckpts if c.at.get("updates", 0) > 0
                }
                half_ckpts = [
                    c
                    for c in ckpts
                    if c.at.get("updates", 0) > 0
                    and (int(c.at["updates"]) % 2 == 0)
                    and (int(c.at["updates"]) // 2) in trained_u
                ]
                if half_ckpts:
                    base_jobs.append(
                        _eval_job(
                            f"mtg540-fdn-half-training-32-{arm.name}",
                            population,
                            half_ckpts,
                            _seatings(
                                population,
                                BASE_DEALS,
                                _seating_prefix("half-training", population),
                                Fraction(clock="updates", value=0.5, trained=True),
                            ),
                        )
                    )

        # 4. Head-to-head: fdn-tla vs fdn-only at matched updates (u100..u800; u800 +128 extra).
        fdn_tla_ckpts = [c for run in runs_by_arm["fdn-tla"] for c in run.checkpoints]
        matched = [
            c
            for c in fdn_tla_ckpts
            if c.at.get("updates") in H2H_UPDATES
            and int(c.at["updates"]) in fdn_only_updates
        ]
        if matched:
            base_jobs.append(
                _eval_job(
                    f"mtg540-{population}-h2h-32",
                    population,
                    matched,
                    _seatings(
                        population,
                        BASE_DEALS,
                        _seating_prefix("fdn-tla vs fdn-only", population),
                        Aligned(clock="updates", job="fdn-only"),
                    ),
                )
            )
        endpoint_matched = [c for c in matched if c.at.get("updates") == UPDATES]
        if endpoint_matched:
            extra_jobs.append(
                _eval_job(
                    f"mtg540-{population}-h2h-extra-128",
                    population,
                    endpoint_matched,
                    _seatings(
                        population,
                        EXTRA_DEALS,
                        _seating_prefix("fdn-tla vs fdn-only", population),
                        Aligned(clock="updates", job="fdn-only"),
                    ),
                    max_hours=3.0,
                )
            )

        # 5. Zero-shot / anchor reference: frozen TLA teacher vs native-v4 heuristic (160 deals).
        if has_real_checkpoints:
            extra_jobs.append(
                _eval_job(
                    _teacher_anchor_tournament(population),
                    population,
                    (),
                    _seatings(
                        population,
                        range(160),
                        _seating_prefix("teacher vs heuristic", population),
                        first_seat=TEACHER_PLAYER,
                        tags=(f"{population}-teacher-vs-heur",),
                    ),
                    max_hours=3.0,
                )
            )

    return [*base_jobs, *extra_jobs]


# -- Report -------------------------------------------------------------------


def report() -> Report:
    fdn_heur = tuple(Matches(tag=f"fdn-heur-{arm.name}") for arm in ARMS)
    tla_heur = tuple(Matches(tag=f"tla-heur-{arm.name}") for arm in ARMS)
    fdn_teacher = tuple(Matches(tag=f"fdn-vs-teacher-{arm.name}") for arm in ARMS)
    tla_teacher = tuple(Matches(tag=f"tla-vs-teacher-{arm.name}") for arm in ARMS)
    return Report(
        title="Joint self-play kept TLA in the game",
        summary=(
            "Joint FDN+TLA training beat FDN-only training decisively on TLA, "
            "gave up three points head-to-head on FDN, and took about 50% longer."
        ),
        tier="experiment",
        verdict="inconclusive",
        tags=("tla", "fdn", "curriculum", "kickstarting"),
        revisit=(
            "Match per-set exposure with 50/50 sampling and independent training seeds.",
            "Recheck joint throughput after resolving the collection slowdowns.",
        ),
        lead=Curve(
            title="TLA held-out: score against native-v4 heuristic",
            matches=tla_heur,
            caption="At update 800 the joint policy scored 62.3% on TLA versus 26.9–27.0% for FDN only.",
        ),
        body=markdown_file("reports/fdn_vs_fdn_tla.md"),
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=(
            Curve(
                title="FDN held-out: score against native-v4 heuristic",
                matches=fdn_heur,
            ),
            Curve(
                title="TLA held-out: score against native-v4 heuristic",
                matches=tla_heur,
            ),
            head_to_head(
                "FDN held-out: FDN+TLA vs FDN-only (equal updates)",
                (*_h2h_seatings("fdn", BASE_DEALS), *_h2h_seatings("fdn", EXTRA_DEALS)),
            ),
            head_to_head(
                "TLA held-out: FDN+TLA vs FDN-only (equal updates)",
                (*_h2h_seatings("tla", BASE_DEALS), *_h2h_seatings("tla", EXTRA_DEALS)),
            ),
            Curve(
                title="FDN held-out: score against frozen TLA teacher",
                matches=fdn_teacher,
            ),
            Curve(
                title="TLA held-out: score against frozen TLA teacher",
                matches=tla_teacher,
            ),
            head_to_head(
                "FDN held-out: against itself at half its updates",
                _half_seatings("fdn"),
            ),
            *behaviour_curves(matches=fdn_heur),
        ),
        labels={arm.name: arm.label for arm in ARMS},
        perf=PERF,
        ml=ML,
    )
