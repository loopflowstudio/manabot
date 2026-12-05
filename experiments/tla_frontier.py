"""Task c5fba4: frontier self-play on the 17Lands TLA trophy corpus at two model sizes.

One seed per size trains under the same damped self-play rule, population,
input capacities, four producers and wall budget. The large size is w64 with only its
width, depth, heads and damping horizon replaced. The
design and results are `experiments/reports/tla-frontier-c5fba4-results.md`.

This file is the experiment `tla_frontier` for Etude: `train(config)` runs one
size on the current self-play loop with policy input v11.
`training_jobs()` declares one wall-bounded job per size,
`eval_jobs(state)` plays the comparisons below and `report()` draws them.

    uv run etude launch experiments/tla_frontier.py --revision COMMIT --rent l4
    uv run etude report experiments/tla_frontier.py --source r2://manabot/jobs --open

`etude launch` reads both declarations: typed again once checkpoints are
stored, it launches the comparisons that have not been played (on `--rent
cpu32`, which the evaluation limits below are sized for).

The executed runs (revision ab2b757d9) trained with input v9 under the retired
executor. Their checkpoints retain their recorded input. `eval_jobs` admits
one run per size, and the executed
runs hold this experiment's two, so a new frontier starts from a copy of this
file under its own name. Primary progress is
each learner against its latest trained checkpoint at or before half its elapsed
training hours, on the frozen random 17Lands deck pairs. `eval_jobs` also plays, at
every shared update milestone, each size against the matched first-64 heuristic and
the larger size against the smaller at equal updates; at the endpoints it adds
each size against its own initialization and the two endpoints against each
other, which is equal wall budget only when both runs finished. At every
w160l8 milestone and its endpoint it also pairs w160l8 with w64's last
checkpoint at or before the same training hours (`checkpoint_hours` reads
Etude's `CheckpointRecord.wall_ms`). A failed run's endpoint is its last stored
checkpoint, so its reach is still played and read.
Only a worker writes a run's end, so `with_launcher_ends` joins the launcher's
record of a lost pod to what the store kept before anything reads the schedule.
Training exports more often than `eval_jobs` plays: the export cadence bounds what a
lost rental can cost, and only milestones and endpoints are evaluated.

A launched run is stored under its launcher id, so `size_run` knows a size by
the job name `training_jobs()` launched it under, or, for the executed runs, by the
regime tag on their checkpoints. `pod_reading` reads each run's step phase,
host and game-error counts, which are reported and void nothing. A lost run stops at its last export, which is its endpoint even
below the first milestone; then its endpoint comparisons are unreached.

A pass's launcher id is a digest of its pending matches, and the launcher refuses
a known id, so `pass_name` gives a relaunched pass a new tournament name. Match
keys exclude that name, so a relaunch plays only what no pass attempted.

The MTG-213 v10 pilot's runner, which this experiment's evaluation callback
mirrors, exists at revisions up to ac601834d.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
import json
import os
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, Literal

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Row, Tables
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.launch import client
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score
from etude.storage import Storage
from etude.train.read import RunData
from etude.train.tracking import track
from pydantic import BaseModel, ConfigDict, Field

from experiments import tla_frontier
from manabot.eval.agents import (
    CheckpointReader,
    policies_for_match,
    registration,
    scalar_players,
)
from manabot.eval.evaluation import EvaluationRequest, evaluate
from manabot.eval.models import EvaluationKey
from manabot.eval.tla_trophy_deals import HEURISTIC, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.identity import StrictModel, canonical_sha256
from manabot.infra.provenance import runtime_fingerprints, source_bundle_sha256
from manabot.infra.run_settings import RunSettings
from manabot.infra.runtime import regime_tag
from manabot.recipes.tla_trophy_cohort import (
    SMALL as SMALL_PRESET,
    Preset,
)
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneSpace
from manabot.sim.heuristic import (
    HEURISTIC_COMPUTE_CLASS,
    HEURISTIC_VERSION,
    heuristic_source_paths,
)
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import ETUDE_COMPUTE_CLASS, PlayerRegistration
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.panels import ML, PERF
from manabot.training.report import (
    against_earlier_self,
    against_fixed,
    job_labels,
)
from manabot.training.state.game_errors import GameErrorPolicy, GameErrorState

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay

ROOT = Path(__file__).resolve().parents[1]
# Etude names the experiment for this file.
EXPERIMENT = Path(__file__).stem
INPUT_COMPARISON = "mtg-609-scene-v11-small"
MEDIUM_INPUT_COMPARISON = "mtg-609-scene-v11-medium"
MEDIUM_INPUT_RERUN = "mtg-609-scene-v11-medium-rerun"
MEDIUM_PRESET = Preset("medium", 400, 50, (40901, 40902), 22, Decimal("3.00"), 4)
INPUT_COMPARISONS = {
    INPUT_COMPARISON: SMALL_PRESET,
    MEDIUM_INPUT_COMPARISON: MEDIUM_PRESET,
    MEDIUM_INPUT_RERUN: replace(MEDIUM_PRESET, seeds=(40903, 40904)),
}
V11_U50_URI = (
    f"r2://manabot/jobs/{MEDIUM_INPUT_COMPARISON}/"
    "v11-medium@40902/out/policies/00000050-raw.safetensors"
)
V11_U50_ANCHOR = CheckpointPlayer(
    name="v11-u50@40902",
    checkpoint=CheckpointRef(
        address=V11_U50_URI,
        artifact=ArtifactRef(
            uri=V11_U50_URI,
            sha256="4e3ab109c8795a39739ae3b771da7d3ff748cbd60e345a663ddf12ad965fce9b",
            size_bytes=14_406_906,
        ),
    ),
)
# The executed w64 run's saved record. Only its `deck_source`, the 134-deck
# corpus, is read (`corpus`); every other setting is stated in this file.
CORPUS = ROOT / "experiments/regimes/tla-frontier-c5fba4-w64.json"
GAMES_PER_PAIR = 4
# Etude divides the rental's CPUs between game processes. At cpu32's
# USD0.96/hour, these hours and Etude's 15-minute setup allowance fit the pass ceiling.
EVALUATION_HOURS = 1.75
EVALUATION_PASS_USD = Decimal("2")
EVALUATION_ATTEMPTS = 3
# Set to the next attempt's number to relaunch a pass; see `pass_name`.
PASS_ATTEMPT = "C5FBA4_PASS_ATTEMPT"
# Native stepping and encoding, which hold no network work, so pods training
# different sizes compare directly. Update 1 carries warm-up.
STEP_PHASE = "time/collection/environment_step_and_encoding"
HOST_UPDATES = range(2, 7)


type SizeLabel = Literal["w64", "w160l8"]
SMALL: SizeLabel = "w64"
LARGE: SizeLabel = "w160l8"
SIZES: tuple[SizeLabel, SizeLabel] = (SMALL, LARGE)


# -- Frozen contract ----------------------------------------------------------


class Pair(StrictModel):
    """Two corpus decks and the deal their four legs share."""

    first: int = Field(ge=0)
    second: int = Field(ge=0)
    deal: int = Field(ge=0)


class LargeSize(StrictModel):
    """The large arm's compute network and damping horizon; all else is w64's."""

    hidden_dim: int
    attention_layers: int
    num_attention_heads: int
    # `IterationSchedule.steps`: the updates calibration expects it to reach.
    expected_updates: int


class Protocol(StrictModel):
    corpus_sha256: str
    large: LargeSize
    training_seed: int
    deck_seed: int
    pairs: tuple[Pair, ...]
    milestones: tuple[int, ...]
    # Updates between exports; milestones set what is played, this what a lost
    # rental can lose.
    export_every: int
    game_seconds: float
    max_commands: int
    bootstrap_seed: int
    # Whole-Task paid ceiling; training allocations are per size, evaluation
    # is one cumulative allocation across every pass.
    max_paid_usd: Decimal
    training_usd: Decimal
    training_hours: float
    evaluation_usd: Decimal


PROTOCOL = Protocol(
    corpus_sha256="2173600970d0ab9efb44c620b082e8b15a2615d4e4d801ec0c015710dc333951",
    large=LargeSize(
        hidden_dim=160,
        attention_layers=8,
        num_attention_heads=8,
        expected_updates=999,
    ),
    training_seed=21501,
    deck_seed=21590001,
    # Random 17Lands deck pairs, each with the deal its four legs share.
    pairs=(
        Pair(first=107, second=89, deal=21591000),
        Pair(first=5, second=90, deal=21591001),
        Pair(first=133, second=122, deal=21591002),
        Pair(first=2, second=112, deal=21591003),
        Pair(first=33, second=41, deal=21591004),
        Pair(first=76, second=108, deal=21591005),
        Pair(first=18, second=10, deal=21591006),
        Pair(first=112, second=20, deal=21591007),
        Pair(first=95, second=68, deal=21591008),
        Pair(first=97, second=40, deal=21591009),
        Pair(first=74, second=57, deal=21591010),
        Pair(first=123, second=21, deal=21591011),
        Pair(first=28, second=28, deal=21591012),
        Pair(first=17, second=2, deal=21591013),
        Pair(first=127, second=10, deal=21591014),
        Pair(first=132, second=53, deal=21591015),
    ),
    milestones=(
        25,
        50,
        75,
        100,
        150,
        200,
        300,
        400,
        600,
        800,
        1200,
        1600,
        2400,
        3200,
        4800,
        6400,
    ),
    export_every=25,
    game_seconds=600.0,
    max_commands=10000,
    bootstrap_seed=21592001,
    max_paid_usd=Decimal("110"),
    training_usd=Decimal("38"),
    training_hours=56.0,
    evaluation_usd=Decimal("14"),
)


def _regime_id(label: SizeLabel) -> str:
    return f"tla-frontier-c5fba4-{label}"


# The executed runs' input capacities, shared by both sizes.
OBSERVATION = ObservationConfig(
    max_facts=512,
    max_cards_per_player=128,
    max_permanents_per_player=96,
    max_actions=64,
    action_overflow="first-legal",
    max_focus_objects=2,
    max_events=32,
)


def corpus() -> UniformDecks:
    """The population both sizes train on and the evaluation pairs index."""
    return UniformDecks.model_validate(json.loads(CORPUS.read_bytes())["deck_source"])


def model(size: SizeLabel) -> ModelConfig:
    network = (
        {"hidden_dim": 64, "attention_layers": 2, "num_attention_heads": 4}
        if size == SMALL
        else PROTOCOL.large.model_dump(exclude={"expected_updates"})
    )
    return ModelConfig(
        world="world",
        value_kind="scalar",
        value_aggregation="masked_mean",
        attention_on=True,
        belief_count_buckets=0,
        belief_card_vocab_size=0,
        belief_owner_role_vocab_size=2,
        belief_hidden_zone_vocab_size=7,
        **network,
    )


def learning(size: SizeLabel) -> DampedPolicyLearning:
    """One rule for both sizes; the damping horizon is each size's expected reach."""
    return DampedPolicyLearning(
        gradient="damped_policy",
        policy_lambda=0.5,
        value_lambda=0.8,
        filter_kind="quantile",
        filter_scope="actor_critic",
        advantage_quantile=0.75,
        min_advantage=0.01,
        reference="action_type_uniform",
        clip=0.2,
        collection_kl=0.1,
        learning_rate_scale=0.5,
        learning_rate_power=1.1,
        learning_rate_min=5e-06,
        learning_rate_max=0.0001,
        tau_scale=0.05,
        tau_power=0.3,
        max_grad_norm=0.267,
        ema=0.999,
        iteration_schedule=IterationSchedule(
            steps=2474 if size == SMALL else PROTOCOL.large.expected_updates,
            reference_steps=10000,
        ),
    )


# -- Training -----------------------------------------------------------------


class FrontierConfig(BaseModel):
    """One size's run; `updates` is a ceiling the wall budget is expected to end first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    size: SizeLabel
    updates: int = Field(default=10_000, ge=1)
    device: Literal["cpu", "mps", "cuda"] = "cuda"
    workers: Literal[1, 2, 4] = 4
    streams: int = Field(default=256, ge=2)
    policy_input: Literal["v11", "scene"] = "v11"
    card_frames: bool = Field(default=False, exclude_if=lambda value: not value)
    checkpoint_every: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )
    checkpoint_weights: Literal["ema", "raw"] = Field(
        default="ema", exclude_if=lambda value: value == "ema"
    )
    unreadable_threshold: float = Field(
        default=0, ge=0, lt=1, exclude_if=lambda value: value == 0
    )


def settings(config: FrontierConfig, *, compare_inputs: bool = False) -> SelfPlay:
    """The size's executed settings on the current self-play loop.

    Population, input capacities, model, learning rule with its damping
    horizon, game-error recovery, precision and forward layout are the
    executed runs'; the world is the installed one. Exports fall on the
    protocol's cadence, which every milestone is a multiple of.
    """
    if config.card_frames and config.policy_input != "scene":
        raise ValueError('card_frames=True requires policy_input="scene"')

    protocol = PROTOCOL
    if any(update % protocol.export_every for update in protocol.milestones):
        raise ValueError("milestones must fall on the export cadence")
    from manabot.training.loops.self_play import SelfPlay

    network = model(config.size)
    scene = (
        SceneConfig(
            network.hidden_dim,
            network.num_attention_heads,
            network.attention_layers,
            encoder="gru",
            card_frames=config.card_frames,
        )
        if config.policy_input == "scene"
        else None
    )
    capped = scene is not None or compare_inputs
    return SelfPlay(
        deck_source=corpus(),
        observation=OBSERVATION,
        model=network,
        scene=scene,
        learning=learning(config.size),
        behavior="current-self",
        streams=config.streams,
        transitions=64,
        learning_seats="both",
        batch_closure="complete-games",
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            max_game_actions=40000,
            recover_capacity=True,
            unreadable_threshold=config.unreadable_threshold,
        ),
        run_settings=RunSettings(combat_probe_every=0) if capped else RunSettings(),
        device=config.device,
        precision="bf16" if capped and config.device == "cuda" else "float32",
        workers=config.workers,
        bucketed_shapes=False,
        live_tokens=compare_inputs and scene is None and config.device == "cuda",
        collection_rows=16 if capped else None,
        learner_rows=16 if capped else None,
        checkpoint_every=config.checkpoint_every
        or (SMALL_PRESET.checkpoint_every if capped else protocol.export_every),
        checkpoint_weights=config.checkpoint_weights,
    )


def train(config: FrontierConfig) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings(config), run, updates=config.updates)


def train_input_comparison(config: FrontierConfig) -> None:
    from manabot.training.loops.self_play import CLOCKS, self_play

    with track(clocks=CLOCKS, config=config) as run:
        self_play(settings(config, compare_inputs=True), run, updates=config.updates)


def training_jobs(
    revision: str = "HEAD",
    scene_smoke: bool = False,
    compare_inputs: bool = False,
    state: ExperimentState | None = None,
) -> list[TrainingJob]:
    """Declare the input comparison, the Scene smoke, or the original frontier."""
    name = state.experiment if state is not None else EXPERIMENT
    preset = INPUT_COMPARISONS.get(name)
    compare_inputs = compare_inputs or preset is not None
    if scene_smoke or compare_inputs:
        preset = preset or SMALL_PRESET
        medium = preset.name == "medium"
        families: tuple[Literal["scene", "v11"], ...] = (
            ("scene", "v11") if compare_inputs else ("scene",)
        )
        return [
            TrainingJob(
                name=f"{config.policy_input}-{preset.name}",
                train=train_input_comparison if compare_inputs else train,
                config=config,
                smoke=config.model_copy(
                    update={"device": "cpu", "updates": 1, "workers": 2, "streams": 2}
                ),
                seeds=preset.seeds,
                repo=str(ROOT),
                revision=revision,
                setup=machine_setup(" --extra artifacts"),
                # The 16-stream L4 smoke implies about five active hours for Scene.
                max_hours=6 if medium else 0.5,
                max_usd=Decimal("4.50") if medium else preset.max_usd,
                max_attempts=preset.max_attempts,
            )
            for family in families
            for config in (
                FrontierConfig(
                    size=SMALL,
                    updates=preset.updates,
                    streams=16,
                    policy_input=family,
                    checkpoint_every=preset.checkpoint_every if medium else None,
                    checkpoint_weights="raw" if medium else "ema",
                    unreadable_threshold=0.01
                    if name == MEDIUM_INPUT_RERUN and family == "scene"
                    else 0,
                ),
            )
        ]
    protocol = PROTOCOL
    return [
        TrainingJob(
            name=_regime_id(label),
            train=train,
            config=FrontierConfig(size=label),
            smoke=FrontierConfig(
                size=label, updates=1, device="cpu", workers=1, streams=2
            ),
            seeds=(protocol.training_seed,),
            repo=str(ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            max_hours=protocol.training_hours,
            max_usd=protocol.training_usd,
            max_attempts=1,
        )
        for label in SIZES
    ]


def environment(
    protocol: Protocol,
    name: str = "tla-frontier-c5fba4-v1",
    purpose: str = "fixed-corpus-frontier-no-heldout-deck-claim",
) -> Environment:
    """The frontier's environment, or a named one of the checks beside it."""
    return Environment(
        name=name,
        # The protocol names the corpus by digest.
        files=canonical_sha256(protocol.model_dump(mode="json")),
        config={"purpose": purpose},
    )


# -- Host speed ---------------------------------------------------------------


class HostSpeed(StrictModel):
    """How fast a run's pod stepped; None means the run has no such reading.

    A median over `HOST_UPDATES` as far as the run reached them, per row
    because rows per update follow game length. `step_spread` is the window's
    slowest update over its fastest, so one pod's own variation is not read as
    a host difference. `cpu_model` is on a run's receipt only once its attempt
    finishes, on revisions that record it.
    """

    step_us_per_row: float | None
    step_spread: float | None
    cpu_model: str | None


class GameErrorCounts(StrictModel):
    """A run's settled game attempts by outcome, from `TrainingRun.game_errors`."""

    attempted: int
    completed: int
    engine_error: int
    resource_limit: int
    unreadable: int = 0
    unreadable_counts: dict[str, int] = Field(default_factory=dict)
    discarded_samples: int
    stop_reason: str | None


def _game_error_counts(found: object) -> GameErrorCounts | None:
    """Per-label totals over every deck/seat cell; None without a stored state."""
    if found is None:
        return None
    state = GameErrorState.model_validate(found)
    totals = Counter[str]()
    for cell in state.by_cell.values():
        totals.update(cell)
    return GameErrorCounts(
        attempted=state.attempted,
        completed=state.completed,
        engine_error=totals["engine_error"],
        resource_limit=totals["resource_limit"],
        unreadable=totals["unreadable"],
        unreadable_counts=state.unreadable_counts,
        discarded_samples=state.discarded_samples,
        stop_reason=state.stop_reason,
    )


def _host_speed(data: RunData, cpu_model: str | None) -> HostSpeed:
    steps = data.points(STEP_PHASE, "updates")
    rows = data.points("rows", "updates")
    counts = dict(zip(rows.x.tolist(), rows.y.tolist(), strict=True))
    window = [
        seconds * 1e6 / counts[update]
        for update, seconds in zip(steps.x.tolist(), steps.y.tolist(), strict=True)
        if update in HOST_UPDATES and counts.get(update)
    ]
    return HostSpeed(
        step_us_per_row=median(window) if window else None,
        step_spread=max(window) / min(window) if window else None,
        cpu_model=cpu_model,
    )


class PodReading(StrictModel):
    """What a run's pod did beside its scores: reported, voiding nothing."""

    host: HostSpeed
    game_errors: GameErrorCounts | None


def pod_reading(data: RunData, storage: Storage) -> PodReading:
    """The run's rows and its `TrainingRun` export, written once its attempt finishes."""
    exports = [
        key for key in storage.keys(data.name) if key.endswith("training/run.json")
    ]
    receipt: dict[str, Any] = json.loads(storage.get(max(exports))) if exports else {}
    return PodReading(
        host=_host_speed(data, (receipt.get("host") or {}).get("cpu_model")),
        game_errors=_game_error_counts(receipt.get("game_errors")),
    )


# -- Evaluation schedule ------------------------------------------------------


# Hours since each run's first checkpoint (update 0), by stored run name, then
# by the checkpoint's update. Etude stores each checkpoint's `wall_ms`; this is
# that clock rebased per run, so pre-training setup counts for no size.
type CheckpointHours = Mapping[str, Mapping[int, float]]


@dataclass(frozen=True)
class ScheduledComparison:
    """One expected comparison; a missing checkpoint leaves an unplayable slot.

    `update` is the first player's, None for an endpoint its run has not
    reached. Head-to-head rows put the large size first, so their score is the
    large size's. `unreached` marks a milestone past an ended run's endpoint,
    or an endpoint comparison of a run that ended below the first milestone,
    which no later evidence can fill and no missing evidence explains. An
    equal-hours slot's `hours` are the large size's and its w64 partner's.
    """

    tag: str
    update: int | None
    matchup: tuple[Seating, ...] | None
    unreached: bool = False
    hours: tuple[float, float] | None = None


def paired_matchup(
    name: str,
    players: tuple[CheckpointPlayer, CheckpointPlayer | Code],
    tag: str,
    protocol: Protocol,
    *,
    seeds: Literal["every", "one"] = "every",
) -> tuple[Seating, ...]:
    """One indexed Etude match per frozen deck/deal group, four native legs."""
    return tuple(
        Seating(
            name=f"{name} group {i}",
            players=players,
            config=pair,
            games=1,
            tags=(tag, name.replace(" ", "-")),
            seeds=seeds,
        )
        for i, pair in enumerate(protocol.pairs)
    )


# Frozen launcher outcome, recorded in tla-frontier-c5fba4-results.md's cost
# table: "machine lost; 931 updates stored, last checkpoint u925". Reports
# must retain that endpoint without the original machine's launcher database.
LOST_RUNS: frozenset[str] = frozenset({"5b7d8fa7b38c"})


def _equal_update_seating(update: int) -> str:
    return f"{LARGE} u{update} vs {SMALL} u{update}"


def _equal_hours_seating(point: str, partner: int) -> str:
    return f"{LARGE} {point} vs {SMALL} u{partner} at equal hours"


# The Large-vs-Small pairs the stored tla-frontier-c5fba4-paired-v1 and -cuda-v1
# tournaments hold, named as the schedule named them. report() has no state from
# which to recover the equal-hours partners, and later planned milestones were
# never played, so the recorded pairs are listed.
EQUAL_UPDATE_SEATINGS: tuple[str, ...] = tuple(
    _equal_update_seating(update)
    for update in (25, 50, 75, 100, 150, 200, 300, 400, 600, 800)
)
EQUAL_HOURS_SEATINGS: tuple[str, ...] = tuple(
    _equal_hours_seating(point, partner)
    for point, partner in (
        ("u25", 50),
        ("u50", 100),
        ("u75", 175),
        ("u100", 225),
        ("u150", 350),
        ("u200", 475),
        ("u300", 700),
        ("u400", 875),
        ("u600", 1200),
        ("u800", 1525),
        ("final u925", 1700),
    )
)


def with_launcher_ends(state: ExperimentState) -> ExperimentState:
    """`state` with each run the launcher closed unsuccessfully ended as failed.

    Only a worker writes a run's end, so a pod lost outright or deleted by its
    guardian reads `running` in the store for good, and its size could never
    reach an endpoint. The launcher owns whether an attempt is over and the store
    what it kept, so such a run ends at its last export. A `succeeded` run with
    no end state is delivery lag and stays running. A running run the launcher
    does not know raises, except for the frozen lost-run record above, so a read
    away from the launcher fails loudly rather than taking a dead pod for a live one.
    A run the pass is about to queue is not the launcher's yet and stays queued.
    """

    def lost(run: TrainingRunSummary) -> bool:
        if run.state != "running":
            return False
        if run.name in LOST_RUNS:
            return True
        found = client.status(run.name)
        return found.done and found.outcome != "succeeded"

    return replace(
        state,
        runs=tuple(
            replace(run, state="failed") if lost(run) else run for run in state.runs
        ),
    )


def _of_regime(run: TrainingRunSummary, regime: str) -> bool:
    """Whether `run` trained `regime`: launched under its name, or tagged with it.

    `training_jobs()` names each job for its regime. The executed runs predate that and
    carry the regime as a checkpoint tag instead.
    """
    return run.launch == regime or bool(run.checkpoints.tagged(regime_tag(regime)))


def size_label(run: TrainingRunSummary) -> SizeLabel | None:
    """The size a run trained; None for a run of neither regime."""
    for label in SIZES:
        if _of_regime(run, _regime_id(label)):
            return label
    return None


def checkpoint_update(checkpoint: CheckpointRecord | CheckpointRef) -> int:
    return int(checkpoint.at["updates"])


def last_update(run: TrainingRunSummary) -> int | None:
    """The run's last stored update; None if it stored no checkpoint."""
    last = run.checkpoints.last
    return checkpoint_update(last) if last else None


def one_run(
    state: ExperimentState, regime: str, *, seed: int | None = None
) -> TrainingRunSummary | None:
    """The regime's one run; a second is a new protocol version, so it raises."""
    found = [
        run
        for run in state.runs
        if _of_regime(run, regime) and (seed is None or run.seed == seed)
    ]
    if len(found) > 1:
        raise ValueError(f"{regime} admits one run, found {len(found)}")
    return found[0] if found else None


def size_run(state: ExperimentState, label: SizeLabel) -> TrainingRunSummary | None:
    """The size's one run; a run lost at any update is still its size's run."""
    return one_run(state, _regime_id(label))


def endpoint(run: TrainingRunSummary | None) -> int | None:
    """An ended run's last stored update, failed or not; None while it may save more."""
    return last_update(run) if run and run.ended else None


def checkpoint_hours(state: ExperimentState) -> CheckpointHours | None:
    """Stored wall time since each learner's update zero, excluding setup.

    A missing historical timestamp leaves that checkpoint unavailable to timed
    comparisons. Missing update zero leaves the whole run unavailable; never
    substitute another run's origin or infer elapsed time from update counts.
    """
    result: dict[str, dict[int, float]] = {}
    for run in state.runs:
        if size_label(run) is None:
            continue
        initial = run.checkpoints.at("updates", 0).last
        if initial is None or initial.wall_ms is None:
            continue
        elapsed: dict[int, float] = {}
        previous = initial.wall_ms
        for saved in sorted(run.checkpoints, key=checkpoint_update):
            if saved.wall_ms is None:
                continue
            if saved.wall_ms < previous:
                raise ValueError(f"checkpoint wall time went backwards in {run.name}")
            elapsed[checkpoint_update(saved)] = (
                saved.wall_ms - initial.wall_ms
            ) / 3_600_000
            previous = saved.wall_ms
        result[run.name] = elapsed
    return result


def _partner(
    hours: float, small: Mapping[int, float], small_ended: bool
) -> tuple[int, float] | Literal["unreached"] | None:
    """W64's last checkpoint at or before `hours`; None while it may still change.

    The pair is fixed once w64 has stored a later checkpoint or has ended. A w64
    that ended before `hours` never reaches the slot.
    """
    if not small_ended and all(saved <= hours for saved in small.values()):
        return None
    before = [(saved, update) for update, saved in small.items() if saved <= hours]
    if not before or (small_ended and max(small.values()) < hours):
        return "unreached"
    saved, update = max(before)
    return update, saved


def comparison_schedule(
    state: ExperimentState,
    protocol: Protocol,
    hours: CheckpointHours | None = None,
) -> list[ScheduledComparison]:
    """Every expected comparison, playable or not, in one order for play and analysis.

    Milestones past a wall-bounded endpoint remain expected but unplayable, so
    analysis can report how far each size reached. A run that ended below the
    first milestone reached none, and its endpoint comparisons are unreached
    too: an update-0 endpoint against initialization would play a policy
    against itself and read as learning rejected. A milestone that is also an
    endpoint is scheduled once, as a milestone. Equal-hours slots need `hours`
    for both sizes' checkpoints; without them they stay unplayable.
    """
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    trained = {label: size_run(state, label) for label in SIZES}
    endpoints = {label: endpoint(run) for label, run in trained.items()}
    saved: dict[SizeLabel, dict[int, CheckpointRecord]] = {
        label: {checkpoint_update(c): c for c in run.checkpoints} if run else {}
        for label, run in trained.items()
    }

    def model(label: SizeLabel, update: int | None) -> CheckpointPlayer | None:
        found = saved[label].get(update) if update is not None else None
        return checkpoint_player(found.ref) if found else None

    schedule: list[ScheduledComparison] = []

    def expect(
        tag: str,
        label: SizeLabel,
        update: int | None,
        opponent: CheckpointPlayer | Code | None,
        name: str,
        *,
        unreached: bool = False,
    ) -> None:
        candidate = model(label, update)
        schedule.append(
            ScheduledComparison(
                tag=tag,
                update=update,
                matchup=paired_matchup(name, (candidate, opponent), tag, protocol)
                if candidate is not None and opponent is not None and not unreached
                else None,
                unreached=unreached,
            )
        )

    def past_endpoint(label: SizeLabel, update: int) -> bool:
        end = endpoints[label]
        return end is not None and update > end

    def short(label: SizeLabel) -> bool:
        return past_endpoint(label, min(protocol.milestones))

    updates = (0, *protocol.milestones)
    for update in updates:
        for label in SIZES:
            expect(
                f"heuristic-{label}-{HEURISTIC_VERSION}",
                label,
                update,
                heuristic,
                f"{label} u{update} vs heuristic {HEURISTIC_VERSION}",
                unreached=past_endpoint(label, update),
            )
        if update:
            expect(
                "head-to-head",
                LARGE,
                update,
                model(SMALL, update),
                _equal_update_seating(update),
                unreached=any(past_endpoint(label, update) for label in SIZES),
            )
    for label in SIZES:
        end = endpoints[label]
        if end not in updates:
            expect(
                f"heuristic-{label}-{HEURISTIC_VERSION}",
                label,
                end,
                heuristic,
                f"{label} final u{end} vs heuristic {HEURISTIC_VERSION}",
                unreached=short(label),
            )
        expect(
            f"initial-{label}",
            label,
            end,
            model(label, 0),
            f"{label} final u{end} vs {label} u0",
            unreached=short(label),
        )

    def run_hours(label: SizeLabel) -> Mapping[int, float]:
        run = trained[label]
        return hours.get(run.name, {}) if hours is not None and run else {}

    def equal_hours(update: int | None) -> ScheduledComparison:
        """W160l8 at `update` against w64's last checkpoint at or before its hours."""
        unplayable = ScheduledComparison(
            "equal-hours",
            update,
            None,
            unreached=short(LARGE)
            or (update is not None and past_endpoint(LARGE, update)),
        )
        if unplayable.unreached:
            return unplayable
        small_run, small_hours = trained[SMALL], run_hours(SMALL)
        at = run_hours(LARGE).get(update) if update is not None else None
        if at is None or small_run is None or not small_hours:
            return unplayable
        found = _partner(at, small_hours, small_run.ended)
        if found == "unreached":
            return replace(unplayable, unreached=True)
        candidate = model(LARGE, update)
        partner = model(SMALL, found[0]) if found is not None else None
        if found is None or candidate is None or partner is None:
            return unplayable
        point = f"u{update}" if update in protocol.milestones else f"final u{update}"
        return ScheduledComparison(
            tag="equal-hours",
            update=update,
            matchup=paired_matchup(
                _equal_hours_seating(point, found[0]),
                (candidate, partner),
                "equal-hours",
                protocol,
            ),
            hours=(at, found[1]),
        )

    def half_training(label: SizeLabel, update: int | None) -> ScheduledComparison:
        """Progress against this learner's latest trained checkpoint by half time."""
        tag = f"half-training-{label}"
        slot = ScheduledComparison(
            tag,
            update,
            None,
            unreached=short(label)
            or (update is not None and past_endpoint(label, update)),
        )
        if slot.unreached or update is None:
            return slot
        clock = run_hours(label)
        at = clock.get(update)
        if at is None:
            return slot
        eligible = [(t, u) for u, t in clock.items() if 0 < u < update and t <= at / 2]
        if not eligible:
            # The first export may have no trained half-time predecessor. It is
            # unavailable, never replaced with initialization or a later policy.
            missing = any(0 < u < update and u not in clock for u in saved[label])
            return replace(slot, unreached=not missing)
        partner_hours, partner_update = max(eligible)
        if any(partner_update < u < update and u not in clock for u in saved[label]):
            return slot
        candidate, partner = model(label, update), model(label, partner_update)
        if candidate is None or partner is None:
            return slot
        return ScheduledComparison(
            tag,
            update,
            paired_matchup(
                f"{label} u{update} vs {label} u{partner_update} at half training",
                (candidate, partner),
                tag,
                protocol,
            ),
            hours=(at, partner_hours),
        )

    # Primary progress comparisons come first so limited evaluation spend serves
    # the newest learner against its own earlier policy before secondary baselines.
    progress = [
        half_training(label, update)
        for update in protocol.milestones
        for label in SIZES
    ]
    progress.extend(
        half_training(label, endpoints[label])
        for label in SIZES
        if endpoints[label] not in protocol.milestones
    )

    # Equal wall budget when both finished; analysis reads no scale otherwise.
    expect(
        "endpoint-head-to-head",
        LARGE,
        endpoints[LARGE],
        model(SMALL, endpoints[SMALL]),
        f"{LARGE} final vs {SMALL} final",
        unreached=any(short(label) for label in SIZES),
    )
    # Last, so a pair that is also an equal-update or endpoint pair keeps that
    # comparison's name and tag when `eval_jobs` plays it once.
    schedule.extend(equal_hours(update) for update in protocol.milestones)
    if endpoints[LARGE] not in protocol.milestones:
        schedule.append(equal_hours(endpoints[LARGE]))
    return progress + schedule


def input_matchups(
    state: ExperimentState, preset: Preset, protocol: Protocol
) -> Iterable[Seating]:
    medium = preset.name == "medium"
    for seed in preset.seeds:
        scene = one_run(state, f"scene-{preset.name}", seed=seed if medium else None)
        v11 = one_run(state, f"v11-{preset.name}", seed=seed if medium else None)
        if scene is None or v11 is None:
            continue
        for update in protocol.milestones if medium else (preset.updates,):
            candidate = scene.checkpoints.at("updates", update).last
            opponent = v11.checkpoints.at("updates", update).last
            if candidate is None or opponent is None:
                continue
            name = f"Scene vs v11 at update {update}"
            if medium:
                name += f" seed {seed}"
            yield from paired_matchup(
                name,
                (checkpoint_player(candidate.ref), checkpoint_player(opponent.ref)),
                "mixed-input-comparison" if medium else "mixed-input-smoke",
                protocol,
                seeds="one" if medium else "every",
            )


def input_anchor_matchups(
    state: ExperimentState, preset: Preset, protocol: Protocol
) -> Iterable[Seating]:
    """Score each arm as it exports, using the same eight deals as the retained panel."""
    protocol = protocol.model_copy(update={"pairs": protocol.pairs[:8]})
    heuristic = trophy_heuristic("native-v4")
    for family in ("scene", "v11"):
        for seed in preset.seeds:
            run = one_run(state, f"{family}-{preset.name}", seed=seed)
            if run is None:
                continue
            first = run.checkpoints.at("updates", preset.checkpoint_every).last
            for update in range(
                preset.checkpoint_every, preset.updates + 1, preset.checkpoint_every
            ):
                saved = run.checkpoints.at("updates", update).last
                if saved is None:
                    continue
                name = f"{family} u{update} seed {seed}"
                candidate = checkpoint_player(saved.ref)
                for label, tag, opponent in (
                    ("native-v4", "vs-native-v4", heuristic),
                    ("v11 u50@40902", "vs-retained-v11-u50", V11_U50_ANCHOR),
                ):
                    yield from paired_matchup(
                        f"{name} vs {label}",
                        (candidate, opponent),
                        tag,
                        protocol,
                        seeds="one",
                    )
                if update == preset.updates and first is not None:
                    yield from paired_matchup(
                        f"{name} vs own u{preset.checkpoint_every}",
                        (candidate, checkpoint_player(first.ref)),
                        "vs-own-u50",
                        protocol,
                        seeds="one",
                    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    """Play the available comparisons; Etude owns already-delivered matches."""
    preset = INPUT_COMPARISONS.get(state.experiment)
    if preset is not None:
        medium = preset.name == "medium"
        protocol = (
            PROTOCOL.model_copy(update={"milestones": (50, 100, 200, preset.updates)})
            if medium
            else PROTOCOL.model_copy(update={"pairs": PROTOCOL.pairs[:2]})
        )
        matchups = tuple(input_matchups(state, preset, protocol))
        if state.experiment == MEDIUM_INPUT_RERUN:
            matchups += tuple(input_anchor_matchups(state, preset, protocol))
        return evaluation_jobs(
            name=state.experiment,
            env=environment(
                protocol,
                name=state.experiment,
                purpose="mixed-input-comparison" if medium else "mixed-input-smoke",
            ),
            matchups=matchups,
        )
    if state.experiment != EXPERIMENT:
        raise ValueError("frontier evaluation requires this experiment's runs")
    protocol = PROTOCOL
    closed = with_launcher_ends(state)
    return evaluation_jobs(
        f"tla-frontier-c5fba4-paired-{HEURISTIC_VERSION}",
        environment(protocol),
        _distinct(
            seating
            for comparison in comparison_schedule(
                closed, protocol, checkpoint_hours(closed)
            )
            if comparison.matchup is not None
            for seating in comparison.matchup
        ),
    )


def _distinct(matchups: Iterable[Seating]) -> tuple[Seating, ...]:
    """Each set of matches once, under its first comparison's name.

    An equal-hours pair can be an equal-update or endpoint pair as well, most
    often at the endpoints when both runs stop at the wall. Analysis reads games
    by match key, so both slots read the one set of games.
    """
    seen: set[frozenset[str]] = set()
    kept: list[Seating] = []
    for matchup in matchups:
        keys = frozenset(match.key for match in matchup.matches())
        if keys not in seen:
            seen.add(keys)
            kept.append(matchup)
    return tuple(kept)


def pass_name(name: str) -> str:
    """A benchmark's name under this attempt; with no attempt set, `name` itself.

    Etude names a pass for its tournament and pending matches, so without a new
    name a pass that delivered nothing could never launch again. The name sits
    outside match keys and environments, so an attempt skips stored matches,
    leaves failed ones failed and changes nothing scored.
    """
    attempt = os.environ.get(PASS_ATTEMPT)
    return f"{name}-agents-v1-attempt-{attempt}" if attempt else f"{name}-agents-v1"


def evaluation_jobs(
    name: str, env: Environment, matchups: Sequence[Seating]
) -> list[EvalJob]:
    """One rented pass of `play` over `matchups`, none without any."""
    if not matchups:
        return []
    return [
        EvalJob(
            # Etude discovers this file with runpy; callbacks need an importable
            # module identity even when eval_jobs itself came from <run_path>.
            play=tla_frontier.play,
            tournament=Benchmark(
                name=pass_name(name), environment=env, seatings=tuple(matchups)
            ),
            max_hours=EVALUATION_HOURS,
            # One pass's ceiling across its attempts; the operator keeps the
            # cumulative evaluation spend under `protocol.evaluation_usd`.
            max_usd=EVALUATION_PASS_USD,
            # Etude retries a machine lost or refused after admission, resuming the
            # same run and skipping stored matches, so no game result can be replaced.
            max_attempts=EVALUATION_ATTEMPTS,
            # Setup installs the locked environment with the evaluation extra (the
            # result writer's duckdb); the job's command runs with the same extra.
            setup=machine_setup(" --extra evaluation"),
            extras=("evaluation",),
        )
    ]


# -- Evaluation callback ------------------------------------------------------


def deck_matchup(source: UniformDecks, protocol: Protocol, pair: Pair) -> DeckMatchup:
    """The frozen pair's two lists, as the population names them."""
    assert source.entry_ids is not None
    return DeckMatchup(
        population_sha256=protocol.corpus_sha256,
        entries=(source.entry_ids[pair.first], source.entry_ids[pair.second]),
        lists=(source.decks[pair.first], source.decks[pair.second]),
    )


def _registration(
    player: CheckpointPlayer | Code,
    name: Literal["candidate", "opponent"],
    matchup: DeckMatchup,
    observation: ObservationConfig,
    *,
    read: CheckpointReader,
) -> tuple[PlayerRegistration, Path | None]:
    setup = matchup.match()
    role: Literal["challenger", "anchor"] = (
        "challenger" if name == "candidate" else "anchor"
    )
    if isinstance(player, Code):
        if player.config != {**HEURISTIC, "version": HEURISTIC_VERSION}:
            raise ValueError("heuristic support differs from frontier protocol")
        # Code players read no policy input; their ABI fields name the fresh space.
        fingerprints = runtime_fingerprints(match_config=setup)
        return PlayerRegistration(
            player_id=name,
            display_name=player.name,
            role=role,
            world="w17",
            content_suite=matchup.content_suite,
            information_boundary="acting-viewer",
            observation_abi_sha256=fingerprints["observation_abi_sha256"],
            action_abi_sha256=fingerprints["action_abi_sha256"],
            matchup_sha256=canonical_sha256(setup.model_dump(mode="json")),
            player_seed_derivation_id="arena-pair-deal-player-v1",
            compute_class_id=HEURISTIC_COMPUTE_CLASS,
            runner_kind="code",
            player_spec=player.config,
            source_sha256=source_bundle_sha256(heuristic_source_paths()),
        ), None
    path = player.checkpoint.path
    checkpoint = read(player.checkpoint)
    space = checkpoint.space
    matches = (
        space.settings == SceneSpace.from_config(observation).settings
        if isinstance(space, SceneSpace)
        else space.config == observation
    )
    if not matches:
        raise ValueError("checkpoint observation differs from frontier protocol")
    return registration(
        player,
        name=name,
        match=setup,
        content_suite=matchup.content_suite,
        role=role,
        read=read,
    ), path


def play(match: Match[Pair]) -> Tables:
    """One sampled pair/deal, four policy/deck/seat legs, with failure denominators."""
    policies = policies_for_match(match)
    agents = scalar_players(match, policies=policies)
    protocol = PROTOCOL
    pair = Pair.model_validate(match.config)
    if pair not in protocol.pairs:
        raise ValueError("evaluation conditions differ from frozen schedule")
    matchup = deck_matchup(corpus(), protocol, pair)
    candidate, candidate_path = _registration(
        match.players[0], "candidate", matchup, OBSERVATION, read=policies.read
    )
    opponent, opponent_path = _registration(
        match.players[1], "opponent", matchup, OBSERVATION, read=policies.read
    )
    paths = {
        name: str(path)
        for name, path in (("candidate", candidate_path), ("opponent", opponent_path))
        if path is not None
    }
    key = EvaluationKey(
        world="w17",
        content_suite=matchup.content_suite,
        viewer_boundary="acting-viewer",
        arena_version="tla-frontier-c5fba4-agents-v1",
        rating_model_version="unrated",
        rating_prior_sha256=canonical_sha256({}),
        anchor_cohort_sha256=canonical_sha256(opponent.model_dump(mode="json")),
        evaluation_compute_envelope_id=ETUDE_COMPUTE_CLASS,
    )
    retained = Path(os.environ["ETUDE_OUTPUT_DIR"]) / "arena" / match.key
    out_dir = retained
    result = evaluate(
        EvaluationRequest(
            key=key,
            candidate=candidate,
            opponent=opponent,
            checkpoint_paths=paths,
            deal_seeds=(pair.deal,),
            authored_matchup=matchup,
            game_seconds=protocol.game_seconds,
            max_commands=protocol.max_commands,
            bootstrap_seed=protocol.bootstrap_seed,
            purpose="tla-frontier-fixed-corpus",
        ),
        out_dir=out_dir,
        agents=dict(
            zip(
                ("candidate", "opponent"),
                agents,
                strict=True,
            )
        ),
    )
    by_leg = {row.leg: row for row in result.rows}
    rows: list[Row] = []
    for leg in range(GAMES_PER_PAIR):
        row = by_leg.get(leg)
        valid = row is not None and row.valid
        score = row.score_a if valid else None
        actions = row.policy_action_counts if row else None
        decks = matchup.decks(leg)
        for seat in (0, 1):
            game_seat = (leg + seat) % 2
            rows.append(
                {
                    "seat": seat,
                    "game": leg,
                    "game_seat": game_seat,
                    "deck": decks[game_seat],
                    "opponent_deck": decks[1 - game_seat],
                    "deal_seed": pair.deal,
                    "corpus_sha256": protocol.corpus_sha256,
                    "score": score if seat == 0 or score is None else 1 - score,
                    "valid": valid,
                    "attempted": row is not None,
                    "terminated": row.terminated if row else False,
                    "truncated": row.truncated if row else False,
                    "failure": row.failure if row else result.error or "missing game",
                    "seconds": row.game_seconds if row else None,
                    # The game's, repeated on each seat like `seconds`. A game
                    # killed at its limit returns no count.
                    "policy_decisions": actions.decisions if actions else None,
                    "policy_dropped_actions": actions.dropped_actions
                    if actions
                    else None,
                }
            )
    return {"games": rows}


def report() -> Report:
    """Progress curves by update; the written report owns claims.

    Etude's report axes are checkpoint clocks, and hours are not one yet, so the
    equal-hours pair is drawn once, at Large's update; a pair that is also an
    equal-update or endpoint pair is played once, under that tag.
    """
    jobs = {_regime_id(label): model(label) for label in SIZES}
    small, large = jobs
    return Report(
        score=Score(table="games", value="score", reference=0.5, unit="games"),
        clock="updates",
        labels=job_labels(
            {small: ("Small", jobs[small]), large: ("Large", jobs[large])}
        ),
        evals=(
            against_earlier_self(
                "Model vs itself at half training time",
                tags=tuple(f"half-training-{label}" for label in SIZES),
            ),
            against_fixed(
                "Model vs recorded heuristic",
                tags=tuple(f"heuristic-{label}" for label in SIZES),
            ),
            against_fixed(
                f"Model vs {HEURISTIC_VERSION} heuristic",
                tags=tuple(f"heuristic-{label}-{HEURISTIC_VERSION}" for label in SIZES),
            ),
            Curve(
                title="Large vs Small at fixed training time",
                matches=tuple(
                    selection
                    for n in EQUAL_HOURS_SEATINGS
                    for selection in (
                        Matches(seating=n),
                        Matches(tag=n.replace(" ", "-")),
                    )
                ),
            ),
            Curve(
                title="Large vs Small at fixed # updates",
                matches=tuple(
                    selection
                    for n in EQUAL_UPDATE_SEATINGS
                    for selection in (
                        Matches(seating=n),
                        Matches(tag=n.replace(" ", "-")),
                    )
                ),
            ),
        ),
        perf=PERF,
        ml=ML,
    )
