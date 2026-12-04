"""Benchmark wider Scene policies on the standing TLA trophy split.

Bench jobs keep the training population, logical minibatch and schedule fixed.
The encoder comparison seats saved raw milestones on held-out trophy deals.
Smokes use the same trainer with two streams and score one crossed deal.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Config as EvalConfig,
    Environment,
    Match,
    Seating,
    assemble,
    checkpoint_player,
)
from etude.eval.result import Emit, Result, Tables
from etude.experiment import observe
from etude.jobs import EvalJob, ExperimentState, TrainingJob, TrainingRunSummary
from etude.launch.records import GPU, Status
from etude.records import RunWriter
from etude.report import Curve, Matches, Report, Score
from etude.spec import Input
from etude.train.read import read_all
import numpy as np

from manabot.eval.results import RateInterval, bootstrap_mean_interval
from manabot.eval.tla_control import (
    comparable_time,
    read_endpoint_deals,
    training_roots,
)
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    play_batch,
    trophy_environment,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import (
    LARGE_40902,
    MEDIUM,
    V2_MEDIUM_40901,
    V2_MEDIUM_40902,
    ControlCheckpoint,
    ControlRun,
)
from manabot.recipes.tla_trophy_pools import corpus_input
from manabot.scene.config import SceneConfig
from manabot.training.learning import recommended_training_precision
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF

BENCH = replace(
    MEDIUM,
    updates=8,
    checkpoint_every=8,
    seeds=(40901,),
    max_hours=0.8,
    max_usd=Decimal("0.375"),
    max_attempts=1,
)


ENCODERS = ("gru", "transformer")
ENDPOINT = replace(MEDIUM, updates=300, max_hours=8.3, max_attempts=1)
PRIMARY_DEALS = range(64)
PROGRESS_DEALS = range(32)
ANCHOR_DEALS = range(160, 192)

# The ep2 clocks and artifact pins already belong to the standing recipe.
EP1 = tuple(
    ControlRun(
        control.experiment,
        f"screen-ep1@{control.seed}",
        control.seed,
        control.commit,
        control.machine,
        control.slots,
        checkpoints,
    )
    for control, checkpoints in zip(
        (V2_MEDIUM_40901, V2_MEDIUM_40902),
        (
            (
                ControlCheckpoint(
                    300,
                    18711.893121608002,
                    "6897cd27dc9c73b5fb5eecb96e64fdf9266281db64b9833b4ad71c003a509748",
                    33978842,
                ),
                ControlCheckpoint(
                    400,
                    25461.616446191,
                    "f7a23886b03b2bdc86dbc573d709b6f3db68a35d28f30cc37df988c5882254fc",
                    33978842,
                ),
            ),
            (
                ControlCheckpoint(
                    300,
                    19798.967794781005,
                    "faa1dd2625d9c175250c4381f3e4b515de87a87b253891bffae792ee8a606147",
                    33978842,
                ),
                ControlCheckpoint(
                    400,
                    26027.098142781037,
                    "ae53acd268c64eacbde1aa0793366b157438fef20b44856bb9c89190be178cb5",
                    33978850,
                ),
            ),
        ),
        strict=True,
    )
)
ARCHIVES = (*EP1, V2_MEDIUM_40901, V2_MEDIUM_40902)


class Config(tla_trophy.Config):
    backend: Literal["torch"] = "torch"
    device: Literal["cpu", "cuda"] = "cuda"
    scene: SceneConfig
    rows: int = 64
    combat_probe_every: Literal[0] = 0


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    scene = config.scene
    validate_training_head_width(scene.width, scene.heads)
    assert base.game_errors is not None
    return SelfPlay.model_validate(
        {
            **dict(base),
            "scene": config.scene,
            "precision": recommended_training_precision(config.device, scene),
            "checkpoint_learner": False,
            "bucketed_shapes": False,
            "live_tokens": False,
            "collection_rows": config.rows,
            "learner_rows": config.rows,
            "game_errors": base.game_errors.model_copy(
                update={"unreadable_threshold": 0.01}
            ),
        }
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def bench_job(
    scene: SceneConfig, rows: int, revision: str | None
) -> TrainingJob[Config]:
    name = f"bench-w{scene.width}l{scene.depth}-{scene.encoder}-r{rows}-fp32-critic"
    job = tla_trophy.training_job(
        name,
        preset=BENCH,
        train=train,
        config=tla_trophy.preset_config(BENCH, Config, scene=scene, rows=rows),
        smoke=tla_trophy.smoke_config(Config, scene=scene),
        revision=revision,
    )
    return with_parity_gate(job)


def with_parity_gate(job: TrainingJob[Config]) -> TrainingJob[Config]:
    scene = job.config.scene
    case = f"w{scene.width}l{scene.depth}-{scene.encoder}"
    setup = (
        (job.setup or "")
        + 'uv run --no-sync python -c "import torch; assert torch.cuda.is_available()"\n'
        + "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
        + "tests/training/test_scene_self_play.py "
        + f"-k 'train_mode_collection_and_learner_agree and cuda and {case}'\n"
    )
    return job.model_copy(update={"setup": setup})


def encoder_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        with_parity_gate(
            tla_trophy.training_job(
                f"scene-w160l8-{encoder}",
                preset=ENDPOINT,
                train=train,
                config=tla_trophy.preset_config(
                    ENDPOINT, Config, scene=SceneConfig(160, 5, 8, encoder), rows=256
                ),
                smoke=tla_trophy.smoke_config(
                    Config, scene=SceneConfig(160, 5, 8, encoder)
                ),
                revision=revision,
            )
        )
        for encoder in ENCODERS
    ]


def training_jobs(
    revision: str | None = None,
    stage: Literal["bench-a", "bench-b", "bench-encoder-rows", "encoders"] = "encoders",
) -> list[TrainingJob[Config]]:
    if stage == "encoders":
        return encoder_jobs(revision)
    if stage != "bench-b":
        rows = 64 if stage == "bench-a" else 256
        return [
            bench_job(SceneConfig(160, 5, depth=8, encoder="gru"), rows, revision),
            bench_job(
                SceneConfig(160, 5, depth=8, encoder="transformer"), rows, revision
            ),
        ]
    return [
        bench_job(SceneConfig(160, 5, depth=4), 64, revision),
        bench_job(SceneConfig(256, 4, depth=8), 64, revision),
        bench_job(SceneConfig(384, 6, depth=4), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8, encoder="transformer"), 64, revision),
        bench_job(SceneConfig(384, 6, depth=8), 256, revision),
    ]


def smoke_evaluations(state: ExperimentState) -> list[EvalJob]:
    """Verify that each local smoke produces a playable Scene checkpoint."""
    jobs = []
    for training in (*training_jobs(stage="bench-a"), *encoder_jobs()):
        assert training.smoke is not None
        roots = training_roots(
            state, training.model_copy(update={"config": training.smoke, "smoke": None})
        )
        for run in state.runs:
            if (
                run.seed is None
                or roots.get(run.seed) != {run.line}
                or run.continues is not None
            ):
                continue
            saved = run.checkpoints.at("updates", 1).last
            if run.state != "finished" or saved is None:
                continue
            name = f"{training.name}-smoke-vs-screen-ep2"
            corpus = corpus_input()
            jobs.append(
                EvalJob(
                    play_batch=play_batch,
                    tournament=Benchmark(
                        name=name,
                        environment=trophy_environment(corpus.sha256),
                        seatings=(
                            Seating(
                                name=name,
                                players=(
                                    checkpoint_player(saved.ref),
                                    V2_MEDIUM_40901.player(400),
                                ),
                                config=held_out_deal(0),
                                games=1,
                                seeds="one",
                                tags=("smoke-vs-screen-ep2",),
                            ),
                        ),
                    ),
                    checkpoints=(saved,),
                    inputs=(corpus,),
                    setup=machine_setup(" --extra artifacts --extra evaluation"),
                    extras=("artifacts", "evaluation"),
                    max_hours=0.5,
                    max_attempts=1,
                )
            )
    return jobs


@dataclass(frozen=True)
class SharedWindow:
    """The overlap of the two started Etude attempts, from launcher evidence."""

    runs: tuple[str, str]
    machine: str
    machine_class: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class EncoderRun:
    encoder: str
    seed: int
    run: TrainingRunSummary
    saved: dict[int, CheckpointRecord]

    @property
    def label(self) -> str:
        return f"{self.encoder}@{self.seed}"


def encoder_runs(state: ExperimentState) -> tuple[list[EncoderRun], list[str]]:
    runs = []
    missing = []
    for job in encoder_jobs():
        roots = training_roots(state, job.model_copy(update={"smoke": None}))
        for seed in job.seeds:
            label = f"{job.name}@{seed}"
            lines = roots.get(seed, set())
            if len(lines) != 1:
                missing.append(
                    f"{label}: expected one training line, found {sorted(lines)}"
                )
                continue
            (line,) = lines
            writers = [run for run in state.runs if run.line == line]
            if len(writers) != 1:
                missing.append(f"{label}: expected one uninterrupted writer on {line}")
                continue
            (run,) = writers
            saved: dict[int, CheckpointRecord] = {}
            for update in range(0, ENDPOINT.updates + 1, ENDPOINT.checkpoint_every):
                raw_name = f"{update:08d}-raw.safetensors"
                saves = [
                    record
                    for record in run.checkpoints.at("updates", update)
                    if record.name.rsplit("/", 1)[-1] == raw_name
                    and record.artifact.sha256
                    and record.artifact.size_bytes
                    and (update == 0 or record.at.get("training_seconds", 0) > 0)
                ]
                if len(saves) == 1:
                    (saved[update],) = saves
                elif update in (0, 100, 200, ENDPOINT.updates):
                    missing.append(
                        f"{label}: u{update} needs one raw checkpoint with digest and clock"
                    )
            if run.state != "finished":
                missing.append(f"{label}: training is {run.state}")
                saved.pop(ENDPOINT.updates, None)
            runs.append(EncoderRun(job.config.scene.encoder, seed, run, saved))
    return runs, missing


def run_placement(arm: EncoderRun) -> tuple[Status, RunWriter, int] | None:
    status, stored = arm.run.status, arm.run.stored
    endpoint = arm.saved.get(ENDPOINT.updates)
    if (
        status is None
        or status.attempts != 1
        or status.shared != 2
        or status.machine is None
        or not isinstance(status.hardware, GPU)
        or status.hardware.id not in ("L4", "NVIDIA L4")
        or status.hardware.count != 1
        or stored is None
        or len(stored.writers) != 1
        or endpoint is None
        or endpoint.wall_ms is None
    ):
        return None
    (writer,) = stored.writers
    if (
        writer.pod is None
        or writer.attempt is None
        or writer.attempt != status.attempt
        or writer.commit is None
        or stored.outcome is None
        or stored.outcome.writer != writer.writer
        or stored.outcome.state != "finished"
    ):
        return None
    return status, writer, endpoint.wall_ms


def shared_windows(runs: Sequence[EncoderRun]) -> tuple[SharedWindow, ...]:
    """Confirm actual RunPod overlap from started writers and durable endpoints."""
    windows = []
    revisions = set()
    for seed in ENDPOINT.seeds:
        paired = [arm for arm in runs if arm.seed == seed]
        if len(paired) != 2:
            continue
        left, right = (run_placement(arm) for arm in paired)
        if left is None or right is None:
            continue
        a, first, end_first = left
        b, second, end_second = right
        if (
            a.machine is None
            or a.machine != b.machine
            or first.pod != second.pod
            or first.attempt == second.attempt
        ):
            continue
        revisions.update((first.commit, second.commit))
        windows.append(
            SharedWindow(
                (paired[0].run.address, paired[1].run.address),
                a.machine,
                "RunPod L4",
                max(first.started_ms, second.started_ms),
                min(end_first, end_second),
            )
        )
    return tuple(windows) if len(revisions) == 1 else ()


def equal_time(
    runs: Sequence[EncoderRun], windows: Sequence[SharedWindow]
) -> tuple[dict[str, CheckpointRecord], list[str]]:
    if len(runs) != len(ENCODERS) * len(ENDPOINT.seeds):
        return {}, ["equal time: all four encoder runs are required"]
    eligible: dict[str, list[CheckpointRecord]] = {}
    errors = []
    machine_classes = set()
    for arm in runs:
        own = [
            window
            for window in windows
            if arm.run.address in window.runs
            and {member.run.address for member in runs if member.seed == arm.seed}
            == set(window.runs)
        ]
        if len(own) != 1:
            errors.append(f"{arm.label}: missing verified two-process training window")
            continue
        (window,) = own
        machine_classes.add(window.machine_class)
        if arm.run.status is not None and (
            arm.run.status.machine != window.machine or arm.run.status.attempts != 1
        ):
            errors.append(f"{arm.label}: shared window disagrees with launcher status")
            continue
        origin = arm.saved.get(0)
        if origin is None or origin.wall_ms is None or origin.wall_ms < window.start_ms:
            errors.append(f"{arm.label}: training began outside verified shared window")
            continue
        eligible[arm.label] = [
            saved
            for update, saved in arm.saved.items()
            if update > 0
            and saved.wall_ms is not None
            and origin.wall_ms <= saved.wall_ms <= window.end_ms
        ]
        if not eligible[arm.label]:
            errors.append(f"{arm.label}: no saved active checkpoint in shared window")
    if errors:
        return {}, errors
    if len(machine_classes) != 1:
        return {}, ["equal time: shared windows used different machine classes"]

    def seconds(record: CheckpointRecord) -> float:
        return record.at["training_seconds"]

    overlap = min(max(map(seconds, saved)) for saved in eligible.values())
    # Select the latest common time at or below overlap. At that time pick
    # the nearest save per arm, with an earlier save breaking ties.
    targets = sorted(
        {
            seconds(record)
            for saved in eligible.values()
            for record in saved
            if seconds(record) <= overlap
        },
        reverse=True,
    )
    for target in targets:
        selected = {
            label: min(
                saved,
                key=lambda record: (abs(seconds(record) - target), seconds(record)),
            )
            for label, saved in eligible.items()
        }
        clocks = [seconds(record) for record in selected.values()]
        if comparable_time(min(clocks), max(clocks)):
            return selected, []
    return {}, ["equal time: no four shared-window checkpoints agree within 15%"]


def play_complete_deals(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    """Make incomplete crossed deals retryable with Etude's ordinary failure path."""

    def complete(match: Match[Deal], result: Tables | Result | Exception) -> None:
        if isinstance(result, Result):
            legs = [
                play["game"]
                for play in result.tables.get("plays", ())
                if play.get("seat") == 0
                and play.get("valid")
                and play.get("score") in (0, 0.5, 1)
            ]
            if len(legs) != 4 or set(legs) != {0, 1, 2, 3}:
                emit(
                    match, ValueError("deal requires four valid Command-replayed legs")
                )
                return
        emit(match, result)

    play_batch(matches, complete)


def saved_player(record: CheckpointRecord) -> CheckpointPlayer:
    return CheckpointPlayer(
        name=f"{record.line}-u{record.at['updates']:.0f}",
        checkpoint=record.ref,
    )


@dataclass(frozen=True)
class ScoredCheckpoint:
    line: str
    update: int
    training_seconds: float
    sha256: str
    size_bytes: int

    @classmethod
    def from_record(cls, record: CheckpointRecord) -> "ScoredCheckpoint":
        digest, size = record.artifact.sha256, record.artifact.size_bytes
        assert digest is not None and size is not None
        return cls(
            record.line,
            int(record.at["updates"]),
            record.at["training_seconds"],
            digest,
            size,
        )


@dataclass(frozen=True)
class Comparison:
    family: str
    label: str
    first: CheckpointRecord
    second: CheckpointRecord | CheckpointPlayer | Code
    deals: range
    archive: ScoredCheckpoint | None = None

    def job(self, corpus: Input, environment: Environment) -> EvalJob:
        records = (self.first,)
        if isinstance(self.second, CheckpointRecord):
            records += (self.second,)
            opponent = saved_player(self.second)
        else:
            opponent = self.second
        return EvalJob(
            tournament=Benchmark(
                name=self.label,
                environment=environment,
                seatings=tuple(
                    Seating(
                        name=f"{self.label}-deal-{i:03d}",
                        players=(saved_player(self.first), opponent),
                        config=held_out_deal(i),
                        games=1,
                        seeds="one",
                        tags=(self.family,),
                    )
                    for i in self.deals
                ),
            ),
            play_batch=play_complete_deals,
            checkpoints=records,
            inputs=(corpus,),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=1,
            max_attempts=1,
        )


def archived_checkpoint(control: ControlRun, update: int) -> ScoredCheckpoint:
    pin = next(
        checkpoint for checkpoint in control.checkpoints if checkpoint.updates == update
    )
    return ScoredCheckpoint(
        f"{control.experiment}/{control.run}",
        update,
        pin.training_seconds,
        pin.sha256,
        pin.size_bytes,
    )


def comparisons(
    state: ExperimentState,
) -> tuple[list[Comparison], list[str]]:
    runs, missing = encoder_runs(state)
    revisions = {
        writer.commit
        for arm in runs
        if arm.run.stored is not None
        for writer in arm.run.stored.writers
        if writer.commit is not None
    }
    if len(revisions) > 1:
        return [], [*missing, "encoder jobs used different source revisions"]
    matched, time_missing = equal_time(runs, shared_windows(runs))
    matchups = []
    for update in (100, 200, ENDPOINT.updates):
        endpoint = update == ENDPOINT.updates
        deals = PRIMARY_DEALS if endpoint else PROGRESS_DEALS
        family = f"encoder-u{update}"
        for transformer, gru in product(
            (arm for arm in runs if arm.encoder == "transformer"),
            (arm for arm in runs if arm.encoder == "gru"),
        ):
            a, b = transformer.saved.get(update), gru.saved.get(update)
            if a is not None and b is not None:
                matchups.append(
                    Comparison(
                        family,
                        f"{family}-{transformer.seed}-vs-{gru.seed}",
                        a,
                        b,
                        deals,
                    )
                )
            if endpoint and matched:
                matchups.append(
                    Comparison(
                        "encoder-equal-time",
                        f"encoder-equal-time-{transformer.seed}-vs-{gru.seed}",
                        matched[transformer.label],
                        matched[gru.label],
                        PRIMARY_DEALS,
                    )
                )
        for arm in runs:
            if (saved := arm.saved.get(update)) is None:
                continue
            tag = f"native-v4-u{update}"
            matchups.append(
                Comparison(
                    tag,
                    f"{tag}-{arm.label}",
                    saved,
                    trophy_heuristic("native-v4"),
                    deals,
                )
            )
            if endpoint:
                for pin in ARCHIVES:
                    for pinned_update in (ENDPOINT.updates, 400):
                        tag = f"{pin.run.split('@')[0]}-u{pinned_update}"
                        matchups.append(
                            Comparison(
                                tag,
                                f"{tag}-{arm.label}-vs-{pin.seed}",
                                saved,
                                pin.player(pinned_update),
                                deals,
                                archived_checkpoint(pin, pinned_update),
                            )
                        )
                matchups.append(
                    Comparison(
                        "anchor-u2000",
                        f"anchor-u2000-{arm.label}",
                        saved,
                        LARGE_40902.player(2000),
                        ANCHOR_DEALS,
                        archived_checkpoint(LARGE_40902, 2000),
                    )
                )
    missing.append(
        "Colab archive equal time: void for the selected RunPod L4 placement"
    )
    return matchups, [*missing, *time_missing]


def scoring_jobs(matchups: Sequence[Comparison]) -> list[EvalJob]:
    if not matchups:
        return []
    corpus = corpus_input()
    environment = trophy_environment(corpus.sha256)
    return [comparison.job(corpus, environment) for comparison in matchups]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    matchups, _ = comparisons(state)
    return [*smoke_evaluations(state), *scoring_jobs(matchups)]


@dataclass(frozen=True)
class DealScore:
    label: str
    scheduled: int
    delivered: int
    complete: int
    rate: RateInterval | None
    checkpoints: tuple[ScoredCheckpoint, ...] = ()
    execution: tuple[EvalConfig, ...] = ()
    incomplete_deals: tuple[int, ...] = ()


def deal_interval(scores: Sequence[Sequence[float | None]]) -> RateInterval | None:
    """Pool seed pairings within each deal. Any missing leg leaves the score pending."""
    if (
        not scores
        or not scores[0]
        or any(value is None for row in scores for value in row)
    ):
        return None
    blocks = [
        fmean(value for value in deal if value is not None)
        for deal in zip(*scores, strict=True)
    ]
    indices = np.random.default_rng(699).integers(
        len(blocks), size=(10_000, len(blocks))
    )
    return bootstrap_mean_interval(blocks, indices)


def held_out_index(config: EvalConfig) -> int:
    seed = config["seed"]
    assert isinstance(seed, int)
    return seed - held_out_deal(0).seed


def endpoint_scores(
    state: ExperimentState,
    source: Path | str,
) -> tuple[list[DealScore], list[str]]:
    matchups, missing = comparisons(state)
    if not matchups:
        return [], missing
    jobs = scoring_jobs(matchups)
    environment = jobs[0].tournament.environment
    scheduled = {}
    for comparison, job in zip(matchups, jobs, strict=True):
        resolved, _ = assemble([job.recorded()]).resolve(
            state.lines, experiment=state.experiment
        )
        scheduled[comparison.label] = sorted(
            (item.match for item in resolved.schedule()),
            key=lambda match: held_out_index(match.config),
        )
    deliveries = {
        deal.match.key: deal
        for deal in read_endpoint_deals(
            [match for matches in scheduled.values() for match in matches],
            experiment=state.experiment,
            environment=environment,
            source=source,
        )
    }
    results = []
    pooled: dict[str, list[list[float | None]]] = {}
    for comparison in matchups:
        deals = [deliveries[match.key] for match in scheduled[comparison.label]]
        scores = [deal.score for deal in deals]
        checkpoints = (ScoredCheckpoint.from_record(comparison.first),)
        if isinstance(comparison.second, CheckpointRecord):
            checkpoints += (ScoredCheckpoint.from_record(comparison.second),)
        elif comparison.archive is not None:
            checkpoints += (comparison.archive,)
        execution: list[EvalConfig] = []
        for deal in deals:
            if deal.execution is not None and deal.execution not in execution:
                execution.append(deal.execution)
        results.append(
            DealScore(
                comparison.label,
                len(deals),
                sum(deal.run is not None for deal in deals),
                sum(score is not None for score in scores),
                deal_interval([scores]),
                checkpoints,
                tuple(execution),
                tuple(
                    i
                    for i, score in zip(comparison.deals, scores, strict=True)
                    if score is None
                ),
            )
        )
        if comparison.family.startswith("encoder-"):
            pooled.setdefault(comparison.family, []).append(scores)
    for family, scores in pooled.items():
        if len(scores) == len(ENDPOINT.seeds) ** 2:
            pairs = [
                result for result in results if result.label.startswith(family + "-")
            ]
            results.append(
                DealScore(
                    family,
                    sum(r.scheduled for r in pairs),
                    sum(r.delivered for r in pairs),
                    sum(r.complete for r in pairs),
                    deal_interval(scores),
                )
            )
    return results, missing


@dataclass(frozen=True)
class TrainingGuards:
    line: str
    peaks: dict[str, float]
    failures: tuple[str, ...]


def training_guards(state: ExperimentState, source: Path | str) -> list[TrainingGuards]:
    limits = {
        "numerical/nonfinite_count": 0,
        "numerical/rejected_steps": 0,
        "numerical/behavior_log_ratio_selected_abs_max": 0.2,
        "coordinates/rss_bytes": 24 * 1024**3,
        "coordinates/vram_peak_bytes": 11 * 1024**3,
    }
    runs, _ = encoder_runs(state)
    if not runs:
        return []
    data = {
        run.address: run
        for run in read_all(
            source,
            state.experiment,
            metrics=frozenset(limits),
        )
    }
    guards = []
    expected = np.arange(1, ENDPOINT.updates + 1)
    for arm in runs:
        run = data.get(arm.run.stored_address or arm.run.address)
        peaks = {}
        failures = []
        for metric, limit in limits.items():
            points = run.points(metric, "updates") if run is not None else None
            if (
                points is None
                or not np.array_equal(points.x, expected)
                or not np.isfinite(points.y).all()
            ):
                failures.append(f"{metric}: incomplete u1–u{ENDPOINT.updates} history")
                continue
            value = float(points.y.max())
            peaks[metric] = value
            if value > limit or metric.endswith("selected_abs_max") and value == limit:
                failures.append(f"{metric}: peak {value:g}, limit {limit:g}")
        guards.append(TrainingGuards(arm.run.line, peaks, tuple(failures)))
    return guards


def wide_encoder(
    scores: Sequence[DealScore], guards: Sequence[TrainingGuards]
) -> str | None:
    """Apply the pre-scoring selection rule once the primary endpoint clears guards."""
    if len(guards) != len(ENCODERS) * len(ENDPOINT.seeds) or any(
        guard.failures for guard in guards
    ):
        return None
    primary = next(
        (score.rate for score in scores if score.label == "encoder-equal-time"), None
    )
    if primary is None:
        return None
    return "transformer" if primary.mean >= 0.55 and primary.lower > 0.5 else "gru"


def main() -> None:
    import argparse
    from dataclasses import asdict
    import json

    parser = argparse.ArgumentParser(
        description="Read replay-complete Scene deal scores"
    )
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    state = observe(args.source, "tla_scene_scale")
    scores, missing = endpoint_scores(state, args.source)
    guards = training_guards(state, args.source)
    print(
        json.dumps(
            {
                "scores": [asdict(score) for score in scores],
                "ineligible": missing,
                "training_guards": [asdict(guard) for guard in guards],
                "encoder_for_wide_run": wide_encoder(scores, guards),
            },
            indent=2,
        )
    )


def report() -> Report:
    return Report(
        score=Score(table="plays", value="score", reference=0.5, unit="games"),
        clock="updates",
        evals=tuple(
            Curve(title=family, matches=Matches(tag=family))
            for family in (
                "encoder-equal-time",
                "encoder-u300",
                "encoder-u200",
                "encoder-u100",
                "native-v4-u300",
                "native-v4-u200",
                "native-v4-u100",
                "screen-ep1-u300",
                "screen-ep2-u300",
                "screen-ep1-u400",
                "screen-ep2-u400",
                "anchor-u2000",
                "smoke-vs-screen-ep2",
            )
        ),
        ml=ML,
        perf=PERF,
    )


if __name__ == "__main__":
    main()
