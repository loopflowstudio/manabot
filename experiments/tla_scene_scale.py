"""Benchmark wider Scene policies on the standing TLA trophy split.

Bench jobs keep the training population, logical minibatch and schedule fixed.
The encoder comparison seats saved raw milestones on held-out trophy deals.
Smokes use the same trainer with two streams and score one crossed deal.
"""

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import product
import json
import os
from pathlib import Path
from shlex import join
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.errors import LauncherError
from etude.eval.query import statsdb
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
from etude.experiment import state_of
from etude.jobs import (
    EvalJob,
    ExperimentState,
    RunState,
    TrainingJob,
    TrainingRunSummary,
)
from etude.launch import client
from etude.launch.records import GPU, Status
from etude.records import ArtifactRef, RunWriter
from etude.report import Curve, Matches, Report, Score, markdown_file
from etude.run import RunListing, as_storage
from etude.spec import Input
from etude.train.read import RunData, read_all
from etude.train.tracking import track
import numpy as np
from pydantic import Field, TypeAdapter

from manabot.env.failures import ActionCutoffCounts
from manabot.eval.results import RateInterval, bootstrap_mean_interval
from manabot.eval.tla_control import (
    EndpointDeal,
    comparable_time,
    read_endpoint_deals,
    recorded_training_config,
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
from manabot.infra.artifacts import fetch_etude_checkpoint
from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import (
    LARGE_40902,
    V2_MEDIUM_40901,
    V2_MEDIUM_40902,
    ControlCheckpoint,
    ControlRun,
    Preset,
)
from manabot.recipes.tla_trophy_pools import corpus_input
from manabot.scene.config import SceneConfig
from manabot.training.learning import recommended_training_precision
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF

ENCODERS = ("gru", "transformer")
ENDPOINT = Preset(
    "medium",
    updates=300,
    checkpoint_every=50,
    seeds=(40901, 40902),
    max_hours=7.0,
    max_usd=Decimal("5"),
    max_attempts=1,
)
SCHEDULE_STEPS = 2000
BENCH = replace(
    ENDPOINT,
    updates=8,
    checkpoint_every=8,
    seeds=(40901,),
    max_hours=0.8,
    max_usd=Decimal("0.375"),
)
ENCODER_PACE = replace(
    ENDPOINT, updates=4, checkpoint_every=4, max_hours=0.40, max_usd=Decimal("0.45")
)
PACE_COHORT = "scene-w160l8-pace"
ENDPOINT_COHORT = "scene-w160l8-printings-u300"
ENCODER_COHORT = frozenset(
    f"{encoder}@{seed}" for encoder, seed in product(ENCODERS, ENDPOINT.seeds)
)
ENCODER_GPUS = frozenset(
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA L40S")
)
PRIMARY_DEALS = range(64)
PROGRESS_DEALS = range(32)
ANCHOR_DEALS = range(160, 192)
BenchStage = Literal["bench-a", "bench-b", "bench-encoder-rows"]
Stage = Literal[
    "bench-a",
    "bench-b",
    "bench-encoder-rows",
    "encoder-parity",
    "encoder-pace",
    "encoders",
]
BENCH_SCENES: dict[BenchStage, tuple[tuple[SceneConfig, int], ...]] = {
    "bench-a": tuple((SceneConfig(160, 5, 8, encoder), 64) for encoder in ENCODERS),
    "bench-b": (
        (SceneConfig(160, 5, 4, "gru"), 64),
        (SceneConfig(256, 4, 8, "gru"), 64),
        (SceneConfig(384, 6, 4, "gru"), 64),
        (SceneConfig(384, 6, 8, "gru"), 64),
        (SceneConfig(384, 6, 8, "transformer"), 64),
        (SceneConfig(384, 6, 8, "gru"), 256),
    ),
    "bench-encoder-rows": tuple(
        (SceneConfig(160, 5, 8, encoder), 256) for encoder in ENCODERS
    ),
}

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
    updates: int = Field(default=ENDPOINT.updates, ge=1)
    checkpoint_every: int = Field(default=ENDPOINT.checkpoint_every, ge=1)
    scene: SceneConfig
    rows: int = 64
    combat_probe_every: Literal[0] = 0


def settings(config: Config) -> SelfPlay:
    validate_training_head_width(config.scene.width, config.scene.heads)
    return tla_trophy.settings(
        config, scene=config.scene, schedule_steps=SCHEDULE_STEPS
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def wait_for_encoders(directory: Path, label: str, *, timeout: float = 300) -> None:
    """Keep all four runs at startup until every Etude writer has opened."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / label).touch()
    deadline = monotonic() + timeout
    while missing := ENCODER_COHORT.difference(
        path.name for path in directory.iterdir()
    ):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Scene writers did not start: {', '.join(sorted(missing))}"
            )
        sleep(min(0.25, remaining))


def wait_for_encoder_writers(config: Config, seed: int | None) -> Path | None:
    if config.device == "cuda" and os.environ.get("ETUDE_ATTEMPT"):
        cohort = os.environ["ETUDE_JOB_NAME"].removesuffix(f"-{config.scene.encoder}")
        # The launched slots share this worker directory. Keep the ready
        # files outside the track store so the courier has nothing to ship.
        peers = (
            Path(os.environ["ETUDE_TRACK_DIR"]).parent
            / "scene-encoders"
            / os.environ["ETUDE_EXPERIMENT"]
            / cohort
            / os.environ["ETUDE_COMMIT"]
        )
        wait_for_encoders(peers, f"{config.scene.encoder}@{seed}")
        print("All four Scene encoder writers ready", flush=True)
        return peers
    return None


def train_paired(config: Config) -> None:
    resolved = settings(config)
    with track(clocks=CLOCKS, config=config) as run:
        peers = wait_for_encoder_writers(config, run.seed)
        if peers is not None and peers.parent.name == PACE_COHORT:
            # All four slots stay occupied while one worker times both layouts.
            if (config.scene.encoder, run.seed) == ("gru", ENDPOINT.seeds[0]):
                subprocess.run(
                    scene_test_command("scene_printing_layout_cost and cuda"),
                    check=True,
                )
            wait_for_encoders(
                peers / "layout-measured", f"{config.scene.encoder}@{run.seed}"
            )
        self_play(resolved, run, updates=config.updates)


def encoder_parity_probe(config: Config) -> None:
    with track(clocks=CLOCKS, config=config) as run:
        wait_for_encoder_writers(config, run.seed)
        subprocess.run(parity_test_command(config.scene), check=True)


def parity_gated_job(
    name: str,
    preset: Preset,
    scene: SceneConfig,
    rows: int,
    train: Callable[[Config], None],
    revision: str | None,
) -> TrainingJob[Config]:
    job = tla_trophy.training_job(
        name,
        preset=preset,
        train=train,
        config=tla_trophy.preset_config(preset, Config, scene=scene, rows=rows),
        smoke=tla_trophy.smoke_config(Config, scene=scene),
        revision=revision,
    )
    setup = (
        (job.setup or "")
        + 'uv run --no-sync python -c "import torch; assert torch.cuda.is_available()"\n'
        + join(parity_test_command(job.config.scene))
        + "\n"
    )
    return job.model_copy(update={"setup": setup})


def parity_test_command(scene: SceneConfig) -> list[str]:
    case = f"w{scene.width}l{scene.depth}-{scene.encoder}"
    return scene_test_command(
        f"scene_collection_and_learner_agree_at_training_sizes and cuda and {case}"
    )


def scene_test_command(selection: str) -> list[str]:
    return [
        "uv",
        "run",
        "--no-sync",
        "--with",
        "pytest==9.0.2",
        "python",
        "-m",
        "pytest",
        "-qs",
        "tests/training/test_scene_self_play.py",
        "-k",
        selection,
    ]


def encoder_probe_job(scene: SceneConfig, revision: str | None) -> TrainingJob[Config]:
    return TrainingJob(
        name=f"encoder-parity-{scene.encoder}",
        train=encoder_parity_probe,
        config=tla_trophy.preset_config(ENDPOINT, Config, scene=scene, rows=256),
        seeds=ENDPOINT.seeds,
        repo=str(tla_trophy.ROOT),
        revision=revision,
        setup=machine_setup(" --extra artifacts")
        + 'uv run --no-sync python -c "import torch; assert torch.cuda.is_available()"\n',
        extras=("artifacts",),
        max_hours=1 / 12,
        max_usd=Decimal("0.25"),
        max_attempts=1,
    )


def training_jobs(
    revision: str | None = None,
    stage: Stage = "encoders",
) -> list[TrainingJob[Config]]:
    if stage not in ("encoder-parity", "encoder-pace", "encoders"):
        return [
            parity_gated_job(
                f"bench-w{scene.width}l{scene.depth}-{scene.encoder}-r{rows}-fp32-critic",
                BENCH,
                scene,
                rows,
                train,
                revision,
            )
            for scene, rows in BENCH_SCENES[stage]
        ]
    scenes = [SceneConfig(160, 5, 8, encoder) for encoder in ENCODERS]
    if stage == "encoder-parity":
        return [encoder_probe_job(scene, revision) for scene in scenes]
    preset, prefix = (
        (ENCODER_PACE, PACE_COHORT)
        if stage == "encoder-pace"
        else (ENDPOINT, ENDPOINT_COHORT)
    )
    return [
        parity_gated_job(
            f"{prefix}-{scene.encoder}", preset, scene, 256, train_paired, revision
        )
        for scene in scenes
    ]


def smoke_evaluations(state: ExperimentState) -> list[EvalJob]:
    """Verify that each local smoke produces a playable Scene checkpoint."""
    jobs = []
    stages: tuple[Stage, ...] = (*BENCH_SCENES, "encoders")
    for training in (job for stage in stages for job in training_jobs(stage=stage)):
        if training.smoke is None:
            continue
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
class EncoderRun:
    encoder: str
    seed: int
    run: TrainingRunSummary
    saved: dict[int, CheckpointRecord]

    @property
    def label(self) -> str:
        return f"{self.encoder}@{self.seed}"


def encoder_runs(
    state: ExperimentState,
    stage: Literal["encoders", "encoder-pace"] = "encoders",
) -> tuple[list[EncoderRun], list[str]]:
    runs = []
    missing = []
    for job in training_jobs(stage=stage):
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
            endpoint = job.config.updates
            for update in range(0, endpoint + 1, job.config.checkpoint_every):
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
                elif update in (0, 100, 200, endpoint):
                    missing.append(
                        f"{label}: u{update} needs one raw checkpoint with digest and clock"
                    )
            if run.state != "finished":
                missing.append(f"{label}: training is {run.state}")
                saved.pop(endpoint, None)
            runs.append(EncoderRun(job.config.scene.encoder, seed, run, saved))
    return runs, missing


def encoder_launch_failures(state: ExperimentState) -> tuple[str, ...]:
    """Read setup failures even when the launcher never opened a writer."""
    failures = []
    for job in training_jobs():
        config = job.config.model_dump(mode="json")
        for run in state.runs:
            status = run.status
            if (
                run.launch == job.name
                and run.seed in job.seeds
                and run.continues is None
                and status is not None
                and status.done
                and status.outcome not in (None, "succeeded")
                and recorded_training_config(run) == config
            ):
                label = f"{job.config.scene.encoder}@{run.seed}"
                failures.append(f"{label}: {status.phase_and_clock()}")
    return tuple(sorted(failures))


@dataclass(frozen=True)
class EqualTime:
    state: Literal["pending", "ineligible", "eligible"]
    reasons: tuple[str, ...]
    checkpoints: dict[str, CheckpointRecord] | None = None
    launch_failed: bool = False


def run_placement(arm: EncoderRun) -> tuple[Status, RunWriter] | EqualTime:
    """Admit the started writer independently of checkpoint completion."""
    status, stored = arm.run.status, arm.run.stored
    if status is None or status.attempts == 0 or stored is None or not stored.writers:
        return EqualTime(
            "pending", (f"{arm.label}: awaiting launcher and writer records",)
        )
    size = len(ENCODER_COHORT)
    if (
        status.attempts != 1
        or status.shared > size
        or status.done
        and status.shared != size
        or len(stored.writers) != 1
        or status.hardware is not None
        and (
            not isinstance(status.hardware, GPU)
            or status.hardware.id not in ENCODER_GPUS
            or status.hardware.count != 1
        )
    ):
        return EqualTime(
            "ineligible",
            (
                f"{arm.label}: expected one writer on a PRO 6000 or L40S shared by four runs",
            ),
        )
    (writer,) = stored.writers
    if (
        status.shared != size
        or status.machine is None
        or status.hardware is None
        or status.attempt is None
        or writer.attempt is None
        or writer.commit is None
    ):
        return EqualTime(
            "pending", (f"{arm.label}: awaiting complete four-run placement evidence",)
        )
    if writer.attempt != status.attempt:
        return EqualTime(
            "ineligible", (f"{arm.label}: writer differs from launcher attempt",)
        )
    return status, writer


def writer_placements(
    runs: Sequence[EncoderRun],
) -> list[tuple[Status, RunWriter]] | EqualTime:
    placements = []
    findings = []
    for arm in runs:
        placement = run_placement(arm)
        if isinstance(placement, EqualTime):
            findings.append(placement)
        else:
            placements.append(placement)
    if findings:
        return EqualTime(
            "ineligible"
            if any(item.state == "ineligible" for item in findings)
            else "pending",
            tuple(reason for item in findings for reason in item.reasons),
        )
    return placements


@dataclass(frozen=True)
class PaceUpdate:
    writer: str
    update: int
    after_ms: float
    finished_ms: float
    rows: int
    collection_seconds: float
    learning_seconds: float


def shared_pace_updates(
    starts_ms: Sequence[float], writers: Sequence[Sequence[PaceUpdate]]
) -> tuple[PaceUpdate, ...]:
    """Keep full post-warm-up intervals inside the four writers' overlap."""
    if len(starts_ms) != len(ENCODER_COHORT) or len(writers) != len(starts_ms):
        return ()
    expected = list(range(1, ENCODER_PACE.updates + 1))
    if any([row.update for row in rows] != expected for rows in writers):
        return ()
    first, last = max(starts_ms), min(rows[-1].finished_ms for rows in writers)
    return tuple(
        row
        for rows in writers
        for row in rows
        if row.update > 1 and first <= row.after_ms < row.finished_ms <= last
    )


@dataclass(frozen=True)
class EncoderPace:
    encoder: str
    updates: int
    rows: int
    collection_seconds: float
    learning_seconds: float
    wall_seconds: float
    wall_seconds_per_update: float | None


@dataclass(frozen=True)
class PaceReadout:
    updates: tuple[PaceUpdate, ...] = ()
    encoders: tuple[EncoderPace, ...] = ()
    reasons: tuple[str, ...] = ()


def encoder_pace(state: ExperimentState, listing: RunListing) -> PaceReadout:
    arms, missing = encoder_runs(state, stage="encoder-pace")
    if missing:
        return PaceReadout(reasons=tuple(missing))
    placements = writer_placements(arms)
    if isinstance(placements, EqualTime):
        return PaceReadout(reasons=placements.reasons)
    if (
        len({status.machine for status, _ in placements}) != 1
        or len({writer.commit for _, writer in placements}) != 1
        or len({writer.attempt for _, writer in placements}) != len(ENCODER_COHORT)
    ):
        return PaceReadout(reasons=("pace writers need one allocation and revision",))

    starts = []
    intervals = []
    for arm, (_, writer) in zip(arms, placements, strict=True):
        origin = arm.saved.get(0)
        stored = arm.run.stored
        if (
            origin is None
            or origin.wall_ms is None
            or "hours_since_start" not in origin.at
            or stored is None
            or stored.outcome is None
            or stored.outcome.writer != writer.writer
        ):
            return PaceReadout(reasons=(f"{arm.label}: incomplete writer clocks",))
        starts.append(origin.wall_ms)
        metrics = {
            "coordinates/updates",
            "coordinates/learner_transitions",
            "time/collection",
            "time/learning",
        }
        (data,) = read_all(
            listing,
            state.experiment,
            declarations=[
                declared
                for declared in listing.declarations
                if stored.file is not None and declared.file.id == stored.file.id
            ],
            metrics=frozenset(metrics),
        )
        progress = data.points("coordinates/updates")
        readings = {}
        for name in metrics - {"coordinates/updates"}:
            points = data.points(name, "updates")
            readings[name] = dict(zip(points.x, points.y, strict=True))
        previous_ms = origin.wall_ms
        previous_rows = 0
        updates = []
        for elapsed, number in zip(progress.x, progress.y, strict=True):
            if number < 1:
                continue
            finished_ms = round(
                origin.wall_ms + (elapsed - origin.at["hours_since_start"]) * 3_600_000
            )
            if any(number not in values for values in readings.values()):
                return PaceReadout(reasons=(f"{arm.label}: incomplete update metrics",))
            rows = int(readings["coordinates/learner_transitions"][number])
            updates.append(
                PaceUpdate(
                    arm.label,
                    int(number),
                    previous_ms,
                    finished_ms,
                    rows - previous_rows,
                    float(readings["time/collection"][number]),
                    float(readings["time/learning"][number]),
                )
            )
            previous_ms, previous_rows = finished_ms, rows
        intervals.append(updates)

    qualifying = shared_pace_updates(starts, intervals)
    summaries = []
    for encoder in ENCODERS:
        rows = [row for row in qualifying if row.writer.startswith(f"{encoder}@")]
        wall = sum(row.finished_ms - row.after_ms for row in rows) / 1000
        summaries.append(
            EncoderPace(
                encoder,
                len(rows),
                sum(row.rows for row in rows),
                sum(row.collection_seconds for row in rows),
                sum(row.learning_seconds for row in rows),
                wall,
                wall / len(rows) if rows else None,
            )
        )
    return PaceReadout(qualifying, tuple(summaries))


def equal_time(runs: Sequence[EncoderRun]) -> EqualTime:
    """Check immutable starts before selecting saves from the shared active window."""
    labels = {arm.label for arm in runs}
    if len(labels) != len(runs) or labels - ENCODER_COHORT:
        return EqualTime("ineligible", ("unexpected encoder runs in comparison",))
    if missing := ENCODER_COHORT - labels:
        return EqualTime(
            "pending", (f"awaiting encoder runs: {', '.join(sorted(missing))}",)
        )

    placed = writer_placements(runs)
    if isinstance(placed, EqualTime):
        return placed
    writers = [writer for _, writer in placed]
    # Launcher attempts identify the actual allocation. The worker may omit
    # its provider pod ID, but recorded pod IDs must agree.
    pods = {writer.pod for writer in writers if writer.pod is not None}
    if (
        len({status.machine for status, _ in placed}) != 1
        or len(
            {
                status.hardware.id
                for status, _ in placed
                if isinstance(status.hardware, GPU)
            }
        )
        != 1
        or len({writer.attempt for writer in writers}) != len(runs)
        or len(pods) > 1
    ):
        return EqualTime(
            "ineligible", ("encoder writers did not share one GPU allocation",)
        )
    if len({writer.commit for writer in writers}) != 1:
        return EqualTime(
            "ineligible", ("encoder writers used different source revisions",)
        )

    start = max(writer.started_ms for writer in writers)
    origins: dict[str, int] = {}
    endpoints: list[int] = []
    invalid: list[str] = []
    pending: list[str] = []
    for arm, writer in zip(runs, writers, strict=True):
        origin = arm.saved.get(0)
        if origin is None or origin.wall_ms is None:
            pending.append(f"{arm.label}: awaiting timestamped u0 save")
        elif origin.wall_ms < start:
            early = (start - origin.wall_ms) / 1000
            invalid.append(
                f"{arm.label}: u0 precedes shared writer start by {early:.3f} s"
            )
        else:
            origins[arm.label] = origin.wall_ms

        stored = arm.run.stored
        assert stored is not None
        outcome = stored.outcome
        endpoint = arm.saved.get(ENDPOINT.updates)
        if arm.run.state == "failed":
            invalid.append(
                f"{arm.label}: training failed before a finished u{ENDPOINT.updates} save"
            )
        elif outcome is not None and outcome.writer != writer.writer:
            invalid.append(f"{arm.label}: outcome differs from started writer")
        elif (
            outcome is None
            or outcome.state != "finished"
            or endpoint is None
            or endpoint.wall_ms is None
        ):
            pending.append(f"{arm.label}: awaiting finished u{ENDPOINT.updates} save")
        else:
            endpoints.append(endpoint.wall_ms)
    if invalid:
        return EqualTime("ineligible", tuple(invalid + pending))
    if pending:
        return EqualTime("pending", tuple(pending))

    end = min(endpoints)
    eligible = {
        arm.label: [
            saved
            for update, saved in arm.saved.items()
            if 0 < update <= ENDPOINT.updates
            and saved.wall_ms is not None
            and origins[arm.label] <= saved.wall_ms <= end
        ]
        for arm in runs
    }
    if missing := [label for label, saves in eligible.items() if not saves]:
        return EqualTime(
            "ineligible",
            tuple(
                f"{label}: no active checkpoint in shared window" for label in missing
            ),
        )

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
            return EqualTime("eligible", (), selected)
    return EqualTime(
        "ineligible", ("no four shared-window checkpoints agree within 15%",)
    )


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
    training_seconds: float | None
    sha256: str
    size_bytes: int

    @classmethod
    def from_record(cls, record: CheckpointRecord) -> "ScoredCheckpoint":
        digest, size = record.artifact.sha256, record.artifact.size_bytes
        assert digest is not None and size is not None
        return cls(
            record.line,
            int(record.at["updates"]),
            record.at.get("training_seconds"),
            digest,
            size,
        )


@dataclass(frozen=True)
class ArchivePin:
    control: ControlRun
    milestone: ControlCheckpoint

    @classmethod
    def at(cls, control: ControlRun, update: int) -> "ArchivePin":
        return cls(
            control, next(pin for pin in control.checkpoints if pin.updates == update)
        )

    @property
    def player(self) -> CheckpointPlayer:
        return self.control.player(self.milestone.updates)

    def scored(self) -> ScoredCheckpoint:
        return ScoredCheckpoint(
            f"{self.control.experiment}/{self.control.run}",
            self.milestone.updates,
            self.milestone.training_seconds,
            self.milestone.sha256,
            self.milestone.size_bytes,
        )


@dataclass(frozen=True)
class Comparison:
    family: str
    label: str
    first: CheckpointRecord
    second: CheckpointRecord | ArchivePin | Code
    deals: range

    def job(self, corpus: Input, environment: Environment) -> EvalJob:
        records = (self.first,)
        if isinstance(self.second, CheckpointRecord):
            records += (self.second,)
            opponent = saved_player(self.second)
        elif isinstance(self.second, ArchivePin):
            opponent = self.second.player
        else:
            opponent = self.second
        players = (saved_player(self.first), opponent)
        return EvalJob(
            tournament=Benchmark(
                name=self.label,
                environment=environment,
                seatings=tuple(
                    Seating(
                        name=f"{self.label}-deal-{i:03d}",
                        players=players,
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


@dataclass(frozen=True)
class ComparisonGrid:
    arms: list[EncoderRun]
    matchups: list[Comparison]
    required_deliveries: list[str]
    missing: list[str]
    timing: EqualTime


def comparisons(
    state: ExperimentState, *, launcher_unavailable: str | None = None
) -> ComparisonGrid:
    arms, missing = encoder_runs(state)
    revisions = {
        writer.commit
        for arm in arms
        if arm.run.stored is not None
        for writer in arm.run.stored.writers
        if writer.commit is not None
    }
    failures = encoder_launch_failures(state)
    if failures:
        timing = EqualTime("ineligible", failures, launch_failed=True)
    elif launcher_unavailable is not None:
        timing = EqualTime("pending", (launcher_unavailable,))
    else:
        timing = equal_time(arms)
    compatible = len(revisions) <= 1
    if not compatible:
        missing.append("encoder jobs used different source revisions")
    runs = {arm.label: arm.saved for arm in arms}
    matched = timing.checkpoints
    matchups: list[Comparison] = []
    required_deliveries: list[str] = []

    def seat(
        family: str,
        pairing: str,
        first: CheckpointRecord | None,
        second: CheckpointRecord | ArchivePin | Code | None,
        deals: range,
        *,
        required: bool = False,
    ) -> None:
        label = f"{family}-{pairing}"
        if required:
            required_deliveries.append(label)
        if compatible and first is not None and second is not None:
            matchups.append(Comparison(family, label, first, second, deals))

    for update in (100, 200, ENDPOINT.updates):
        endpoint = update == ENDPOINT.updates
        deals = PRIMARY_DEALS if endpoint else PROGRESS_DEALS
        family = f"encoder-u{update}"
        for seed_a, seed_b in product(ENDPOINT.seeds, repeat=2):
            transformer, gru = f"transformer@{seed_a}", f"gru@{seed_b}"
            pairing = f"{seed_a}-vs-{seed_b}"
            seat(
                family,
                pairing,
                runs.get(transformer, {}).get(update),
                runs.get(gru, {}).get(update),
                deals,
                required=endpoint,
            )
            if endpoint and matched:
                seat(
                    "encoder-equal-time",
                    pairing,
                    matched[transformer],
                    matched[gru],
                    deals,
                )
        for label in sorted(ENCODER_COHORT):
            saved = runs.get(label, {}).get(update)
            seat(
                f"native-v4-u{update}",
                label,
                saved,
                trophy_heuristic("native-v4"),
                deals,
                required=endpoint,
            )
            if endpoint:
                for pin in ARCHIVES:
                    for pinned_update in (ENDPOINT.updates, 400):
                        tag = f"{pin.run.split('@')[0]}-u{pinned_update}"
                        seat(
                            tag,
                            f"{label}-vs-{pin.seed}",
                            saved,
                            ArchivePin.at(pin, pinned_update),
                            deals,
                            required=True,
                        )
                seat(
                    "anchor-u2000",
                    label,
                    saved,
                    ArchivePin.at(LARGE_40902, 2000),
                    ANCHOR_DEALS,
                    required=True,
                )
    missing.append("Colab archive equal time: void for the packed RunPod placement")
    return ComparisonGrid(arms, matchups, required_deliveries, missing, timing)


def scoring_jobs(matchups: Sequence[Comparison]) -> list[EvalJob]:
    if not matchups:
        return []
    corpus = corpus_input()
    environment = trophy_environment(corpus.sha256)
    return [comparison.job(corpus, environment) for comparison in matchups]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return [*smoke_evaluations(state), *scoring_jobs(comparisons(state).matchups)]


@dataclass(frozen=True)
class RejectedDeal:
    index: int
    match: str
    run: str
    score: float
    execution: EvalConfig | None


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
    configured_precision: tuple[str, ...] = ()
    missing_readings: tuple[str, ...] = ()
    rejected_deals: tuple[RejectedDeal, ...] = ()


SCORING_EXECUTION = {"backend": "torch", "device": "cpu", "precision": "float32"}


def admitted_score(deal: EndpointDeal) -> float | None:
    if deal.execution is not None and all(
        deal.execution.get(field) == value for field, value in SCORING_EXECUTION.items()
    ):
        return deal.score
    return None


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


def execution_receipts(rows: Iterable[EvalConfig | None]) -> tuple[EvalConfig, ...]:
    receipts: list[EvalConfig] = []
    for row in rows:
        if row is not None and row not in receipts:
            receipts.append(row)
    return tuple(receipts)


def pairing_score(
    comparison: Comparison,
    deals: Sequence[EndpointDeal],
    scores: Sequence[float | None],
) -> DealScore:
    checkpoints = (ScoredCheckpoint.from_record(comparison.first),)
    if isinstance(comparison.second, CheckpointRecord):
        checkpoints += (ScoredCheckpoint.from_record(comparison.second),)
    elif isinstance(comparison.second, ArchivePin):
        checkpoints += (comparison.second.scored(),)
    incomplete = [
        deal for deal, score in zip(deals, scores, strict=True) if score is None
    ]
    return DealScore(
        label=comparison.label,
        scheduled=len(deals),
        delivered=sum(deal.run is not None for deal in deals),
        complete=len(deals) - len(incomplete),
        rate=deal_interval([scores]),
        checkpoints=checkpoints,
        execution=execution_receipts(deal.execution for deal in deals),
        incomplete_deals=tuple(
            held_out_index(deal.match.config) for deal in incomplete
        ),
        configured_precision=tuple(
            sorted({Deal.model_validate(deal.match.config).precision for deal in deals})
        ),
        missing_readings=tuple(
            f"execution/{field}"
            for field in SCORING_EXECUTION
            if not deals or any(field not in (deal.execution or {}) for deal in deals)
        ),
        rejected_deals=tuple(
            RejectedDeal(
                held_out_index(deal.match.config),
                deal.match.key,
                deal.run,
                deal.score,
                deal.execution,
            )
            for deal in incomplete
            if deal.score is not None and deal.run is not None
        ),
    )


def endpoint_scores(
    state: ExperimentState,
    source: RunListing | Path | str,
    grid: ComparisonGrid,
) -> list[DealScore]:
    matchups = grid.matchups
    if not matchups:
        return []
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
    with statsdb(state.experiment, source) as db:
        deliveries = {
            deal.match.key: deal
            for deal in read_endpoint_deals(
                [match for matches in scheduled.values() for match in matches],
                db=db,
                environment=environment,
            )
        }
    results = []
    pooled: dict[str, list[tuple[DealScore, list[float | None]]]] = {}
    for comparison in matchups:
        deals = [deliveries[match.key] for match in scheduled[comparison.label]]
        scores = [admitted_score(deal) for deal in deals]
        pair = pairing_score(comparison, deals, scores)
        results.append(pair)
        if comparison.family.startswith("encoder-"):
            pooled.setdefault(comparison.family, []).append((pair, scores))
    for family, pairings in pooled.items():
        if len(pairings) == len(ENDPOINT.seeds) ** 2:
            pairs, score_rows = zip(*pairings, strict=True)
            results.append(
                DealScore(
                    family,
                    sum(r.scheduled for r in pairs),
                    sum(r.delivered for r in pairs),
                    sum(r.complete for r in pairs),
                    deal_interval(score_rows),
                    checkpoints=tuple(
                        dict.fromkeys(cp for pair in pairs for cp in pair.checkpoints)
                    ),
                    execution=execution_receipts(
                        row for pair in pairs for row in pair.execution
                    ),
                    configured_precision=tuple(
                        sorted({p for pair in pairs for p in pair.configured_precision})
                    ),
                    missing_readings=tuple(
                        sorted(
                            {name for pair in pairs for name in pair.missing_readings}
                        )
                    ),
                )
            )
    return results


GUARD_LIMITS = {
    "numerical/nonfinite_count": 0,
    "numerical/rejected_steps": 0,
    "numerical/behavior_log_ratio_selected_abs_max": 0.2,
    "coordinates/rss_bytes": 24 * 1024**3,
    "coordinates/vram_peak_bytes": 11 * 1024**3,
}
ALL_ACTION_MAX = "numerical/behavior_log_ratio_abs_max"
ALL_ACTION_MEAN = "numerical/behavior_log_ratio_abs_mean"
EXECUTION_METRICS = ("execution/backend", "execution/device", "execution/precision")


@dataclass(frozen=True)
class TrainingGuards:
    line: str
    training_state: RunState
    peaks: dict[str, float]
    failures: tuple[str, ...]
    pending: tuple[str, ...]


@dataclass(frozen=True)
class TrainingDiagnostics:
    line: str
    all_action_log_ratio_max: float | None
    mean_update_all_action_log_ratio: float | None
    unreadable_games: int | None
    first_64_decisions: int | None
    first_64_overflows: int | None
    first_64_dropped_actions: int | None
    configured_execution: dict[str, str]
    execution: dict[str, tuple[str, ...]]
    missing_readings: tuple[str, ...]


def retained_training_counts(
    run: RunData,
) -> tuple[int | None, ActionCutoffCounts | None]:
    """Read terminal-run counts from verified Etude out members."""
    unreadable = None
    cutoff = None
    for member in run.out:
        ledger = member.path.startswith("game-attempts/") and member.path.endswith(
            ".jsonl"
        )
        if not ledger and not (
            member.path.startswith("failures/action-cutoff-")
            and member.path.endswith(".json")
        ):
            continue
        # Remote ledgers can be large. Release each download after reading it.
        with TemporaryDirectory(prefix="scene-score-") as temp:
            path = fetch_etude_checkpoint(
                ArtifactRef(
                    uri=member.uri, sha256=member.sha256, size_bytes=member.size_bytes
                ),
                Path(temp) / "receipt",
            )
            if ledger:
                with path.open() as stream:
                    unreadable = (unreadable or 0) + sum(
                        json.loads(row)["attempt"]["outcome"] == "unreadable"
                        for row in stream
                    )
            else:
                if cutoff is None:
                    cutoff = ActionCutoffCounts()
                for row in json.loads(path.read_bytes())["counts_by_kind"].values():
                    cutoff.decisions += row["decisions"]
                    cutoff.overflows += row["overflows"]
                    cutoff.dropped_actions += row["dropped_actions"]
    return unreadable, cutoff


def training_readings(
    runs: Sequence[EncoderRun], experiment: str, listing: RunListing
) -> tuple[list[TrainingGuards], list[TrainingDiagnostics]]:
    if not runs:
        return [], []
    # Numeric projections drop the text columns that hold execution receipts.
    admitted = {
        arm.run.stored.file.id for arm in runs if arm.run.stored and arm.run.stored.file
    }
    declarations = [
        declared for declared in listing.declarations if declared.file.id in admitted
    ]
    data = {
        run.address: run
        for run in read_all(listing, experiment, declarations=declarations)
    }
    guards = []
    diagnostics = []
    expected = np.arange(1, ENDPOINT.updates + 1)
    for arm in runs:
        run = data.get(arm.run.stored_address or arm.run.address)
        finished = arm.run.state == "finished"
        peaks = {}
        failures = []
        pending = []
        for metric, limit in GUARD_LIMITS.items():
            points = run.points(metric, "updates") if run is not None else None
            if points is not None and len(points):
                if not np.isfinite(points.y).all():
                    failures.append(f"{metric}: nonfinite reading")
                    continue
                value = float(points.y.max())
                peaks[metric] = value
                if (
                    value > limit
                    or metric.endswith("selected_abs_max")
                    and value == limit
                ):
                    failures.append(f"{metric}: peak {value:g}, limit {limit:g}")
            if points is None or not np.array_equal(points.x, expected):
                (failures if finished else pending).append(
                    f"{metric}: incomplete u1–u{ENDPOINT.updates} history"
                )
        guards.append(
            TrainingGuards(
                arm.run.line, arm.run.state, peaks, tuple(failures), tuple(pending)
            )
        )

        missing = ["combat/attack/saturated", "combat/block/saturated"]
        all_action = {}
        for metric, aggregate in ((ALL_ACTION_MAX, np.max), (ALL_ACTION_MEAN, np.mean)):
            points = run.points(metric, "updates") if run is not None else None
            if (
                points is None
                or not np.array_equal(points.x, expected)
                or not np.isfinite(points.y).all()
            ):
                missing.append(metric)
            else:
                all_action[metric] = float(aggregate(points.y))
        receipt = {
            metric.removeprefix("execution/"): tuple(
                sorted(
                    {
                        label
                        for block in (run.blocks if run is not None else ())
                        for column in block.header.series
                        if column.name == metric
                        for label in column.labels
                        if label is not None
                    }
                )
            )
            for metric in EXECUTION_METRICS
        }
        missing.extend(
            f"execution/{name}" for name, values in receipt.items() if not values
        )
        unreadable, cutoff = (
            retained_training_counts(run)
            if arm.run.ended and run is not None
            else (None, None)
        )
        if unreadable is None:
            missing.append("unreadable_games")
        if cutoff is None:
            missing.extend(
                ("first_64_decisions", "first_64_overflows", "first_64_dropped_actions")
            )
        file = arm.run.stored.file if arm.run.stored is not None else None
        assert file is not None and file.config_json is not None
        config = Config.model_validate_json(file.config_json)
        diagnostics.append(
            TrainingDiagnostics(
                arm.run.line,
                all_action.get(ALL_ACTION_MAX),
                all_action.get(ALL_ACTION_MEAN),
                unreadable,
                cutoff.decisions if cutoff is not None else None,
                cutoff.overflows if cutoff is not None else None,
                cutoff.dropped_actions if cutoff is not None else None,
                {
                    "backend": config.backend,
                    "device": config.device,
                    "precision": recommended_training_precision(
                        config.device, config.scene
                    ),
                },
                receipt,
                tuple(missing),
            )
        )
    return guards, diagnostics


@dataclass(frozen=True)
class EncoderChoice:
    encoder: str | None
    reasons: tuple[str, ...]


def encoder_choice(scores: Sequence[DealScore]) -> EncoderChoice:
    rate = next((score.rate for score in scores if score.label == "encoder-u300"), None)
    if rate is None:
        return EncoderChoice(None, ("awaiting Torch CPU float32 encoder-u300 grid",))
    if rate.mean >= 0.55 and rate.lower > 0.5:
        return EncoderChoice("transformer", ("u300 score cleared the switch bar",))
    return EncoderChoice("gru", ("u300 score did not clear the switch bar",))


@dataclass(frozen=True)
class WideEncoder:
    state: Literal["pending", "ineligible", "guard failed", "selected"]
    encoder: str | None
    reasons: tuple[str, ...]
    missing_deliveries: tuple[str, ...]


def wide_encoder(
    scores: Sequence[DealScore],
    guards: Sequence[TrainingGuards],
    grid: ComparisonGrid,
    choice: EncoderChoice,
) -> WideEncoder:
    """Release the chosen encoder after all endpoint deliveries and guards pass."""
    by_label = {score.label: score for score in scores}
    missing = []
    for label in grid.required_deliveries:
        scored = by_label.get(label)
        if scored is None:
            missing.append(f"{label}: awaiting u{ENDPOINT.updates} checkpoint pairing")
        elif scored.rate is None:
            missing.append(
                f"{label}: {scored.complete}/{scored.scheduled} admitted deals"
            )
    pending_deliveries = tuple(missing)
    if grid.timing.launch_failed:
        return WideEncoder("ineligible", None, grid.timing.reasons, pending_deliveries)
    failures = tuple(
        f"{guard.line}: {reason}" for guard in guards for reason in guard.failures
    )
    if failures:
        return WideEncoder("guard failed", None, failures, pending_deliveries)
    failed = tuple(
        f"{guard.line}: training failed"
        for guard in guards
        if guard.training_state == "failed"
    )
    if failed:
        return WideEncoder("ineligible", None, failed, pending_deliveries)
    if len(guards) != len(ENCODER_COHORT) or any(
        guard.pending or guard.training_state != "finished" for guard in guards
    ):
        return WideEncoder(
            "pending",
            None,
            ("awaiting complete training guard histories",),
            pending_deliveries,
        )
    if pending_deliveries:
        return WideEncoder(
            "pending",
            None,
            (f"awaiting Torch CPU float32 u{ENDPOINT.updates} grid",),
            pending_deliveries,
        )
    if choice.encoder is None:
        return WideEncoder("pending", None, choice.reasons, ())
    return WideEncoder("selected", choice.encoder, choice.reasons, ())


@dataclass(frozen=True)
class ScoreReadout:
    scores: list[DealScore]
    missing: list[str]
    equal_time: Literal["pending", "ineligible", "eligible"]
    equal_time_reasons: tuple[str, ...]
    launcher_unavailable: str | None
    training_checkpoints: list[ScoredCheckpoint]
    training_guards: list[TrainingGuards]
    training_diagnostics: list[TrainingDiagnostics]
    encoder_choice: EncoderChoice
    encoder_for_wide_run: WideEncoder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read replay-complete Scene deal scores"
    )
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--pace", action="store_true", help="read the four-writer pace probe"
    )
    args = parser.parse_args()
    experiment = "tla_scene_scale"
    listing = RunListing.read(as_storage(args.source), experiments={experiment})
    unavailable = None
    try:
        standings = client.standing(experiment)
    except (LauncherError, subprocess.TimeoutExpired):
        unavailable = "launcher unavailable: placement and terminal cause unavailable"
        standings = ()
    records = read_all(listing, experiment, metrics=frozenset())
    state = state_of(records, experiment, retained=standings)
    if args.pace:
        readout = encoder_pace(state, listing)
        print(TypeAdapter(PaceReadout).dump_json(readout, indent=2).decode())
        return
    grid = comparisons(state, launcher_unavailable=unavailable)
    scores = endpoint_scores(state, listing, grid)
    guards, diagnostics = training_readings(grid.arms, experiment, listing)
    choice = encoder_choice(scores)
    readout = ScoreReadout(
        scores=scores,
        missing=grid.missing,
        equal_time=grid.timing.state,
        equal_time_reasons=grid.timing.reasons,
        launcher_unavailable=unavailable,
        training_checkpoints=[
            ScoredCheckpoint.from_record(saved)
            for arm in grid.arms
            for saved in arm.saved.values()
        ],
        training_guards=guards,
        training_diagnostics=diagnostics,
        encoder_choice=choice,
        encoder_for_wide_run=wide_encoder(scores, guards, grid, choice),
    )
    print(TypeAdapter(ScoreReadout).dump_json(readout, indent=2).decode())


def report() -> Report:
    return Report(
        title="Scaling Scene on TLA",
        summary=(
            "The w160l8 Transformer had a small u300 head-to-head edge and "
            "avoided the GRU's memory spike, but wider models never reached scoring."
        ),
        tier="experiment",
        verdict="promoted",
        tags=("scene", "architecture", "tla", "scaling", "blackwell"),
        revisit=(
            "Benchmark modern encoders at fixed GPU occupancy for equal-time scoring.",
            "Retest width and depth after wide-model parity and native collection are stable.",
        ),
        lead=Curve(
            title="Transformer versus packed GRU at update 300",
            matches=Matches(tag="encoder-u300"),
            caption="The Transformer scored 52.25% across the four seed pairings, with a whole-deal interval touching 50%.",
        ),
        body=markdown_file("reports/tla_scene_scale.md"),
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
