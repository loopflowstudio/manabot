"""Etude training records and schedules for standing TLA trials."""

from dataclasses import replace
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.eval.records import (
    Benchmark,
    Scheduled,
    assemble,
)
from etude.experiment import state_of
from etude.jobs import (
    Checkpoints,
    EvalJob,
    ExperimentState,
    RunState,
    TrainingJob,
    TrainingRunSummary,
)
from etude.records import ArtifactRef, Continuation, RunRecord
from etude.train.read import RunData, read_all
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import (
    COHORTS,
    MEDIUM,
    Cohort,
    ControlRun,
    Preset,
    cohort,
)
from tests.fixtures.training_records import recording

EXPERIMENT = "tla_trial_template"
NAME = "epochs-2"
LARGE_NAME = "epochs-2-large"
COMPARISON = "tla-v2"
PREFIX = f"{COMPARISON}-medium-{NAME}"
MEDIUM_400 = replace(MEDIUM, updates=400, checkpoint_every=50)


def trial_training(
    preset: Preset = MEDIUM, *, name: str = NAME, seeds: tuple[int, ...] | None = None
) -> TrainingJob[tla_trial_template.Config]:
    return tla_trophy.training_job(
        name,
        preset=preset,
        train=tla_trial_template.train,
        config=tla_trophy.preset_config(preset, tla_trial_template.Config),
        smoke=tla_trophy.smoke_config(tla_trial_template.Config),
        seeds=seeds,
    )


def candidate(
    control: ControlRun,
    *,
    speed: float = 1.0,
    end: int | None = None,
    preset: Preset | None = None,
    seed: int | None = None,
    state: RunState = "finished",
    job: str = NAME,
    experiment: str = EXPERIMENT,
) -> TrainingRunSummary:
    if preset is not None:
        control = control_on_grid(control, preset)
    seed = control.seed if seed is None else seed
    name = f"{job}@{seed}"
    return TrainingRunSummary(
        name=name,
        line=name,
        job=job,
        launch=job,
        experiment=experiment,
        seed=seed,
        state=state,
        checkpoints=Checkpoints(
            CheckpointRecord(
                run=name,
                line=name,
                experiment=experiment,
                policy=PolicyKey(experiment=experiment, job=job, seed=seed),
                ordinal=ordinal,
                artifact=ArtifactRef(
                    uri=f"r2://manabot/jobs/{experiment}/{name}/out/policies/u{pin.updates}.safetensors",
                    sha256="1" * 64,
                    size_bytes=640,
                ),
                at={
                    "updates": float(pin.updates),
                    "training_seconds": pin.training_seconds / speed,
                },
            )
            for ordinal, pin in enumerate(control.checkpoints, start=2)
            if end is None or pin.updates <= end
        ),
    )


def control_on_grid(control: ControlRun, preset: Preset) -> ControlRun:
    """Keep shared times and extrapolate the synthetic line past the last pin."""
    pins = {pin.updates: pin for pin in control.checkpoints}
    last = control.checkpoints[-1]
    seconds_per_update = last.training_seconds / last.updates
    return replace(
        control,
        checkpoints=tuple(
            pins[update]
            if update in pins
            else replace(
                last, updates=update, training_seconds=update * seconds_per_update
            )
            for update in preset.checkpoint_updates
        ),
    )


def trial_cohort(
    version: str, preset: Preset, monkeypatch: pytest.MonkeyPatch
) -> Cohort:
    """Use archived pins or register synthetic controls covering the whole preset."""
    if version != "full-grid":
        return cohort(version)
    retained = cohort(COMPARISON)
    controls = tuple(control_on_grid(run, preset) for run in retained.controls(preset))
    selected = replace(retained, version=version, **{preset.name: controls})
    monkeypatch.setitem(COHORTS, version, selected)
    return selected


def trial_state(*runs: TrainingRunSummary, preset: Preset = MEDIUM) -> ExperimentState:
    config = tla_trophy.preset_config(
        preset, tla_trial_template.Config
    ).model_dump_json()
    return ExperimentState(
        experiment=EXPERIMENT,
        runs=tuple(
            replace(
                run,
                stored=RunData(
                    experiment=run.experiment,
                    name=run.name,
                    file=RunRecord(
                        id=f"{run.experiment}/{run.name}",
                        experiment=run.experiment,
                        job_name=run.launch,
                        seed=run.seed,
                        config=config,
                    ),
                    checkpoints=run.checkpoints,
                    outcome=None,
                    writers=(),
                ),
            )
            if run.state != "queued"
            else run
            for run in runs
        ),
    )


def record_candidate(
    directory: Path,
    run: TrainingRunSummary,
    preset: Preset,
    updates: tuple[int, ...],
    *,
    config: tla_trial_template.Config | None = None,
    continues: Continuation | None = None,
) -> None:
    with recording(
        experiment=run.experiment,
        run=run.name,
        job=run.launch,
        seed=run.seed,
        config=config
        if config is not None
        else tla_trophy.preset_config(preset, tla_trial_template.Config),
        clocks=("updates", "training_seconds"),
        continues=continues,
        directory=directory,
        strict=True,
    ) as training:
        for checkpoint in run.checkpoints:
            if checkpoint.at["updates"] in updates:
                training.checkpoint(checkpoint.artifact, checkpoint.at)


def schedule(job: EvalJob, state: ExperimentState) -> list[Scheduled]:
    resolved, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=state.experiment
    )
    assert not gaps
    return resolved.schedule()


def family_jobs(
    jobs: list[EvalJob], family: str, *, prefix: str = PREFIX
) -> list[EvalJob]:
    tag = f"{prefix}-{family}"
    return [
        job
        for job in jobs
        if isinstance(job.tournament, Benchmark)
        and job.tournament.seatings[0].tags == (tag,)
    ]


@pytest.fixture(name="trial_records")
def trial_records_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    directory = tmp_path / "runs"
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    monkeypatch.setattr(tla_control, "DEALS", 2)
    monkeypatch.setattr(tla_control, "ENDPOINT_DEALS", 4)
    return directory


def recorded_state(directory: Path, experiment: str = EXPERIMENT) -> ExperimentState:
    return state_of(read_all(directory, experiment), experiment, retained=())
