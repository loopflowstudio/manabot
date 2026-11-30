"""Etude resolves the standing trial into the planned deals and verified inputs."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.experiment import Experiment
from etude.eval.records import Benchmark, CheckpointPlayer, Code, Tournament, assemble
from etude.eval.tournament import evaluating
from etude.jobs import (
    Checkpoints,
    EvalJob,
    ExperimentState,
    RunState,
    TrainingRunSummary,
    evaluation_group,
)
from etude.page import build
from etude.records import ArtifactRef
from etude.report import Include, Matches, Report
import pytest

from manabot.eval import tla_control
from manabot.recipes.tla_trophy import LARGE, MEDIUM, SMALL, Preset
from manabot.recipes.tla_trophy_cohort import ControlRun, cohort
from manabot.sim.heuristic import HEURISTIC_VERSION

EXPERIMENT = "tla_trial_template"
NAME = "epochs-2"
PREFIX = "tla-v1-epochs-2"


def candidate(
    control: ControlRun,
    *,
    speed: float = 1.0,
    end: int = 400,
    seed: int | None = None,
    state: RunState = "finished",
) -> TrainingRunSummary:
    seed = control.seed if seed is None else seed
    name = f"{NAME}@{seed}"
    return TrainingRunSummary(
        name=name,
        line=name,
        job=NAME,
        launch=NAME,
        experiment=EXPERIMENT,
        seed=seed,
        state=state,
        checkpoints=Checkpoints(
            CheckpointRecord(
                run=name,
                line=name,
                experiment=EXPERIMENT,
                policy=PolicyKey(experiment=EXPERIMENT, job=NAME, seed=seed),
                ordinal=ordinal,
                artifact=ArtifactRef(
                    uri=f"r2://manabot/jobs/{EXPERIMENT}/{name}/out/policies/u{pin.updates}.safetensors",
                    sha256="1" * 64,
                    size_bytes=640,
                ),
                at={
                    "updates": float(pin.updates),
                    "training_seconds": pin.training_seconds / speed,
                },
            )
            for ordinal, pin in enumerate(control.checkpoints, start=2)
            if pin.updates <= end
        ),
    )


def test_equal_time_pairs_follow_the_overlap_in_both_directions() -> None:
    control = cohort().medium[0]
    fast = candidate(control, speed=1.8)
    pairs = tla_control.equal_time_pairs(fast.checkpoints, control, ended=True)
    endpoint, opponent = pairs[-1]
    assert endpoint.at["updates"] == 400
    assert opponent.updates == 250
    assert all(pin.updates < 400 for _, pin in pairs)
    slow = candidate(control, speed=1 / 1.5)
    endpoint, opponent = tla_control.equal_time_pairs(
        slow.checkpoints, control, ended=True
    )[-1]
    assert (endpoint.at["updates"], opponent.updates) == (250, 400)


def test_equal_time_waits_for_running_overlap_and_keeps_a_failed_endpoint() -> None:
    control = cohort().medium[0]
    clipped = candidate(control, speed=0.9, end=300)
    running = tla_control.equal_time_pairs(clipped.checkpoints, control, ended=False)
    failed = tla_control.equal_time_pairs(clipped.checkpoints, control, ended=True)
    assert all(
        pin.training_seconds <= clipped.checkpoints[-1].at["training_seconds"]
        for _, pin in running
    )
    assert running == failed[:-1]
    endpoint, opponent = failed[-1]
    assert (endpoint.at["updates"], opponent.updates) == (300, 350)
    early = candidate(control, speed=3, end=50)
    assert tla_control.equal_time_pairs(early.checkpoints, control, ended=True) == []
    untimed = clipped.checkpoints[0].model_copy(update={"at": {"updates": 50}})
    assert tla_control.equal_time_pairs([untimed], control, ended=True) == []


def schedule(job: EvalJob, state: ExperimentState) -> Tournament:
    resolved, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=EXPERIMENT
    )
    assert not gaps
    return resolved


def family_jobs(jobs: list[EvalJob], family: str) -> list[EvalJob]:
    tag = f"{PREFIX}-{family}"
    return [
        job
        for job in jobs
        if isinstance(job.tournament, Benchmark)
        and job.tournament.seatings[0].tags == (tag,)
    ]


def test_trial_seats_both_seeds_and_lowers_verified_control_inputs() -> None:
    first, second = cohort().medium
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = ExperimentState(experiment=EXPERIMENT, runs=runs)
    jobs = tla_control.control_evaluations(state.runs, name=NAME, preset=MEDIUM)
    by_name = {job.name: job for job in jobs}
    assert len(by_name) == len(jobs)
    families = {
        family: family_jobs(jobs, family)
        for family in ("equal-updates", "equal-time", "anchors")
    }
    for family, group in families.items():
        assert sum(job.require_hours() for job in group) == pytest.approx(3)
        assert sum(job.max_usd for job in group if job.max_usd is not None) == Decimal(
            "3.90"
        )
        for job in group:
            assert isinstance(job.tournament, Benchmark)
            seatings = job.tournament.seatings
            assert len({seat.players[0].key for seat in seatings}) == 1
            assert len({seat.players[1].key for seat in seatings}) == 1
            assert [seat.name for seat in seatings] == [
                f"{PREFIX}-{family}-deal-{i}" for i in range(1, len(seatings) + 1)
            ]

    for suffix, deals in (("heuristic", 32), ("heuristic-endpoint", 128)):
        job = by_name[f"{PREFIX}-{suffix}"]
        matches = schedule(job, state).schedule()
        assert Counter(c.checkpoint for c in matches) == dict.fromkeys(
            (c.key for c in job.checkpoints), deals
        )
        for called in matches:
            opponent = called.match.players[1]
            assert isinstance(opponent, Code)
            assert opponent.config["version"] == HEURISTIC_VERSION
            assert called.tags == (f"{PREFIX}-heuristic",)

    updates = [
        match
        for job in families["equal-updates"]
        for match in schedule(job, state).schedule()
    ]
    counts: Counter[tuple[str, int, str]] = Counter()
    for called in updates:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        update = int(a.checkpoint.at["updates"])
        assert not b.checkpoint.at
        assert called.tags == (f"{PREFIX}-equal-updates",)
        assert called.match.index == 0
        counts[a.checkpoint.key, update, b.checkpoint.key] += 1
    assert counts == {
        (checkpoint.key, update, control.player(update).checkpoint.key): 160
        if update == 400
        else 32
        for run in runs
        for checkpoint in run.checkpoints
        if (update := int(checkpoint.at["updates"])) in (100, 200, 300, 400)
        for control in (first, second)
    }

    matches = [
        match
        for job in families["equal-time"]
        for match in schedule(job, state).schedule()
    ]
    timed_endpoints = Counter()
    for called in matches:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        assert called.tags == (f"{PREFIX}-equal-time",)
        if a.checkpoint.key == third_seed.checkpoints[-1].key:
            timed_endpoints[b.checkpoint.address] += 1
    assert timed_endpoints == {first.player(250).checkpoint.address: 160}
    assert len({called.match.key for called in matches}) == len(matches)

    anchors = [
        match
        for job in families["anchors"]
        for match in schedule(job, state).schedule()
    ]
    assert len(anchors) == 3 * 32
    assert all(c.match.players[1] == cohort().teacher for c in anchors)

    # Lower the real job using Etude's worker format. Pins arrive as verified
    # inputs and the callback has its canonical importable path.
    for control in (first, second):
        opponent = control.player(200)
        (time_job,) = (
            job
            for job in families["equal-time"]
            if isinstance(job.tournament, Benchmark)
            and job.tournament.seatings[0].players[1] == opponent
            and f"{NAME}@{control.seed}-" in job.name
        )
        plain = time_job.lower(state, lines=state.lines)
        (recorded,) = evaluation_group(plain).evaluations
        assert recorded.play.module == "manabot.eval.tla_control"
        assert all(
            item.uri and item.sha256 and item.size_bytes for item in plain.inputs
        )
        ref = opponent.checkpoint
        assert any(
            item.uri == ref.address
            and item.sha256 == ref.artifact.sha256
            and item.size_bytes == ref.artifact.size_bytes
            for item in plain.inputs
        )


def test_failed_run_densifies_only_its_overlapping_endpoint() -> None:
    control = cohort().medium[0]
    run = candidate(control, speed=0.9, end=300, state="failed")
    jobs = tla_control.control_evaluations([run], name=NAME, preset=MEDIUM)
    assert not family_jobs(jobs, "anchors")
    assert f"{PREFIX}-heuristic-endpoint" not in {job.name for job in jobs}
    (endpoint,) = (
        job.tournament
        for job in family_jobs(jobs, "equal-time")
        if isinstance(job.tournament, Benchmark) and len(job.tournament.seatings) == 160
    )
    assert endpoint.seatings[0].players[1] == control.player(350)


def test_report_selects_family_tags_and_only_compatible_heuristic_overlays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = tla_control.control_report(NAME, MEDIUM)
    assert report.include == (
        Include(experiment="tla_learning_utilization", jobs=("control",)),
    )
    assert [panel.matches for panel in report.evals] == [
        (Matches(tag=f"{PREFIX}-heuristic"),),
        tuple(
            Matches(seating=f"{PREFIX}-equal-updates-deal-{i}") for i in range(1, 161)
        ),
        tuple(Matches(seating=f"{PREFIX}-equal-time-deal-{i}") for i in range(1, 161)),
        Matches(tag=f"{PREFIX}-anchors"),
    ]
    compatible = replace(cohort(), heuristic_version=HEURISTIC_VERSION)
    monkeypatch.setattr(tla_control, "cohort", lambda version: compatible)
    report = tla_control.control_report(NAME, MEDIUM)
    assert report.include == (
        Include(
            experiment="tla_learning_utilization",
            jobs=("control",),
            tournaments=compatible.heuristic_tournaments[0].tournaments,
        ),
    )
    assert Matches(tournament="tla-util-held-out-32-control") in report.evals[0].matches


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_page_pools_paired_controls_and_places_only_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: Preset
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    directory = tmp_path / "runs"
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    monkeypatch.setattr(tla_control, "DEALS", 2)
    monkeypatch.setattr(tla_control, "ENDPOINT_DEALS", 4)

    controls = cohort().controls(preset)
    first_update = 2 * preset.checkpoint_every
    runs = tuple(
        candidate(
            replace(
                control,
                checkpoints=tuple(
                    pin
                    for pin in control.checkpoints
                    if pin.updates in (first_update, preset.updates)
                ),
            ),
            end=preset.updates,
        )
        for control in controls
    )
    state = ExperimentState(experiment=EXPERIMENT, runs=runs)
    jobs = tla_control.control_evaluations(runs, name=NAME, preset=preset)
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        with evaluating(
            job.tournament,
            experiment=EXPERIMENT,
            checkpoints=tuple(c.ref for c in job.checkpoints),
            lines=state.lines,
            matches=[called.match for called in schedule(job, state).schedule()],
            directory=directory,
        ) as active:
            for match in active.matches:
                opponent = match.players[1]
                value = 0.6 if "@40902-" in opponent.name else 0.8
                active.store(
                    match,
                    {
                        "plays": [
                            {"seat": 0, "score": value},
                            {"seat": 1, "score": 1 - value},
                        ]
                    },
                )

    def report() -> Report:
        return tla_control.control_report(NAME, preset)

    page = build(
        directory,
        Experiment(name=EXPERIMENT, eval=None, file=Path(__file__), report=report),
    )
    # The compiler offers each tournament and its family tag, the fixed
    # deal names, and a handful of panel unions and global choices.
    assert len(page.selections) <= 2 * len(jobs) + 2 * tla_control.ENDPOINT_DEALS + 5
    assert all(
        player.line in {run.line for run in runs}
        and player.at["updates"] <= preset.updates
        for player in page.players
        if player.placed
    )
    for panel_index in (1, 2):
        selection = page.panel_selections[panel_index].selection
        assert selection is not None and page.drawn[selection].seated
        points = {
            (point.line, point.at["updates"]): point.value
            for point in page.points
            if point.selection == selection and point.commit is None and not point.split
        }
        expected = {
            (run.line, checkpoint.at["updates"]): (
                (0.7 if preset == MEDIUM else 0.6)
                if panel_index == 1
                else (0.8 if run.seed == 40901 else 0.6)
            )
            for run in runs
            for checkpoint in run.checkpoints
        }
        assert points == pytest.approx(expected)

    anchor_selection = page.panel_selections[3].selection
    assert anchor_selection is not None and not page.drawn[anchor_selection].seated
    assert not next(
        player for player in page.players if player.name == cohort().teacher.name
    ).placed


def test_empty_trial_and_unsupported_declarations() -> None:
    assert tla_control.control_evaluations([], name=NAME, preset=MEDIUM) == []
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations([], name=NAME, preset=SMALL)
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations([], name=NAME, preset=MEDIUM, version="tla-v0")
