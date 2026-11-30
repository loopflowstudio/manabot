"""Etude resolves the standing trial into the planned deals and verified inputs."""

from collections import Counter
from dataclasses import replace

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.eval.records import Benchmark, CheckpointPlayer, Code, Tournament, assemble
from etude.jobs import (
    Checkpoints,
    EvalJob,
    ExperimentState,
    RunState,
    TrainingRunSummary,
    evaluation_group,
)
from etude.records import ArtifactRef
from etude.report import Include, Matches
import pytest

from manabot.eval import tla_control
from manabot.recipes.tla_trophy import MEDIUM, SMALL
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


def test_trial_seats_both_seeds_and_lowers_verified_control_inputs() -> None:
    first, second = cohort().medium
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = ExperimentState(experiment=EXPERIMENT, runs=runs)
    jobs = {
        job.name: job
        for job in tla_control.control_evaluations(state.runs, name=NAME, preset=MEDIUM)
    }
    assert set(jobs) == {
        f"{PREFIX}-{family}"
        for family in (
            "heuristic",
            "heuristic-endpoint",
            "equal-updates",
            "equal-time",
            "anchors",
        )
    }

    for suffix, deals in (("heuristic", 32), ("heuristic-endpoint", 128)):
        job = jobs[f"{PREFIX}-{suffix}"]
        matches = schedule(job, state).schedule()
        assert Counter(c.checkpoint for c in matches) == dict.fromkeys(
            (c.key for c in job.checkpoints), deals
        )
        for called in matches:
            opponent = called.match.players[1]
            assert isinstance(opponent, Code)
            assert opponent.config["version"] == HEURISTIC_VERSION
            assert called.tags == (f"{PREFIX}-heuristic",)

    updates_job = jobs[f"{PREFIX}-equal-updates"]
    updates = schedule(updates_job, state).schedule()
    counts: Counter[tuple[str, int, str]] = Counter()
    for called in updates:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        update = int(a.checkpoint.at["updates"])
        assert update == b.checkpoint.at["updates"]
        assert called.tags[0] == f"{PREFIX}-equal-updates"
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

    time_job = jobs[f"{PREFIX}-equal-time"]
    matches = schedule(time_job, state).schedule()
    timed_endpoints = Counter()
    for called in matches:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        assert called.tags == (
            f"{PREFIX}-equal-time",
            f"candidate-u{int(a.checkpoint.at['updates'])}",
            f"control-u{int(b.checkpoint.at['updates'])}",
            f"candidate-seconds-{a.checkpoint.at['training_seconds']}",
            f"control-seconds-{b.checkpoint.at['training_seconds']}",
        )
        if a.checkpoint.key == third_seed.checkpoints[-1].key:
            timed_endpoints[b.checkpoint.address] += 1
    assert timed_endpoints == {first.player(250).checkpoint.address: 160}
    assert len({called.match.key for called in matches}) == len(matches)

    anchor_job = jobs[f"{PREFIX}-anchors"]
    anchors = schedule(anchor_job, state).schedule()
    assert len(anchors) == 3 * 32
    assert all(c.match.players[1] == cohort().teacher for c in anchors)

    # Lower the real job using Etude's worker format. Pins arrive as verified
    # inputs and the callback has its canonical importable path.
    plain = time_job.lower(state, lines=state.lines)
    (recorded,) = evaluation_group(plain).evaluations
    assert recorded.play.module == "manabot.eval.tla_control"
    assert all(item.uri and item.sha256 and item.size_bytes for item in plain.inputs)
    for control in (first, second):
        ref = control.player(200).checkpoint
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
    by_name = {job.name: job for job in jobs}
    assert f"{PREFIX}-anchors" not in by_name
    assert f"{PREFIX}-heuristic-endpoint" not in by_name
    time_job = by_name[f"{PREFIX}-equal-time"]
    assert isinstance(time_job.tournament, Benchmark)
    assert (
        sum("control-u350" in seating.tags for seating in time_job.tournament.seatings)
        == 160
    )


def test_report_selects_family_tags_and_only_compatible_heuristic_overlays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = tla_control.control_report(NAME, MEDIUM)
    assert report.include == (
        Include(experiment="tla_learning_utilization", jobs=("control",)),
    )
    assert [panel.matches for panel in report.evals] == [
        (Matches(tag=f"{PREFIX}-heuristic"),),
        Matches(tag=f"{PREFIX}-equal-updates"),
        Matches(tag=f"{PREFIX}-equal-time"),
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


def test_empty_trial_and_unsupported_declarations() -> None:
    assert tla_control.control_evaluations([], name=NAME, preset=MEDIUM) == []
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations([], name=NAME, preset=SMALL)
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations([], name=NAME, preset=MEDIUM, version="tla-v0")
