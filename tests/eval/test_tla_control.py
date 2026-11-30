"""Etude resolves the standing trial into the planned deals and verified inputs."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.experiment import Experiment
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Tournament,
    assemble,
)
from etude.eval.tournament import evaluating
from etude.experiment import state_of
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
from etude.report import Include, Matches
from etude.train.read import read_all
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control
from manabot.recipes.tla_trophy_cohort import ControlRun, cohort
from manabot.recipes.tla_trophy_spec import LARGE, MEDIUM, SMALL, Preset
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.fixtures.training_records import recording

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
    pairs = tla_control.time_comparisons(fast.checkpoints, control, ended=True)
    assert pairs[-1] == tla_control.TimePair(
        fast.checkpoints[-1], control.checkpoints[4], endpoint=True
    )
    slow = candidate(control, speed=1 / 1.5)
    pairs = tla_control.time_comparisons(slow.checkpoints, control, ended=True)
    assert pairs[-1] == tla_control.TimePair(
        slow.checkpoints[4], control.checkpoints[6], endpoint=True
    )
    assert len({pair.candidate.key for pair in pairs}) == len(pairs)


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_equal_time_pairs_are_stable_across_running_prefixes(preset: Preset) -> None:
    controls = cohort().controls(preset)
    for source in controls:
        for opponent in controls:
            for speed in (0.4, 0.65, 0.9, 1.0, 1.1, 1.5, 1.8, 2.5):
                records = candidate(source, speed=speed, end=preset.updates).checkpoints
                ended = tla_control.time_comparisons(records, opponent, ended=True)
                assert ended and ended[-1].endpoint
                assert all(not pair.endpoint for pair in ended[:-1])
                assert len({pair.candidate.key for pair in ended}) == len(ended)
                assert len({pair.control.updates for pair in ended}) == len(ended)
                final_pairs = [replace(pair, endpoint=False) for pair in ended]
                prior: list[tla_control.TimePair] = []
                for size in range(1, len(records) + 1):
                    running = tla_control.time_comparisons(
                        records[:size], opponent, ended=False
                    )
                    assert running[: len(prior)] == prior
                    assert running == final_pairs[: len(running)]
                    prior = running


def test_equal_time_waits_for_running_overlap_and_keeps_a_failed_endpoint() -> None:
    control = cohort().medium[0]
    clipped = candidate(control, speed=0.9, end=300)
    running = tla_control.time_comparisons(clipped.checkpoints, control, ended=False)
    failed = tla_control.time_comparisons(clipped.checkpoints, control, ended=True)
    assert all(
        pair.control.training_seconds <= clipped.checkpoints[-1].at["training_seconds"]
        for pair in running
    )
    assert running == failed[:-1]
    assert failed[-1] == tla_control.TimePair(
        clipped.checkpoints[-1], control.checkpoints[6], endpoint=True
    )
    early = candidate(control, speed=3, end=50)
    assert tla_control.time_comparisons(early.checkpoints, control, ended=True) == []
    untimed = clipped.checkpoints[0].model_copy(update={"at": {"updates": 50}})
    assert tla_control.time_comparisons([untimed], control, ended=True) == []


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


def test_trial_seats_all_seeds_and_lowers_verified_control_inputs() -> None:
    first, second = cohort().medium
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = ExperimentState(experiment=EXPERIMENT, runs=runs)
    jobs = tla_control.control_evaluations(state.runs, name=NAME, preset=MEDIUM)
    by_name = {job.name: job for job in jobs}
    assert len(by_name) == len(jobs)
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        extended = len(job.tournament.seatings) > 32
        assert job.require_hours() == (1 if extended else 0.5)
        assert job.max_usd == Decimal("1.30" if extended else "0.65")
    families = {
        family: family_jobs(jobs, family)
        for family in ("equal-updates", "equal-time", "anchors")
    }
    assert len(families["equal-updates"]) == 8
    assert len(families["anchors"]) == 1
    for family, group in families.items():
        first_seat = CheckpointPlayer if family == "equal-time" else CheckpointSlot
        for job in group:
            assert isinstance(job.tournament, Benchmark)
            seatings = job.tournament.seatings
            assert all(isinstance(seat.players[0], first_seat) for seat in seatings)
            assert len({seat.players[1].key for seat in seatings}) == 1
            assert all(
                seat.games == (1 if family == "equal-time" else 3) for seat in seatings
            )
            assert all(seat.seeds == "every" for seat in seatings)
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
    expected_deals = {40901: 7 * 32 + 160, 40902: 7 * 32 + 160, 40903: 4 * 32 + 160}
    deals_by_seed: Counter[tuple[int, str]] = Counter()
    timed_endpoints: Counter[str] = Counter()
    for called in matches:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        assert a.checkpoint.policy is not None and a.checkpoint.policy.seed is not None
        deals_by_seed[a.checkpoint.policy.seed, b.name.rsplit("-u", 1)[0]] += 1
        assert called.tags == (f"{PREFIX}-equal-time",)
        if a.checkpoint.key == third_seed.checkpoints[-1].key:
            timed_endpoints[b.checkpoint.address] += 1
    assert deals_by_seed == {
        (seed, f"{control.experiment}/{control.run}"): deals
        for seed, deals in expected_deals.items()
        for control in (first, second)
    }
    assert timed_endpoints == {
        control.player(250).checkpoint.address: 160 for control in (first, second)
    }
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
    assert {
        job.tournament.seatings[0].players[1].key
        for job in family_jobs(jobs, "equal-time")
        if isinstance(job.tournament, Benchmark) and len(job.tournament.seatings) == 160
    } == {opponent.player(350).key for opponent in cohort().medium}


def test_terminal_time_pairs_extend_the_running_tournaments() -> None:
    runs = tuple(candidate(control, state="running") for control in cohort().medium)
    running = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(runs, name=NAME, preset=MEDIUM),
            "equal-time",
        )
    }
    finished = tuple(replace(run, state="finished") for run in runs)
    final = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(finished, name=NAME, preset=MEDIUM),
            "equal-time",
        )
    }
    assert running.keys() <= final.keys()
    extended = 0
    for name, old in running.items():
        new = assemble([old.recorded(), final[name].recorded()]).schedule()
        keys = {called.match.key for called in new}
        assert {
            called.match.key for called in assemble([old.recorded()]).schedule()
        } <= keys
        assert len(keys) in (32, 160)
        extended += len(keys) == 160
    assert extended > 0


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
    monkeypatch.setattr(tla_trial_template, "PRESET", preset)

    controls = cohort().controls(preset)
    first_update = 2 * preset.checkpoint_every
    for control in controls:
        run = candidate(control, end=preset.updates)
        with recording(
            experiment=EXPERIMENT,
            run=run.name,
            job=NAME,
            seed=control.seed,
            clocks=("updates", "training_seconds"),
            directory=directory,
            strict=True,
        ) as training:
            for checkpoint in run.checkpoints:
                if checkpoint.at["updates"] in (first_update, preset.updates):
                    training.checkpoint(checkpoint.artifact, checkpoint.at)

    state = state_of(read_all(directory, EXPERIMENT), EXPERIMENT, retained=())
    runs = state.runs
    jobs = tla_trial_template.eval_jobs(state)
    checkpoints = {c.key: c for run in runs for c in run.checkpoints}
    expected_coverage: Counter[tuple[str, int, str]] = Counter()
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
                learner, opponent = match.players
                assert isinstance(learner, CheckpointPlayer)
                checkpoint = checkpoints[learner.checkpoint.key]
                expected_coverage[checkpoint.run, checkpoint.ordinal, job.name] += 1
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

    page = build(
        directory,
        Experiment(
            name=EXPERIMENT,
            eval=tla_trial_template.eval_jobs,
            file=Path(tla_trial_template.__file__),
            report=tla_trial_template.report,
        ),
    )
    # The compiler offers each tournament and its family tag, the fixed
    # deal names, and a handful of panel unions and global choices.
    assert len(page.selections) <= 2 * len(jobs) + 2 * tla_control.ENDPOINT_DEALS + 5
    assert not page.notes
    assert {
        (player.run, player.ordinal) for player in page.players if player.placed
    } == {(checkpoint.run, checkpoint.ordinal) for checkpoint in checkpoints.values()}
    assert {
        (coverage.run, coverage.ordinal, coverage.tournament): coverage.played
        for coverage in page.coverage
    } == expected_coverage
    assert all(not entry.unplayed and not entry.failed for entry in page.coverage)
    for panel_index in (1, 2):
        selection = page.panel_selections[panel_index].selection
        assert selection is not None and page.drawn[selection].seated
        points = {
            (point.line, point.at["updates"]): point.value
            for point in page.points
            if point.selection == selection and point.commit is None and not point.split
        }
        expected = {
            (run.line, checkpoint.at["updates"]): 0.7 if preset == MEDIUM else 0.6
            for run in runs
            for checkpoint in run.checkpoints
        }
        assert points == pytest.approx(expected)

    anchor_selection = page.panel_selections[3].selection
    assert anchor_selection is not None and not page.drawn[anchor_selection].seated
    anchor = next(
        index
        for index, player in enumerate(page.players)
        if player.name == cohort().teacher.name
    )
    assert not page.players[anchor].placed
    assert {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == anchor_selection
        and cell.opponent == anchor
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == pytest.approx({(run.line, preset.updates): 0.6 for run in runs})


def test_empty_trial_and_unsupported_declarations() -> None:
    assert tla_control.control_evaluations([], name=NAME, preset=MEDIUM) == []
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations([], name=NAME, preset=SMALL)
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations([], name=NAME, preset=MEDIUM, version="tla-v0")
