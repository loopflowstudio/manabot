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
from etude.records import ArtifactRef, Continuation
from etude.report import Include, Matches
from etude.train.read import read_all
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control
from manabot.recipes import tla_trophy, tla_trophy_cohort, tla_trophy_pools
from manabot.recipes.tla_trophy_cohort import (
    LARGE,
    MEDIUM,
    SMALL,
    ControlRun,
    Preset,
    cohort,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.fixtures.training_records import recording

EXPERIMENT = "tla_trial_template"
NAME = "epochs-2"
PREFIX = "tla-v1-medium-epochs-2"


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


def trial_state(*runs: TrainingRunSummary) -> ExperimentState:
    return ExperimentState(experiment=EXPERIMENT, runs=runs)


def record_candidate(
    directory: Path,
    run: TrainingRunSummary,
    preset: Preset,
    updates: tuple[int, ...],
    *,
    resume: bool = False,
    continues: Continuation | None = None,
) -> None:
    with recording(
        experiment=EXPERIMENT,
        run=run.name,
        job=NAME,
        seed=run.seed,
        config=tla_trophy.preset_config(preset, tla_trial_template.Config),
        clocks=("updates", "training_seconds"),
        continues=continues,
        directory=directory,
        strict=True,
        resume=resume,
    ) as training:
        for checkpoint in run.checkpoints:
            if checkpoint.at["updates"] in updates:
                training.checkpoint(checkpoint.artifact, checkpoint.at)


@pytest.mark.parametrize(
    ("speed", "endpoint_update", "control_updates"),
    [(0.95, 350, (350, 400)), (0.98, 400, (400, 400)), (1.5, 400, (250, 300))],
)
def test_equal_time_has_one_endpoint_for_the_cohort(
    speed: float, endpoint_update: int, control_updates: tuple[int, ...]
) -> None:
    controls = cohort().medium
    run = candidate(controls[0], speed=speed)
    comparisons = tla_control.time_comparisons(run.checkpoints, controls, ended=True)
    (endpoint,) = (pair for pair in comparisons if pair.endpoint)
    assert comparisons[-1] == endpoint
    assert endpoint.candidate.at["updates"] == endpoint_update
    assert tuple(pin.updates for pin in endpoint.pins) == control_updates


def test_equal_time_requires_every_control_and_a_timed_checkpoint() -> None:
    first, second = cohort().medium
    early = candidate(first, speed=3, end=50)
    assert (
        tla_control.time_comparisons(early.checkpoints, (first, second), ended=True)
        == []
    )
    run = candidate(first, end=50)
    late = replace(second, checkpoints=second.checkpoints[1:])
    assert tla_control.time_comparisons(run.checkpoints, (first,), ended=True)
    assert (
        tla_control.time_comparisons(run.checkpoints, (first, late), ended=True) == []
    )
    untimed = run.checkpoints[0].model_copy(update={"at": {"updates": 50}})
    assert tla_control.time_comparisons([untimed], (first, second), ended=True) == []


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_equal_time_pairs_are_stable_across_running_prefixes(preset: Preset) -> None:
    controls = cohort().controls(preset)
    overlap_end = sum(
        control.checkpoints[-1].training_seconds for control in controls
    ) / len(controls)
    for source in controls:
        for percent in range(40, 251, 5):
            records = candidate(
                source, speed=percent / 100, end=preset.updates
            ).checkpoints
            ended = tla_control.time_comparisons(records, controls, ended=True)
            (endpoint,) = (pair for pair in ended if pair.endpoint)
            assert ended[-1] == endpoint
            overlap = min(records[-1].at["training_seconds"], overlap_end)
            assert endpoint == min(
                ended,
                key=lambda pair: abs(pair.candidate.at["training_seconds"] - overlap),
            )
            assert len({pair.candidate.key for pair in ended}) == len(ended)
            for pair in ended:
                seconds = pair.candidate.at["training_seconds"]
                for pin, control in zip(pair.pins, controls, strict=True):
                    assert pin == min(
                        control.checkpoints,
                        key=lambda pin: abs(pin.training_seconds - seconds),
                    )
                    assert abs(seconds - pin.training_seconds) <= 0.15 * max(
                        seconds, pin.training_seconds
                    )
            final_pairs = [replace(pair, endpoint=False) for pair in ended]
            for size in range(1, len(records) + 1):
                running = tla_control.time_comparisons(
                    records[:size], controls, ended=False
                )
                assert running == [
                    pair
                    for pair in final_pairs
                    if pair.candidate.at["updates"] <= records[size - 1].at["updates"]
                ]


@pytest.mark.parametrize(("speed", "total_caps"), [(1.0, "23.55"), (1.5, "24.20")])
def test_medium_trial_budget_and_fanout(speed: float, total_caps: str) -> None:
    first, second = cohort().medium
    runs = (candidate(first, speed=speed), candidate(second, speed=speed))
    jobs = tla_control.control_evaluations(trial_state(*runs), name=NAME, preset=MEDIUM)
    assert len(jobs) == 21
    training = tla_trial_template.training_jobs()[0]
    assert training.max_usd is not None
    assert sum(job.max_usd for job in jobs) + len(runs) * training.max_usd == Decimal(
        total_caps
    )

    third_seed = candidate(first, speed=speed, seed=40903)
    with_third_seed = tla_control.control_evaluations(
        trial_state(*runs, third_seed), name=NAME, preset=MEDIUM
    )
    assert {job.name for job in with_third_seed} == {job.name for job in jobs}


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


def test_promotion_preserves_the_evaluation_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = candidate(cohort().medium[0])

    def environment_files() -> str:
        first = tla_control.control_evaluations(
            trial_state(run), name=NAME, preset=MEDIUM
        )[0]
        assert isinstance(first.tournament, Benchmark)
        return first.tournament.environment.files

    original = environment_files()
    read_bytes = Path.read_bytes
    cohort_source = Path(tla_trophy_cohort.__file__)
    pools_source = Path(tla_trophy_pools.__file__)
    changed_source = {cohort_source}

    def changed_bytes(path: Path) -> bytes:
        original = read_bytes(path)
        return original + b"\n# Edited source\n" if path in changed_source else original

    monkeypatch.setattr(Path, "read_bytes", changed_bytes)
    assert environment_files() == original
    changed_source.add(pools_source)
    assert environment_files() != original


def test_equal_time_claims_shared_matches_before_equal_updates() -> None:
    runs = tuple(candidate(control) for control in cohort().medium)
    state = trial_state(*runs)
    jobs = tla_control.control_evaluations(state, name=NAME, preset=MEDIUM)
    time_jobs = family_jobs(jobs, "equal-time")
    update_jobs = family_jobs(jobs, "equal-updates")
    assert jobs.index(time_jobs[-1]) < jobs.index(update_jobs[0])
    time_matches, update_matches = (
        {
            called.match.key
            for job in family
            for called in schedule(job, state).schedule()
        }
        for family in (time_jobs, update_jobs)
    )
    assert time_matches == update_matches


def test_continued_trial_tournament_names_and_tags_are_disjoint() -> None:
    source = cohort().large[0]
    medium = tla_control.control_evaluations(
        trial_state(candidate(source)), name=NAME, preset=MEDIUM
    )
    large = tla_control.control_evaluations(
        trial_state(candidate(source, end=LARGE.updates)), name=NAME, preset=LARGE
    )
    assert {job.name for job in medium}.isdisjoint(job.name for job in large)
    for preset, jobs in ((MEDIUM, medium), (LARGE, large)):
        prefix = f"tla-v1-{preset.name}-{NAME}"
        assert {
            tag
            for job in jobs
            if isinstance(job.tournament, Benchmark)
            for tag in job.tournament.seatings[0].tags
        } == {
            f"{prefix}-{family}"
            for family in ("heuristic", "equal-updates", "equal-time", "anchors")
        }
        report = tla_control.control_report(NAME, preset)
        for curve, family in zip(
            report.evals[1:3], ("equal-updates", "equal-time"), strict=True
        ):
            assert curve.matches == tuple(
                Matches(seating=f"{prefix}-{family}-deal-{i}") for i in range(1, 161)
            )


def test_continuation_schedules_full_deals_for_the_extended_seed() -> None:
    source = cohort().large[0]
    continued = replace(
        source,
        checkpoints=tuple(
            checkpoint
            for pin in source.checkpoints
            for checkpoint in (
                replace(
                    pin,
                    updates=pin.updates - 50,
                    training_seconds=pin.training_seconds - 3500,
                ),
                pin,
            )
        ),
    )
    unextended = candidate(continued, end=MEDIUM.updates, seed=40901)
    assert (
        tla_control.control_evaluations(
            trial_state(unextended), name=NAME, preset=LARGE
        )
        == []
    )

    prefix = f"tla-v1-large-{NAME}"
    running = candidate(continued, end=450, state="running")
    jobs = tla_control.control_evaluations(
        trial_state(unextended, running), name=NAME, preset=LARGE
    )
    assert [c.at["updates"] for c in jobs[0].checkpoints] == [100, 200, 300, 400]
    assert not any(job.name.endswith("-endpoint") for job in jobs)

    failed = candidate(continued, end=1400, state="failed")
    failed_state = trial_state(unextended, failed)
    failed_jobs = tla_control.control_evaluations(failed_state, name=NAME, preset=LARGE)
    assert [c.at["updates"] for c in failed_jobs[0].checkpoints] == list(
        range(100, 1401, 100)
    )
    (endpoint,) = (job for job in failed_jobs if job.name.endswith("-endpoint"))
    assert endpoint.name.startswith(f"{prefix}-equal-time-")
    assert tuple(endpoint.checkpoints) == (failed.checkpoints[-1],)
    assert len(schedule(endpoint, failed_state).schedule()) == 128

    extended = candidate(continued, end=LARGE.updates)
    other = TrainingRunSummary.queued("other@40903", EXPERIMENT, "other", 40903)
    state = trial_state(unextended, extended, other)
    jobs = tla_control.control_evaluations(state, name=NAME, preset=LARGE)
    assert len(jobs) == 24
    assert {c.run for job in jobs for c in job.checkpoints} == {extended.name}
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        assert Counter(c.checkpoint for c in schedule(job, state).schedule()) == {
            checkpoint.key: len(job.tournament.seatings)
            for checkpoint in job.checkpoints
        }
    by_name = {job.name: job for job in jobs}
    assert [
        c.at["updates"] for c in by_name[f"{prefix}-heuristic"].checkpoints
    ] == list(range(100, 2001, 100))
    assert tuple(by_name[f"{prefix}-heuristic-endpoint"].checkpoints) == (
        extended.checkpoints[-1],
    )
    medium = tla_control.control_evaluations(state, name=NAME, preset=MEDIUM)
    assert {c.at["updates"] for c in medium[0].checkpoints} == set(range(50, 401, 50))

    selected = tla_control.control_evaluations(
        state, name=NAME, preset=LARGE, seeds=(40901,)
    )
    assert {c.run for job in selected for c in job.checkpoints} == {unextended.name}
    assert len(schedule(selected[0], state).schedule()) == 4 * 32


def test_fresh_large_run_evaluates_from_its_first_checkpoint(tmp_path: Path) -> None:
    for control in cohort().medium:
        record_candidate(tmp_path, candidate(control), MEDIUM, (100, 200, 400))
    source = cohort().large[0]
    initial = replace(source.checkpoints[0], updates=0, training_seconds=0)
    run = candidate(
        replace(source, checkpoints=(initial, *source.checkpoints)),
        end=200,
        seed=40903,
    )
    record_candidate(tmp_path, run, LARGE, (0, 100, 200))
    state = state_of(read_all(tmp_path, EXPERIMENT), EXPERIMENT, retained=())
    assert len(state.lines) == 3
    assert {line.launch for line in state.lines} == {NAME}
    assert len({line.job for line in state.lines}) == 2
    jobs = tla_control.control_evaluations(state, name=NAME, preset=LARGE)
    assert jobs[0].name == f"tla-v1-large-{NAME}-heuristic"
    assert [c.at["updates"] for c in jobs[0].checkpoints] == [0, 100, 200]
    assert Counter(c.checkpoint for c in schedule(jobs[0], state).schedule()) == {
        c.key: 32 for c in jobs[0].checkpoints
    }
    with pytest.raises(ValueError, match="one job and role"):
        tla_control.control_evaluations(state, name=NAME, preset=MEDIUM)


def test_large_line_includes_checkpoints_from_before_etude_continue(
    tmp_path: Path,
) -> None:
    source = cohort().large[0]
    parent = candidate(source, end=MEDIUM.updates)
    record_candidate(tmp_path, parent, MEDIUM, (100, 200, 300, 400))
    (stored,) = read_all(tmp_path, EXPERIMENT)
    assert stored.file is not None
    child = replace(candidate(source, end=600), name=f"{NAME}-continued@{parent.seed}")
    record_candidate(
        tmp_path,
        child,
        MEDIUM,
        (500, 600),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=400
        ),
    )
    state = state_of(read_all(tmp_path, EXPERIMENT), EXPERIMENT, retained=())
    (line,) = state.lines
    assert line.name == parent.name
    jobs = tla_control.control_evaluations(state, name=NAME, preset=LARGE)
    heuristic = jobs[0]
    assert heuristic.name == f"tla-v1-large-{NAME}-heuristic"
    assert {c.at["updates"]: c.run for c in heuristic.checkpoints} == {
        100: parent.name,
        200: parent.name,
        300: parent.name,
        400: parent.name,
        500: child.name,
        600: child.name,
    }
    assert Counter(c.checkpoint for c in schedule(heuristic, state).schedule()) == {
        c.key: 32 for c in heuristic.checkpoints
    }


def test_seating_counts_only_lines_with_the_selected_checkpoint_role() -> None:
    first, second = (candidate(control) for control in cohort().medium)
    ema = second.checkpoints[-1].model_copy(update={"role": "ema"})
    state = trial_state(
        first, replace(second, checkpoints=Checkpoints((*second.checkpoints, ema)))
    )
    assert first.seed is not None
    (heuristic, *_) = tla_control.control_evaluations(
        state, name=NAME, preset=MEDIUM, seeds=(first.seed,)
    )
    assert Counter(c.checkpoint for c in schedule(heuristic, state).schedule()) == {
        c.key: 32 for c in heuristic.checkpoints
    }
    with pytest.raises(ValueError, match="one job and role"):
        tla_control.control_evaluations(state, name=NAME, preset=MEDIUM)


def test_trial_seats_all_seeds_and_lowers_verified_control_inputs() -> None:
    first, second = cohort().medium
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = trial_state(*runs)
    jobs = tla_control.control_evaluations(state, name=NAME, preset=MEDIUM)
    by_name = {job.name: job for job in jobs}
    assert len(by_name) == len(jobs)
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        extended = (
            len(job.tournament.seatings) > 32 or job.name == f"{PREFIX}-heuristic"
        )
        assert job.require_hours() == (1 if extended else 0.5)
        assert job.max_usd == Decimal("1.30" if extended else "0.65")
    families = {
        family: family_jobs(jobs, family)
        for family in ("equal-updates", "equal-time", "anchors")
    }
    assert len(families["equal-updates"]) == 8
    assert len(families["equal-time"]) == 18
    assert len(families["anchors"]) == 1
    for family, group in families.items():
        for job in group:
            assert isinstance(job.tournament, Benchmark)
            seatings = job.tournament.seatings
            assert all(isinstance(seat.players[0], CheckpointSlot) for seat in seatings)
            assert len({seat.players[1].key for seat in seatings}) == 1
            assert all(seat.games == 3 for seat in seatings)
            assert all(seat.seeds == "every" for seat in seatings)
            start = 33 if job.name.endswith("-endpoint") else 1
            assert [seat.name for seat in seatings] == [
                f"{PREFIX}-{family}-deal-{i}"
                for i in range(start, start + len(seatings))
            ]
            assert [seat.config for seat in seatings] == [
                tla_control.held_out_deal(i - 1)
                for i in range(start, start + len(seatings))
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
    timed_counts: Counter[tuple[str, str]] = Counter()
    for called in matches:
        a, b = called.match.players
        assert isinstance(a, CheckpointPlayer) and isinstance(b, CheckpointPlayer)
        assert not b.checkpoint.at
        assert called.tags == (f"{PREFIX}-equal-time",)
        assert called.match.index == 0
        timed_counts[a.checkpoint.key, b.checkpoint.key] += 1
    fast_pins = {100: 50, 200: 100, 300: 150, 400: 250}
    assert timed_counts == {
        (
            checkpoint.key,
            control.player(
                fast_pins[update] if run == third_seed else update
            ).checkpoint.key,
        ): 160 if update == 400 else 32
        for run in runs
        for checkpoint in run.checkpoints
        if (update := int(checkpoint.at["updates"])) in fast_pins
        for control in (first, second)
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
    # inputs, including when the slot holds candidates at different updates.
    for control in (first, second):
        opponent = control.player(100)
        (time_job,) = (
            job
            for job in families["equal-time"]
            if isinstance(job.tournament, Benchmark)
            and job.tournament.seatings[0].players[1] == opponent
        )
        assert {c.at["updates"] for c in time_job.checkpoints} == {100, 200}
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
    jobs = tla_control.control_evaluations(trial_state(run), name=NAME, preset=MEDIUM)
    assert not family_jobs(jobs, "anchors")
    assert f"{PREFIX}-heuristic-endpoint" not in {job.name for job in jobs}
    assert {
        job.tournament.seatings[0].players[1].key
        for job in family_jobs(jobs, "equal-time")
        if job.name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    } == {opponent.player(350).key for opponent in cohort().medium}


def test_terminal_time_pairs_extend_the_running_tournaments() -> None:
    first, second = cohort().medium
    runs = (
        candidate(first, speed=0.95, state="running"),
        candidate(second, state="running"),
    )
    running = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(
                trial_state(*runs), name=NAME, preset=MEDIUM
            ),
            "equal-time",
        )
    }
    finished = tuple(replace(run, state="finished") for run in runs)
    state = trial_state(*finished)
    final = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(state, name=NAME, preset=MEDIUM),
            "equal-time",
        )
    }
    assert running.keys() < final.keys()
    for name, old in running.items():
        assert old.tournament == final[name].tournament
        assert {c.key for c in old.checkpoints} <= {
            c.key for c in final[name].checkpoints
        }

    first_endpoint = finished[0].checkpoints[-2].key  # u350 is off the stride.
    second_endpoint = finished[1].checkpoints[-1].key
    assert first_endpoint not in {
        c.key for job in running.values() for c in job.checkpoints
    }
    assert finished[0].checkpoints[-1].key not in {
        c.key for job in final.values() for c in job.checkpoints
    }
    expected_extra = {
        first.player(350).key: {first_endpoint: 128},
        first.player(400).key: {second_endpoint: 128},
        second.player(400).key: {first_endpoint: 128, second_endpoint: 128},
    }
    extra_by_pin = {
        job.tournament.seatings[0].players[1].key: job
        for name, job in final.items()
        if name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    }
    assert extra_by_pin.keys() == expected_extra.keys()
    for pin, extra in extra_by_pin.items():
        assert (
            Counter(c.checkpoint for c in schedule(extra, state).schedule())
            == expected_extra[pin]
        )
        base = final[extra.name.removesuffix("-endpoint")]
        base_counts = Counter(c.checkpoint for c in schedule(base, state).schedule())
        assert all(base_counts[key] == 32 for key in expected_extra[pin])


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
    incumbent = cohort()
    compatible = replace(incumbent, heuristic_version=HEURISTIC_VERSION)
    monkeypatch.setattr(tla_control, "cohort", lambda version: compatible)
    report = tla_control.control_report(NAME, MEDIUM)
    assert report.include == (
        Include(
            experiment="tla_learning_utilization",
            jobs=("control",),
            tournaments=incumbent.medium[0].heuristic_tournaments,
        ),
    )
    assert Matches(tournament="tla-util-held-out-32-control") in report.evals[0].matches


def test_report_selects_heuristic_tournaments_by_preset_in_one_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = cohort()
    experiment = "tla-v2-rc"
    medium = tuple(
        replace(
            run,
            experiment=experiment,
            run=f"medium@{run.seed}",
            heuristic_tournaments=("medium-shared", f"medium-{run.seed}"),
        )
        for run in incumbent.medium
    )
    large = (
        replace(
            incumbent.large[0],
            experiment=experiment,
            run="large@40902",
            heuristic_tournaments=("large-shared",),
        ),
    )
    promoted = replace(
        incumbent, heuristic_version=HEURISTIC_VERSION, medium=medium, large=large
    )
    monkeypatch.setattr(tla_control, "cohort", lambda version: promoted)

    for preset, tournaments in (
        (MEDIUM, ("medium-40901", "medium-40902", "medium-shared")),
        (LARGE, ("large-shared",)),
    ):
        report = tla_control.control_report(NAME, preset)
        assert report.include == (
            Include(
                experiment=experiment, jobs=(preset.name,), tournaments=tournaments
            ),
        )
        assert report.evals[0].matches[1:] == tuple(
            Matches(tournament=tournament) for tournament in tournaments
        )


@pytest.fixture
def trial_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    directory = tmp_path / "runs"
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(directory))
    monkeypatch.setattr(tla_control, "DEALS", 2)
    monkeypatch.setattr(tla_control, "ENDPOINT_DEALS", 4)
    return directory


def store_results(
    directory: Path, state: ExperimentState, jobs: list[EvalJob]
) -> Counter[tuple[str, int, str]]:
    coverage: Counter[tuple[str, int, str]] = Counter()
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        checkpoints = {c.key: c for c in job.checkpoints}
        matches = [called.match for called in schedule(job, state).schedule()]
        assert len(matches) == len(job.checkpoints) * len(job.tournament.seatings)
        with evaluating(
            job.tournament,
            experiment=EXPERIMENT,
            checkpoints=tuple(c.ref for c in job.checkpoints),
            lines=state.lines,
            matches=matches,
            directory=directory,
        ) as active:
            for match in active.matches:
                learner, opponent = match.players
                assert isinstance(learner, CheckpointPlayer)
                checkpoint = checkpoints[learner.checkpoint.key]
                coverage[checkpoint.run, checkpoint.ordinal, job.name] += 1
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
    return coverage


def test_medium_report_keeps_played_comparisons_through_large_resume(
    trial_records: Path,
) -> None:
    first, second = cohort().medium
    record_candidate(trial_records, candidate(first), MEDIUM, (100, 200, 300, 400))
    last = second.checkpoints[-1]
    extension = tuple(
        replace(
            last,
            updates=update,
            training_seconds=last.training_seconds + 95 * (update - 400),
        )
        for update in (450, 500, 550, 600, LARGE.updates)
    )
    run = candidate(
        replace(second, checkpoints=(*second.checkpoints, *extension)),
        speed=1.5,
        end=LARGE.updates,
    )
    record_candidate(trial_records, run, MEDIUM, (100, 200, 300, 400))
    before = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    jobs = tla_trial_template.eval_jobs(before)
    coverage = store_results(trial_records, before, jobs)

    record_candidate(trial_records, run, MEDIUM, (450,), resume=True)
    resumed = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    running = replace(
        resumed,
        runs=tuple(
            replace(member, state="running") if member.name == run.name else member
            for member in resumed.runs
        ),
    )
    assert tla_trial_template.eval_jobs(running) == jobs

    record_candidate(
        trial_records, run, MEDIUM, (500, 550, 600, LARGE.updates), resume=True
    )
    finished = state_of(read_all(trial_records, EXPERIMENT), EXPERIMENT, retained=())
    assert tla_trial_template.eval_jobs(finished) == jobs
    page = build(
        trial_records,
        Experiment(
            name=EXPERIMENT,
            eval=tla_trial_template.eval_jobs,
            file=Path(tla_trial_template.__file__),
            report=tla_trial_template.report,
        ),
    )
    assert not page.notes
    assert {
        (entry.run, entry.ordinal, entry.tournament): entry.played
        for entry in page.coverage
    } == coverage
    assert all(not entry.unplayed and not entry.failed for entry in page.coverage)


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_page_pools_paired_controls_and_places_only_candidates(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch, preset: Preset
) -> None:
    directory = trial_records
    monkeypatch.setattr(tla_trial_template, "PRESET", preset)

    controls = cohort().controls(preset)
    first_update = 2 * preset.checkpoint_every
    if preset == LARGE:
        unextended = candidate(cohort().medium[0])
        extended = candidate(controls[0], end=LARGE.updates)
        record_candidate(directory, unextended, MEDIUM, (200, 400))
        record_candidate(directory, extended, MEDIUM, (200, 400))
        record_candidate(directory, extended, MEDIUM, (LARGE.updates,), resume=True)
        expected_seeds = {extended.seed}
    else:
        for index, control in enumerate(controls):
            run = candidate(control, speed=1.8 if index == 1 else 1.0)
            record_candidate(
                directory, run, MEDIUM, (first_update, 2 * first_update, 400)
            )
        expected_seeds = {control.seed for control in controls}

    state = state_of(read_all(directory, EXPERIMENT), EXPERIMENT, retained=())
    assert len(state.lines) == 2
    runs = [run for run in state.runs if run.seed in expected_seeds]
    jobs = tla_trial_template.eval_jobs(state)
    assert jobs
    if preset == MEDIUM:
        assert any(
            {record.at["updates"] for record in job.checkpoints} == {100, 200}
            for job in family_jobs(jobs, "equal-time")
        )
    checkpoints = {c.key: c for run in runs for c in run.checkpoints}
    expected_coverage = store_results(directory, state, jobs)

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
    state = trial_state()
    assert tla_control.control_evaluations(state, name=NAME, preset=MEDIUM) == []
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations(state, name=NAME, preset=SMALL)
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations(
            state, name=NAME, preset=MEDIUM, version="tla-v0"
        )
